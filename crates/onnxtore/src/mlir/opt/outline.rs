//! Outlining: the matrix products of the model move into private functions,
//! together with the element-wise operations around them, and each function is
//! marked to run on the GPU (see [`wgpu`]):
//!
//! ```mlir
//! %2 = "runtime.mul"(%x, %s)     ─┐
//! %3 = "runtime.matmul"(%2, %w)   ├─►  %5 = "func.call"(%x, %s, %w, %b) {callee = @wgpu_0}
//! %5 = "runtime.add"(%3, %b)     ─┘
//! ```
//!
//! Each matrix product, `matmul` or `matmul_nbits`, starts a cluster of its own,
//! in the order of the model.
//! The cluster then grows until neither of these adds anything:
//!
//! - **Backward**, an operation whose result is read only within the cluster
//!   joins it, so nothing is computed twice or returned just to be read
//!   outside.
//! - **Forward**, the operations reading a result of the cluster join it, all of
//!   them or none. A value is then either used up inside or left to be returned.
//!
//! Then clusters become one, so that a single call, and a single submission to
//! the GPU, covers them, and growth resumes. This goes on until nothing changes:
//!
//! - first, clusters of which one reads the other;
//! - then, clusters of the same **level**, whether they share anything or not.
//!   The level of a cluster is the most times the CPU has to step in on the way
//!   to it: how often, along one chain of operations, something outside reads a
//!   cluster and a cluster reads what came of that. Two clusters of a level
//!   never need one another, even indirectly, so all of them can be one, and no
//!   fewer calls are possible without moving more operations in.
//!
//! Only operations [`wgpu::supports`] accepts join, and a matrix product joins
//! another's cluster only by a merge. Neither growth nor a merge happens if
//! it would make a cycle: a call cannot both feed an operation outside and need
//! its result, even by way of other calls.
//!
//! A cluster's function takes what it reads from outside, weights and constants
//! included, and returns what is read outside. Clusters with the same body share
//! one function. Operations of the model are reordered only as far as the calls
//! require, and what calls the host, directly or not, keeps its order.
//!
//! Every function not yet marked for the GPU is outlined, and so is each block
//! of its loops, by itself. Those made for a private function `@f` are called
//! `@f.wgpu_<n>` and written before it.

use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashMap, HashSet};

use anyhow::{Context, Result, ensure};

use super::demand::analysis::constants;
use super::{OptContext, Pass};
use crate::mlir::ast::{Argument, Attribute, Function, Module, Operation, Output};
use crate::mlir::dialects::{runtime, wgpu};

/// The pass.
pub struct Outline;

impl Pass for Outline {
    fn name(&self) -> &'static str {
        "outline"
    }

    fn run(&self, module: &mut Module, context: &mut OptContext) -> Result<bool> {
        let declared = module.externals.iter().map(|e| &e.name);
        let names = declared
            .chain(module.functions().map(|f| &f.name))
            .cloned()
            .collect();
        let mut outlining = Outlining {
            effectful: effectful(module),
            names,
            callees: Vec::new(),
            calls: 0,
            functions: 0,
            moved: 0,
            context,
        };
        // A function's own go before it, among those it can share.
        for mut function in std::mem::take(&mut module.callees) {
            if !function.attributes.iter().any(is_target) {
                let prefix = format!("{}.", function.name);
                outlining.function(&mut function, &prefix)?;
            }
            outlining.callees.push(function);
        }
        outlining.function(&mut module.function, "")?;
        let Outlining {
            callees,
            calls,
            functions,
            moved,
            ..
        } = outlining;
        module.callees = callees;
        if calls == 0 {
            context.writeln("no matrix product to move");
            return Ok(false);
        }
        context.writeln(format_args!(
            "{moved} operations moved: {calls} calls of {functions} new functions"
        ));
        Ok(true)
    }
}

/// Whether an attribute of a function marks it for the GPU.
fn is_target(attribute: &Attribute) -> bool {
    attribute.name == wgpu::TARGET.0 && attribute.value.as_deref() == Some(wgpu::TARGET.1)
}

/// Whether `op` calls one of `functions`, each spelled `@name`.
fn calls_one(op: &Operation, functions: &HashSet<String>) -> bool {
    op.name == "func.call"
        && op
            .attributes
            .iter()
            .any(|a| a.value.as_ref().is_some_and(|v| functions.contains(v)))
}

/// The functions that call the host, directly or not, as calls spell them: the
/// host's own, and those of the module calling one.
fn effectful(module: &Module) -> HashSet<String> {
    let mut found: HashSet<String> = module
        .externals
        .iter()
        .map(|e| format!("@{}", e.name))
        .collect();
    // Each function comes after those it calls.
    for function in &module.callees {
        let operations = function.operations.iter().flat_map(|op| op.nested());
        if operations.into_iter().any(|op| calls_one(op, &found)) {
            found.insert(format!("@{}", function.name));
        }
    }
    found
}

/// A module being outlined.
struct Outlining<'a> {
    effectful: HashSet<String>,
    /// The names of its functions.
    names: HashSet<String>,
    /// The private functions so far, each after those it calls.
    callees: Vec<Function>,
    calls: usize,
    functions: usize,
    moved: usize,
    context: &'a mut OptContext,
}

/// What outlining one function goes by.
struct Naming<'a> {
    /// The type of every value of the function.
    types: HashMap<String, String>,
    /// The constants of indices following one another, a `take` at which the
    /// GPU can run.
    consecutive: HashSet<String>,
    /// What the names of the functions made for it start with.
    prefix: &'a str,
    suffixes: std::ops::RangeFrom<usize>,
}

impl Outlining<'_> {
    fn function(&mut self, function: &mut Function, prefix: &str) -> Result<()> {
        ensure!(
            function
                .operations
                .last()
                .is_some_and(|o| o.name == "func.return"),
            "the function does not end by returning"
        );
        let mut types = HashMap::new();
        function.definitions(&mut |name, r#type| {
            types.insert(name.to_string(), r#type.to_string());
        });
        let consecutive = constants(function)
            .into_iter()
            .filter(|(_, values)| follow_one_another(values))
            .map(|(name, _)| name.to_string())
            .collect();
        let mut naming = Naming {
            types,
            consecutive,
            prefix,
            suffixes: 0..,
        };
        self.block(&mut function.operations, &mut naming)
    }

    /// Outlines the blocks within a block, then the block itself.
    fn block(&mut self, operations: &mut Vec<Operation>, naming: &mut Naming) -> Result<()> {
        for op in operations.iter_mut() {
            for region in &mut op.regions {
                self.block(&mut region.operations, naming)?;
            }
        }
        // The last operation ends the block, and stays last.
        if !operations.last().is_some_and(|o| o.results.is_empty()) {
            return Ok(());
        }
        let graph = Graph::of(operations, &self.effectful)?;
        let mut clusters = Clusters::new(operations.len());
        let supported = |op: &Operation| supported(op, &naming.consecutive);
        let joins: Vec<bool> = operations
            .iter()
            .map(|op| supported(op) && !wgpu::is_matrix_product(&op.name))
            .collect();
        for (index, op) in operations.iter().enumerate() {
            if supported(op) && wgpu::is_matrix_product(&op.name) {
                let cluster = clusters.start(index);
                clusters.grow(&graph, &joins, cluster);
            }
        }
        // The calls are made as few as possible only once nothing else changes.
        while clusters.merge(&graph) || clusters.merge_levels(&graph)? {
            for cluster in 0..clusters.members.len() {
                clusters.grow(&graph, &joins, cluster);
            }
        }
        clusters.dissolve_unread(&graph);
        if clusters.members.iter().all(BTreeSet::is_empty) {
            return Ok(());
        }
        self.rewrite(operations, &graph, &clusters, naming)
    }
}

/// Whether `values` are indices counting up one at a time, all from the start
/// of a dimension or all from its end.
fn follow_one_another(values: &[i64]) -> bool {
    let (Some(&first), Some(&last)) = (values.first(), values.last()) else {
        return false;
    };
    let counting = values.windows(2).all(|w| w[1].checked_sub(w[0]) == Some(1));
    counting && (first >= 0 || last < 0)
}

/// Whether the GPU is to run `op`, `consecutive` naming the constants of indices
/// following one another.
fn supported(op: &Operation, consecutive: &HashSet<String>) -> bool {
    // The shader of a `take` copies one run of elements along its axis.
    if op.name == runtime::TAKE.name && !op.operands.get(1).is_some_and(|i| consecutive.contains(i))
    {
        return false;
    }
    fn borrowed(types: &[String]) -> Vec<&str> {
        types.iter().map(String::as_str).collect()
    }
    let attribute = |name: &str| {
        op.attributes
            .iter()
            .find(|a| a.name == name)
            .and_then(|a| a.value.as_deref())
    };
    op.results.len() == 1
        && wgpu::supports(
            &op.name,
            &borrowed(&op.operand_types),
            &borrowed(&op.result_types),
            attribute,
        )
}

/// The data flow between the operations of a function, each known by its
/// position.
struct Graph {
    /// For each operation, those whose results it reads.
    inputs: Vec<Vec<usize>>,
    /// For each operation, those reading its results, the return included.
    users: Vec<Vec<usize>>,
}

impl Graph {
    /// The flow between the operations of a block, one with regions reading all
    /// that its blocks do. A call to one of `effectful`, or an operation with
    /// such a call inside, also counts as reading the one before it, so that
    /// they stay in order.
    fn of(operations: &[Operation], effectful: &HashSet<String>) -> Result<Self> {
        let mut asked: Option<usize> = None;
        let mut defined: HashMap<&str, usize> = HashMap::new();
        let mut inputs = Vec::with_capacity(operations.len());
        let mut users = vec![Vec::new(); operations.len()];
        for (index, op) in operations.iter().enumerate() {
            let mut read = Vec::new();
            let within = op.nested();
            for operand in within.iter().flat_map(|op| &op.operands) {
                // The others come from outside the block.
                if let Some(&producer) = defined.get(operand.as_str())
                    && !read.contains(&producer)
                {
                    read.push(producer);
                    users[producer].push(index);
                }
            }
            let asks_the_host = within.iter().any(|op| calls_one(op, effectful));
            if asks_the_host
                && let Some(before) = asked.replace(index)
                && !read.contains(&before)
            {
                read.push(before);
                users[before].push(index);
            }
            inputs.push(read);
            for result in &op.results {
                ensure!(
                    defined.insert(result, index).is_none(),
                    "{result} is defined twice"
                );
            }
        }
        Ok(Self { inputs, users })
    }
}

/// Which operations are to move together.
struct Clusters {
    /// The cluster of each operation, if it has one.
    of: Vec<Option<usize>>,
    /// The operations of each cluster, in order.
    members: Vec<BTreeSet<usize>>,
    /// A matrix product each cluster grew from, which stays among its members.
    seeds: Vec<usize>,
}

impl Clusters {
    fn new(operations: usize) -> Self {
        Self {
            of: vec![None; operations],
            members: Vec::new(),
            seeds: Vec::new(),
        }
    }

    /// Makes a cluster of the operation `seed`, and returns it.
    fn start(&mut self, seed: usize) -> usize {
        let cluster = self.members.len();
        self.of[seed] = Some(cluster);
        self.members.push(BTreeSet::from([seed]));
        self.seeds.push(seed);
        cluster
    }

    /// Adds to `cluster` those of `joins` that the rules take in.
    fn grow(&mut self, graph: &Graph, joins: &[bool], cluster: usize) {
        let mut grew = true;
        while grew {
            grew = false;
            let members: Vec<usize> = self.members[cluster].iter().copied().collect();
            for &member in &members {
                for &producer in &graph.inputs[member] {
                    let read_inside = graph.users[producer]
                        .iter()
                        .all(|&user| self.of[user] == Some(cluster));
                    if self.of[producer].is_none() && joins[producer] && read_inside {
                        grew |= self.add(graph, cluster, &[producer]);
                    }
                }
            }
            for &member in &members {
                let outside: Vec<usize> = graph.users[member]
                    .iter()
                    .copied()
                    .filter(|&user| self.of[user] != Some(cluster))
                    .collect();
                let all_can = outside
                    .iter()
                    .all(|&user| self.of[user].is_none() && joins[user]);
                if !outside.is_empty() && all_can {
                    grew |= self.add(graph, cluster, &outside);
                }
            }
        }
    }

    /// Joins the clusters of which one reads the other, unless that would make a
    /// cycle. Returns whether any did.
    fn merge(&mut self, graph: &Graph) -> bool {
        let mut merged = false;
        for cluster in 0..self.members.len() {
            loop {
                let neighbours: BTreeSet<usize> = self.members[cluster]
                    .iter()
                    .flat_map(|&member| graph.inputs[member].iter().chain(&graph.users[member]))
                    .filter_map(|&operation| self.of[operation])
                    .filter(|&other| other != cluster)
                    .collect();
                let joined = neighbours.into_iter().any(|other| {
                    let operations: Vec<usize> = self.members[other].iter().copied().collect();
                    let added = self.add(graph, cluster, &operations);
                    if added {
                        self.members[other].clear();
                    }
                    added
                });
                if !joined {
                    break;
                }
                merged = true;
            }
        }
        merged
    }

    /// Joins all the clusters of each level. Returns whether any were.
    fn merge_levels(&mut self, graph: &Graph) -> Result<bool> {
        // For the representative of each group: the lowest level a cluster
        // reading it can have.
        let mut below = vec![0usize; self.of.len()];
        // The first cluster found of each level.
        let mut first: HashMap<usize, usize> = HashMap::new();
        let mut others = Vec::new();
        for representative in self.schedule(graph)? {
            let alone = [representative];
            let cluster = self.of[representative];
            let members: Vec<usize> = match cluster {
                Some(cluster) => self.members[cluster].iter().copied().collect(),
                None => alone.to_vec(),
            };
            let level = members
                .iter()
                .flat_map(|&member| &graph.inputs[member])
                .map(|&producer| self.representative(producer))
                .filter(|&producer| producer != representative)
                .map(|producer| below[producer])
                .max()
                .unwrap_or(0);
            // What reads a cluster, directly or not, comes after it.
            below[representative] = level + usize::from(cluster.is_some());
            if let Some(cluster) = cluster {
                match first.get(&level) {
                    Some(&into) => others.push((into, cluster)),
                    None => {
                        first.insert(level, cluster);
                    }
                }
            }
        }
        for &(into, cluster) in &others {
            let operations: Vec<usize> = self.members[cluster].iter().copied().collect();
            ensure!(
                self.add(graph, into, &operations),
                "clusters of one level cannot make a cycle"
            );
            self.members[cluster].clear();
        }
        Ok(!others.is_empty())
    }

    /// Adds `operations` to `cluster`, unless that would make a cycle. Returns
    /// whether it did.
    fn add(&mut self, graph: &Graph, cluster: usize, operations: &[usize]) -> bool {
        let mut group = self.members[cluster].clone();
        group.extend(operations);
        if self.leaves_and_returns(graph, &group) {
            return false;
        }
        for &operation in operations {
            self.of[operation] = Some(cluster);
        }
        self.members[cluster] = group;
        true
    }

    /// Whether a path leaves `group` and comes back to it, taking each of the
    /// other clusters as a single operation.
    fn leaves_and_returns(&self, graph: &Graph, group: &BTreeSet<usize>) -> bool {
        let mut seen = vec![false; self.of.len()];
        let mut next: Vec<usize> = group
            .iter()
            .flat_map(|&member| &graph.users[member])
            .copied()
            .filter(|user| !group.contains(user))
            .collect();
        while let Some(operation) = next.pop() {
            if group.contains(&operation) {
                return true;
            }
            if seen[operation] {
                continue;
            }
            let together: Vec<usize> = match self.of[operation] {
                Some(cluster) => self.members[cluster].iter().copied().collect(),
                None => vec![operation],
            };
            for member in together {
                seen[member] = true;
                next.extend(&graph.users[member]);
            }
        }
        false
    }

    /// Undoes the clusters nothing outside reads, which would return nothing.
    fn dissolve_unread(&mut self, graph: &Graph) {
        for (cluster, members) in self.members.iter_mut().enumerate() {
            let read = members.iter().any(|&member| {
                graph.users[member]
                    .iter()
                    .any(|&user| self.of[user] != Some(cluster))
            });
            if !read {
                for &member in members.iter() {
                    self.of[member] = None;
                }
                members.clear();
            }
        }
    }

    /// The operation standing for the group of `operation`: itself, or the seed
    /// of its cluster.
    fn representative(&self, operation: usize) -> usize {
        self.of[operation].map_or(operation, |cluster| self.seeds[cluster])
    }

    /// The representatives in an order where everything comes after what it
    /// reads, as close to the original one as that allows. The return, which is
    /// last, is left out.
    fn schedule(&self, graph: &Graph) -> Result<Vec<usize>> {
        let body = self.of.len() - 1;
        let mut waiting = vec![0usize; body];
        let mut following: Vec<Vec<usize>> = vec![Vec::new(); body];
        for (operation, inputs) in graph.inputs.iter().enumerate().take(body) {
            let to = self.representative(operation);
            for &producer in inputs {
                let from = self.representative(producer);
                if from != to {
                    following[from].push(to);
                    waiting[to] += 1;
                }
            }
        }
        let representatives = (0..body).filter(|&o| self.representative(o) == o);
        let count = representatives.clone().count();
        let mut ready: BinaryHeap<Reverse<usize>> = representatives
            .filter(|&o| waiting[o] == 0)
            .map(Reverse)
            .collect();
        let mut order = Vec::with_capacity(count);
        while let Some(Reverse(next)) = ready.pop() {
            order.push(next);
            for &after in &following[next] {
                waiting[after] -= 1;
                if waiting[after] == 0 {
                    ready.push(Reverse(after));
                }
            }
        }
        ensure!(order.len() == count, "outlining made a cycle");
        Ok(order)
    }
}

impl Outlining<'_> {
    /// Moves each cluster of a block into a function, and calls it in its place.
    fn rewrite(
        &mut self,
        block: &mut Vec<Operation>,
        graph: &Graph,
        clusters: &Clusters,
        naming: &mut Naming,
    ) -> Result<()> {
        let order = clusters.schedule(graph)?;
        let mut operations: Vec<Option<Operation>> =
            std::mem::take(block).into_iter().map(Some).collect();
        let last = operations.pop().flatten().context("the block is empty")?;
        // Whether an operation of a cluster is read from outside it.
        let read_outside = |cluster: usize, member: usize| {
            graph.users[member]
                .iter()
                .any(|&user| clusters.of[user] != Some(cluster))
        };
        for representative in order {
            let Some(cluster) = clusters.of[representative] else {
                block.extend(operations[representative].take());
                continue;
            };
            let mut body = Vec::new();
            let mut outputs = Vec::new();
            for &member in &clusters.members[cluster] {
                let op = operations[member]
                    .take()
                    .context("an operation moved twice")?;
                if read_outside(cluster, member) {
                    outputs.extend(op.results.iter().cloned());
                }
                body.push(op);
            }
            self.moved += body.len();
            let (function, inputs) = extract(body, &outputs, &naming.types)?;
            let name = self.share(function, naming)?;
            let types_of = |values: &[String]| -> Result<Vec<String>> {
                values.iter().map(|v| type_of(&naming.types, v)).collect()
            };
            block.push(Operation {
                regions: Vec::new(),
                operand_types: types_of(&inputs)?,
                result_types: types_of(&outputs)?,
                results: outputs,
                name: "func.call".into(),
                operands: inputs,
                attributes: vec![Attribute {
                    name: "callee".into(),
                    value: Some(format!("@{name}")),
                }],
            });
            self.calls += 1;
        }
        block.push(last);
        Ok(())
    }

    /// The name of a function equal to `function`, which has none: one there
    /// is, or else this one, added.
    fn share(&mut self, mut function: Function, naming: &mut Naming) -> Result<String> {
        let existing = self.callees.iter().find(|callee| {
            function.name.clone_from(&callee.name);
            **callee == function
        });
        if let Some(callee) = existing {
            return Ok(callee.name.clone());
        }
        let name = naming
            .suffixes
            .by_ref()
            .map(|suffix| format!("{}wgpu_{suffix}", naming.prefix))
            .find(|name| self.names.insert(name.clone()))
            .context("no name left")?;
        self.functions += 1;
        function.name.clone_from(&name);
        if self.context.debug() {
            let list: Vec<&str> = function
                .operations
                .iter()
                .map(|o| o.name.as_str())
                .collect();
            self.context
                .writeln(format_args!("@{name}: {}", list.join(" ")));
        }
        self.callees.push(function);
        Ok(name)
    }
}

fn type_of(types: &HashMap<String, String>, value: &str) -> Result<String> {
    types
        .get(value)
        .cloned()
        .with_context(|| format!("{value} is used but never defined"))
}

/// The function running `body` and returning `outputs`, without a name, and the
/// values to call it with. Its values are renamed in order, so that equal bodies
/// make equal functions.
fn extract(
    mut body: Vec<Operation>,
    outputs: &[String],
    types: &HashMap<String, String>,
) -> Result<(Function, Vec<String>)> {
    let mut renamed: HashMap<String, String> = HashMap::new();
    let mut inputs = Vec::new();
    let mut arguments = Vec::new();
    let mut count = 0;
    for op in &mut body {
        for operand in &mut op.operands {
            if !renamed.contains_key(operand) {
                let id = format!("%arg{}", inputs.len());
                arguments.push(Argument {
                    id: id.clone(),
                    r#type: type_of(types, operand)?,
                    attributes: Vec::new(),
                });
                inputs.push(operand.clone());
                renamed.insert(operand.clone(), id);
            }
            operand.clone_from(&renamed[operand]);
        }
        for result in &mut op.results {
            let id = format!("%{count}");
            count += 1;
            renamed.insert(std::mem::replace(result, id.clone()), id);
        }
    }
    let returned: Vec<String> = outputs.iter().map(|o| renamed[o].clone()).collect();
    let returned_types = outputs
        .iter()
        .map(|o| type_of(types, o))
        .collect::<Result<Vec<_>>>()?;
    let results = returned_types
        .iter()
        .map(|r#type| Output {
            r#type: r#type.clone(),
            attributes: Vec::new(),
        })
        .collect();
    body.push(Operation {
        regions: Vec::new(),
        results: Vec::new(),
        name: "func.return".into(),
        operands: returned,
        attributes: Vec::new(),
        operand_types: returned_types,
        result_types: Vec::new(),
    });
    let function = Function {
        name: String::new(),
        arguments,
        results,
        attributes: vec![Attribute {
            name: wgpu::TARGET.0.into(),
            value: Some(wgpu::TARGET.1.into()),
        }],
        operations: body,
    };
    Ok((function, inputs))
}

#[cfg(test)]
mod tests;
