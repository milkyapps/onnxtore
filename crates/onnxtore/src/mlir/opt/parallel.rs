//! What of a function several threads could compute at once: [`Report`] tells what
//! that would gain, changing nothing, and [`Mark`] lets the runtime do it.
//!
//! An operation can be a *task* of its own, run beside others it does not wait
//! for, or be *split* into parts along a dimension of its result along which the
//! parts are computed apart, one of a size known while compiling if it is long
//! enough. A part is read and written *in place* if it lies in one run of memory,
//! as does what it reads of the operand split.
//!
//! The gain is that of a model of the work, not a measurement. The work of a
//! matrix product or a convolution is its multiply-adds, that of another
//! operation the elements it gives, and an operation only changing the shape of
//! one has none. A size not known is taken to be 1 along the first dimension,
//! that of a batch, and [`ASSUMED`] along any other. A part is worth a thread
//! from [`GRAIN`] of work, and handing it to one costs [`OVERHEAD`], both as
//! measured on one machine. The threads
//! are taken to be as fast as one however many run, which memory they share keeps
//! them from being.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};

use anyhow::Result;

use super::demand::analysis::constants;
use super::infer::read_type;
use super::narrow::narrowable;
use super::{OptContext, Pass};
use crate::mlir::ast::{Attribute, Function, Module, Operation};
use crate::mlir::dialects::runtime;
use crate::mlir::link::{each_operation, functions};

/// The size taken for one not known, but that of a batch.
pub const ASSUMED: i64 = 64;

/// The least work a part is split off for.
pub const GRAIN: u64 = 128_000;

/// The work handing a part to a thread costs.
pub const OVERHEAD: u64 = 120_000;

/// The numbers of threads the gain is told for.
const THREADS: [u64; 3] = [2, 4, 8];

/// How many kinds of splits the report lists without being asked for more.
const LISTED: usize = 10;

/// Along which dimension of its result an operation can be split.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Split {
    pub dimension: usize,
    pub size: u64,
    pub in_place: bool,
}

/// An operation of a function, to be run.
#[derive(Debug)]
pub struct Node {
    pub work: u64,
    /// The operations it waits for, all before it.
    pub waits: Vec<usize>,
    pub split: Option<Split>,
}

/// The sizes of a type as they are counted, if it says its rank.
fn sizes(r#type: &str) -> Option<Vec<u64>> {
    let dims = read_type(r#type).1?;
    let assumed = |d: usize| if d == 0 { 1 } else { ASSUMED };
    dims.iter()
        .enumerate()
        .map(|(d, size)| u64::try_from(size.unwrap_or_else(|| assumed(d))).ok())
        .collect()
}

fn elements(r#type: &str) -> u64 {
    sizes(r#type).map_or(0, |sizes| {
        sizes.iter().fold(1, |n, &size| n.saturating_mul(size))
    })
}

/// The work of `op`, that of the operations of its blocks included, once.
pub(super) fn work(op: &Operation) -> u64 {
    if !op.regions.is_empty() {
        let inner = op.regions.iter().flat_map(|r| &r.operations);
        return inner.map(work).sum();
    }
    // Nothing is computed for another shape of the same elements, and a call
    // leaves the work to what it calls.
    let free = [
        &runtime::CONSTANT,
        &runtime::WEIGHT,
        &runtime::NONE,
        &runtime::SHAPE,
        &runtime::RESHAPE,
        &runtime::SQUEEZE,
        &runtime::UNSQUEEZE,
    ];
    if !op.name.starts_with("runtime.") || free.iter().any(|def| def.name == op.name) {
        return 0;
    }
    let results: u64 = op.result_types.iter().map(|t| elements(t)).sum();
    let operand = |at: usize| op.operand_types.get(at).and_then(|t| sizes(t));
    // The multiply-adds for each element of the result.
    let each = if op.name == runtime::MATMUL.name {
        operand(0).and_then(|sizes| sizes.last().copied())
    } else if op.name == runtime::MATMUL_NBITS.name {
        let inner = op.attributes.iter().find(|a| a.name == "K");
        inner.and_then(|a| a.value.as_deref()?.strip_suffix(" : i64")?.parse().ok())
    } else if op.name == runtime::CONV.name || op.name == runtime::CONV_TRANSPOSE.name {
        // What a weight holds for each of its first channels.
        operand(1).map(|sizes| sizes.iter().skip(1).product())
    } else {
        None
    };
    // Those are the channels of the result, but of the input of a transposed
    // convolution.
    let counted = if op.name == runtime::CONV_TRANSPOSE.name {
        op.operand_types.first().map_or(0, |t| elements(t))
    } else {
        results
    };
    counted.saturating_mul(each.unwrap_or(1))
}

/// The best dimension of its result to split `op` along, if there is one: one
/// whose parts are in place, among those the longest.
fn split(op: &Operation, values: &dyn Fn(&str) -> Option<Vec<i64>>) -> Option<Split> {
    let ([r#type], true) = (&op.result_types[..], op.regions.is_empty()) else {
        return None;
    };
    let dims = read_type(r#type).1?;
    let sizes = sizes(r#type)?;
    let rank = dims.len();
    let name = op.name.as_str();
    // The dimensions along which the parts are computed apart.
    let convolution = name == runtime::CONV.name || name == runtime::CONV_TRANSPOSE.name;
    let apart: Vec<usize> = if convolution {
        // The batch, and the channels, each with weights of its own.
        (0..rank.min(2)).collect()
    } else {
        // As the narrowing of a range of them does, but whatever their sizes
        // are, and also the columns of a product, whose weights are theirs.
        let known: Vec<Option<i64>> = dims
            .iter()
            .zip(&sizes)
            .map(|(_, &size)| i64::try_from(size).ok())
            .collect();
        let mut counted = op.clone();
        counted.result_types = vec![shaped(&known, r#type)?];
        counted.operand_types = op
            .operand_types
            .iter()
            .map(|t| match self::sizes(t) {
                Some(sizes) => {
                    let sizes: Vec<Option<i64>> =
                        sizes.iter().map(|&s| i64::try_from(s).ok()).collect();
                    shaped(&sizes, t).unwrap_or_else(|| t.clone())
                }
                None => t.clone(),
            })
            .collect();
        let found = narrowable(&counted, &known, values).unwrap_or_default();
        let columns = [runtime::MATMUL.name, runtime::MATMUL_NBITS.name].contains(&name);
        let columns = (columns && rank > 0).then(|| rank - 1);
        found.into_iter().chain(columns).collect()
    };
    apart
        .into_iter()
        .filter(|&d| sizes[d] > 1)
        .map(|d| {
            // All before it of one index, so that a part is one run; the
            // columns of a product of `f32` are each a run apart in the weights,
            // as the channels of the result are in those of a transposed
            // convolution.
            let strided = name == runtime::MATMUL.name && d + 1 == rank
                || name == runtime::CONV_TRANSPOSE.name && d == 1;
            Split {
                dimension: d,
                size: sizes[d],
                in_place: !strided && sizes[..d].iter().all(|&s| s == 1),
            }
        })
        .max_by_key(|split| {
            let most = THREADS[THREADS.len() - 1];
            // An unknown size may turn out to be 1.
            let long = dims[split.dimension].is_some() && split.size >= most;
            (long, split.size.min(most), split.in_place, split.size)
        })
}

/// `r#type` with `dims` for its dimensions.
fn shaped(dims: &[Option<i64>], r#type: &str) -> Option<String> {
    let element = read_type(r#type).0?;
    let dims: String = dims
        .iter()
        .map(|d| d.map_or_else(|| "?x".into(), |d| format!("{d}x")))
        .collect();
    Some(format!("tensor<{dims}{element}>"))
}

/// The operations of `function`, each waiting for those defining what it reads,
/// calls also for the call before them, which may be to the host.
pub fn nodes(function: &Function) -> Vec<Node> {
    let integers = constants(function);
    let values = |name: &str| integers.get(name).cloned();
    let mut defined: HashMap<&str, usize> = HashMap::new();
    let mut call = None;
    let mut nodes = Vec::with_capacity(function.operations.len());
    for (at, op) in function.operations.iter().enumerate() {
        let mut waits: Vec<usize> = op
            .nested()
            .into_iter()
            .flat_map(|inner| &inner.operands)
            .filter_map(|operand| defined.get(operand.as_str()).copied())
            .collect();
        if op.nested().iter().any(|inner| inner.name == "func.call") {
            waits.extend(call.replace(at));
        }
        waits.sort_unstable();
        waits.dedup();
        for result in &op.results {
            defined.insert(result, at);
        }
        nodes.push(Node {
            work: work(op),
            waits,
            split: split(op, &values),
        });
    }
    nodes
}

/// The work along the longest chain of operations from each to the end.
fn chains(nodes: &[Node]) -> Vec<u64> {
    let mut after = vec![0; nodes.len()];
    let mut chains = vec![0; nodes.len()];
    for (at, node) in nodes.iter().enumerate().rev() {
        chains[at] = node.work + after[at];
        for &before in &node.waits {
            after[before] = after[before].max(chains[at]);
        }
    }
    chains
}

/// How long `threads` take over `nodes`, running operations at once if
/// `together`, and splitting them if `apart`.
pub fn time(nodes: &[Node], threads: u64, together: bool, apart: bool) -> u64 {
    let parts = |node: &Node| match node.split {
        Some(split) if apart => threads.min(split.size).min(node.work / GRAIN).max(1),
        _ => 1,
    };
    let part = |node: &Node| {
        let parts = parts(node);
        // A task of its own is handed to a thread too.
        let handed = parts > 1 || together && node.work >= GRAIN;
        node.work.div_ceil(parts) + if handed { OVERHEAD } else { 0 }
    };
    if !together {
        // One operation after another, the threads waiting for its parts.
        return nodes.iter().map(part).sum();
    }
    // Each thread takes the part waited for by the longest chain, as soon as it
    // can run.
    let chains = chains(nodes);
    let mut waiting: Vec<usize> = nodes.iter().map(|n| n.waits.len()).collect();
    let mut readers = vec![Vec::new(); nodes.len()];
    for (at, node) in nodes.iter().enumerate() {
        for &before in &node.waits {
            readers[before].push(at);
        }
    }
    let mut ready = BinaryHeap::new();
    let mut left: Vec<u64> = nodes.iter().map(parts).collect();
    let add = |ready: &mut BinaryHeap<(u64, Reverse<usize>)>, at: usize| {
        for _ in 0..parts(&nodes[at]) {
            ready.push((chains[at], Reverse(at)));
        }
    };
    for (at, _) in waiting.iter().enumerate().filter(|(_, w)| **w == 0) {
        add(&mut ready, at);
    }
    let (mut now, mut free) = (0, threads);
    let mut running: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
    loop {
        while free > 0
            && let Some((_, Reverse(at))) = ready.pop()
        {
            free -= 1;
            running.push(Reverse((now + part(&nodes[at]), at)));
        }
        let Some(Reverse((end, at))) = running.pop() else {
            return now;
        };
        now = end;
        free += 1;
        left[at] -= 1;
        if left[at] == 0 {
            for &reader in &readers[at] {
                waiting[reader] -= 1;
                if waiting[reader] == 0 {
                    add(&mut ready, reader);
                }
            }
        }
    }
}

/// Whether `op`, which the runtime can split, may have work for several parts:
/// two grains of it or more, or sizes only known when running.
fn worth_splitting(op: &Operation) -> bool {
    let known = |t: &String| {
        let dims = read_type(t).1;
        dims.is_some_and(|dims| dims.iter().all(Option::is_some))
    };
    let mut types = op.operand_types.iter().chain(&op.result_types);
    !types.all(|t| t == "none" || known(t)) || work(op) >= 2 * GRAIN
}

/// Marks the operations the runtime may split between threads with
/// [`runtime::GRAIN`], of [`GRAIN`] work for each part.
pub struct Mark;

impl Pass for Mark {
    fn name(&self) -> &'static str {
        "split"
    }

    fn run(&self, module: &mut Module, context: &mut OptContext) -> Result<bool> {
        let mut marked = 0;
        for function in functions(module) {
            each_operation(&mut function.operations, &mut |op| {
                let splittable = runtime::SPLITTABLE.iter().any(|d| d.name == op.name);
                let done = op.attributes.iter().any(|a| a.name == runtime::GRAIN);
                if splittable && !done && worth_splitting(op) {
                    op.attributes.push(Attribute {
                        name: runtime::GRAIN.into(),
                        value: Some(format!("{GRAIN} : i64")),
                    });
                    marked += 1;
                }
            });
        }
        context.writeln(format_args!("{marked} operations may be split"));
        Ok(marked > 0)
    }
}

/// The pass.
pub struct Report;

impl Pass for Report {
    fn name(&self) -> &'static str {
        "parallel"
    }

    fn run(&self, module: &mut Module, context: &mut OptContext) -> Result<bool> {
        for function in module.functions() {
            report(function, context);
        }
        Ok(false)
    }
}

/// `part` of `whole`, in hundredths.
fn percent(part: u64, whole: u64) -> u64 {
    (part.saturating_mul(100) + whole / 2)
        .checked_div(whole)
        .unwrap_or(0)
}

fn report(function: &Function, context: &mut OptContext) {
    let nodes = nodes(function);
    let total: u64 = nodes.iter().map(|n| n.work).sum();
    if total == 0 {
        return;
    }
    let chain = chains(&nodes).into_iter().max().unwrap_or(0);
    context.writeln(format_args!(
        "@{}: work {total}, of which {chain} along the longest chain",
        function.name
    ));
    for threads in THREADS {
        let gain = |together, apart| {
            let time = time(&nodes, threads, together, apart);
            total as f64 / time.max(1) as f64
        };
        context.writeln(format_args!(
            "{threads} threads: {:.2}x running operations at once, {:.2}x splitting them, \
             {:.2}x both",
            gain(true, false),
            gain(false, true),
            gain(true, true)
        ));
    }
    // What is large enough to be split, by operation and how.
    let mut kinds: BTreeMap<(&str, usize, bool), (usize, u64)> = BTreeMap::new();
    let (mut split_work, mut in_place) = (0, 0);
    for (op, node) in function.operations.iter().zip(&nodes) {
        let Some(split) = node.split.filter(|_| node.work >= 2 * GRAIN) else {
            continue;
        };
        split_work += node.work;
        in_place += if split.in_place { node.work } else { 0 };
        let kind = (op.name.as_str(), split.dimension, split.in_place);
        let found = kinds.entry(kind).or_default();
        found.0 += 1;
        found.1 += node.work;
        if context.debug() {
            context.writeln(format_args!(
                "{} = {}: work {}, along {} of {}",
                op.results.join(", "),
                op.name,
                node.work,
                split.dimension,
                split.size
            ));
        }
    }
    context.writeln(format_args!(
        "{}% of the work can be split, {}% in place",
        percent(split_work, total),
        percent(in_place, total)
    ));
    // The most work first.
    let mut kinds: Vec<_> = kinds.into_iter().collect();
    kinds.sort_by(|a, b| b.1.1.cmp(&a.1.1).then_with(|| a.0.cmp(&b.0)));
    let listed = if context.debug() { kinds.len() } else { LISTED };
    for ((name, dimension, placed), (times, work)) in kinds.iter().take(listed) {
        let place = if *placed {
            "in place"
        } else {
            "apart in memory"
        };
        context.writeln(format_args!(
            "{times} x {name} along dimension {dimension}, {place}: {}% of the work",
            percent(*work, total)
        ));
    }
}

#[cfg(test)]
mod tests;
