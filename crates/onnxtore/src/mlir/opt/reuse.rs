//! Which parts of the values a function computes were computed before: going
//! through its operations, each part of each value is given a number, and parts
//! of one number hold the same elements.
//!
//! A value is told apart along its dimensions of a size known and no more than
//! [`INDEXED`], so that the part of a `tensor<?x16x1024xf32>` at one index of
//! its second dimension is a block of `?x1024` with a number of its own. A
//! number stands for what is computed: an argument, a weight or the elements of a
//! constant; an operation on blocks; or a part of a block, parts joined into
//! one, or a block under another shape, which are undone where they undo one
//! another. An operation moving elements gives the parts the numbers they had.
//!
//! What a function declaring its values finite is known to weigh by zero (see
//! [`facts`](super::facts)) does not count: the sums of a matrix product and of
//! a softmax over more positions, the others hidden, are those over fewer. Such
//! sums may round otherwise, which is all that parts of one number differ by.
//!
//! The pass takes what a matrix product of such a function makes again from the
//! one that made it first, along a dimension its result starts with parts of
//! that one:
//!
//! ```mlir
//! %1 = "runtime.matmul"(%a, %w)     // the rows 0..3 of %1 are those of %0
//!           ──►
//! %1.full = "runtime.matmul"(%a, %w)
//! %1.old = "runtime.take"(%0, %first) {axis = 1}     // rows 0..3
//! %1.new = "runtime.take"(%1.full, %rest) {axis = 1} // row 3
//! %1 = "runtime.cat"(%1.old, %1.new) {axis = 1}
//! ```
//!
//! [`narrow`](super::narrow) then computes `%1.full` for the rows that are
//! new only, and so what they are made of. A product is rewritten only if what
//! it would take is read.

use std::collections::HashMap;

use anyhow::Result;

use super::copies::{Names, integer_constant};
use super::demand::analysis::{self, constants};
use super::demand::{Along, Demand, wrap};
use super::facts::{self, Fact, Facts};
use super::infer::{Literal, read_type};
use super::narrow::{ELEMENTWISE, counterpart, narrowable};
use super::{OptContext, Pass};
use crate::mlir::ast::{Attribute, Function, Module, Operation};
use crate::mlir::dialects::{runtime, wgpu};

/// The longest dimension whose indices are told apart.
const INDEXED: i64 = 64;

/// The most parts a value is told into.
const LIMIT: i64 = 1 << 16;

/// The dimensions of a tensor, `None` being a size not known.
type Shape = Vec<Option<i64>>;

/// An index along some of the dimensions of a tensor, all of the others.
type Place = Vec<Option<i64>>;

/// What a block holds.
#[derive(Clone, Eq, Hash, PartialEq)]
enum Expr {
    /// Something given: an argument, a weight, elements of a constant.
    Given(String),
    /// An operation, told apart from others by what it is written with, on
    /// blocks.
    Computed(String, Vec<u32>),
    /// The block at `index` along dimension `axis` of another.
    Part { of: u32, axis: usize, index: i64 },
    /// Blocks put side by side along a new dimension `axis`.
    Join { axis: usize, parts: Vec<u32> },
    /// The elements of a block, in order, under another shape.
    Reshape(u32),
}

/// The numbers given so far, each to a block of one content and shape.
#[derive(Default)]
struct Table {
    numbers: HashMap<(Expr, Shape), u32>,
    blocks: Vec<(Expr, Shape)>,
}

impl Table {
    fn number(&mut self, expr: Expr, shape: Shape) -> u32 {
        let next = self.blocks.len() as u32;
        let key = (expr, shape);
        *self.numbers.entry(key).or_insert_with_key(|key| {
            self.blocks.push(key.clone());
            next
        })
    }

    fn shape(&self, number: u32) -> &Shape {
        &self.blocks[number as usize].1
    }

    fn part(&mut self, of: u32, axis: usize, index: i64) -> u32 {
        if let (
            Expr::Join {
                axis: joined,
                parts,
            },
            _,
        ) = &self.blocks[of as usize]
            && *joined == axis
            && let Some(&part) = usize::try_from(index).ok().and_then(|i| parts.get(i))
        {
            return part;
        }
        let mut shape = self.shape(of).clone();
        shape.remove(axis);
        self.number(Expr::Part { of, axis, index }, shape)
    }

    fn join(&mut self, axis: usize, parts: Vec<u32>) -> u32 {
        let whole = |table: &Self| {
            let (Expr::Part { of, .. }, _) = &table.blocks[*parts.first()? as usize] else {
                return None;
            };
            let of = *of;
            let all = parts.iter().zip(0_i64..).all(|(&part, at)| {
                table.blocks[part as usize].0
                    == Expr::Part {
                        of,
                        axis,
                        index: at,
                    }
            });
            let length = i64::try_from(parts.len()).ok();
            (all && table.shape(of).get(axis) == Some(&length)).then_some(of)
        };
        if let Some(whole) = whole(self) {
            return whole;
        }
        let mut shape = parts
            .first()
            .map_or_else(Vec::new, |&p| self.shape(p).clone());
        shape.insert(axis, i64::try_from(parts.len()).ok());
        self.number(Expr::Join { axis, parts }, shape)
    }

    fn reshape(&mut self, of: u32, shape: Shape) -> u32 {
        let of = match &self.blocks[of as usize] {
            (Expr::Reshape(inner), _) => *inner,
            _ => of,
        };
        match *self.shape(of) == shape {
            true => of,
            false => self.number(Expr::Reshape(of), shape),
        }
    }
}

/// The numbers of the parts of a value.
pub struct Value {
    dims: Shape,
    /// The dimensions its parts are told apart along.
    indexed: Vec<usize>,
    /// Those of the parts, in the order of their indices.
    numbers: Vec<u32>,
}

/// The dimensions of `dims` whose indices are told apart.
fn indexed(dims: &[Option<i64>]) -> Vec<usize> {
    let told: Vec<usize> = (0..dims.len())
        .filter(|&d| dims[d].is_some_and(|size| (1..=INDEXED).contains(&size)))
        .collect();
    let parts = told.iter().try_fold(1_i64, |n, &d| n.checked_mul(dims[d]?));
    match parts.is_some_and(|n| n <= LIMIT) {
        true => told,
        false => Vec::new(),
    }
}

/// The dimensions `place` leaves whole.
fn block_of(dims: &[Option<i64>], place: &[Option<i64>]) -> Shape {
    let whole = dims.iter().zip(place).filter(|(_, index)| index.is_none());
    whole.map(|(&size, _)| size).collect()
}

/// The place `index` tells of, along the dimensions `told` of `dims`.
fn place(dims: &[Option<i64>], told: &[usize], mut index: usize) -> Place {
    let mut place = vec![None; dims.len()];
    for &d in told.iter().rev() {
        let size = usize::try_from(dims[d].unwrap_or(1)).unwrap_or(1);
        place[d] = Some((index % size) as i64);
        index /= size;
    }
    place
}

impl Value {
    fn new(dims: Shape, mut at: impl FnMut(&Place) -> u32) -> Self {
        let indexed = indexed(&dims);
        let parts: i64 = indexed.iter().map(|&d| dims[d].unwrap_or(1)).product();
        let numbers = (0..usize::try_from(parts).unwrap_or(0))
            .map(|index| at(&place(&dims, &indexed, index)))
            .collect();
        Self {
            dims,
            indexed,
            numbers,
        }
    }

    /// The parts of the block `whole` holding all of a tensor of `dims`.
    fn of(table: &mut Table, dims: Shape, whole: u32) -> Self {
        Self::new(dims, |place| {
            let mut found = whole;
            for (axis, index) in place.iter().enumerate().rev() {
                if let Some(index) = index {
                    found = table.part(found, axis, *index);
                }
            }
            found
        })
    }

    /// The number of the block at `place`.
    fn block(&self, table: &mut Table, place: &Place) -> u32 {
        // Along a dimension told apart that the block is whole in, its parts.
        let missing = self.indexed.iter().rev().find(|&&d| place[d].is_none());
        if let Some(&d) = missing {
            let mut at = place.clone();
            let parts = (0..self.dims[d].unwrap_or(0))
                .map(|index| {
                    at[d] = Some(index);
                    self.block(table, &at)
                })
                .collect();
            let axis = place[..d].iter().filter(|i| i.is_none()).count();
            return table.join(axis, parts);
        }
        let index = self.indexed.iter().fold(0, |index, &d| {
            let size = usize::try_from(self.dims[d].unwrap_or(1)).unwrap_or(1);
            index * size + usize::try_from(place[d].unwrap_or(0)).unwrap_or(0)
        });
        let mut found = self.numbers[index];
        // Along one not told apart that the block is at an index of, a part.
        for d in (0..place.len()).rev() {
            if let Some(index) = place[d]
                && !self.indexed.contains(&d)
            {
                let axis = (0..d)
                    .filter(|&e| place[e].is_none() || !self.indexed.contains(&e))
                    .count();
                found = table.part(found, axis, index);
            }
        }
        found
    }

    /// Where the parts are, with their numbers.
    pub fn parts(&self) -> impl Iterator<Item = (Place, u32)> + '_ {
        let numbers = self.numbers.iter().enumerate();
        numbers.map(|(index, &n)| (place(&self.dims, &self.indexed, index), n))
    }

    /// The number of the part at `place`, if there is one.
    fn part(&self, place: &Place) -> Option<u32> {
        let index = self.indexed.iter().try_fold(0, |index, &d| {
            let size = usize::try_from(self.dims[d]?).ok()?;
            let at = usize::try_from(place[d]?).ok().filter(|&at| at < size)?;
            Some(index * size + at)
        })?;
        self.numbers.get(index).copied()
    }

    /// How many of the first indices along dimension `d` have, for every part
    /// of this value, the part `earlier` has at the same place.
    fn starts_with(&self, earlier: &Self, d: usize) -> i64 {
        let alike = self.indexed == earlier.indexed
            && self.dims.len() == earlier.dims.len()
            && (0..self.dims.len()).all(|e| e == d || self.dims[e] == earlier.dims[e]);
        let sizes = self.dims.get(d).zip(earlier.dims.get(d));
        let Some((&Some(own), &Some(other))) = sizes.filter(|_| alike) else {
            return 0;
        };
        self.parts()
            .fold(own.min(other), |most, (place, number)| match place[d] {
                Some(index) if index < most && earlier.part(&place) != Some(number) => index,
                _ => most,
            })
    }
}

/// The pass.
pub struct Reuse;

impl Pass for Reuse {
    fn name(&self) -> &'static str {
        "reuse"
    }

    fn run(&self, module: &mut Module, context: &mut OptContext) -> Result<bool> {
        let mut taken = 0;
        for function in module.callees.iter_mut().chain([&mut module.function]) {
            let declared = |name: &str| function.attributes.iter().any(|a| a.name == name);
            if declared(runtime::ASSUME_FINITE) && !declared(wgpu::TARGET.0) {
                taken += reuse(function);
            }
        }
        context.writeln(format_args!(
            "{taken} matrix products take what was made before"
        ));
        Ok(taken > 0)
    }
}

/// What the result of an operation takes from an earlier value: the first
/// `count` indices along `axis`.
struct Take {
    from: String,
    r#type: String,
    axis: usize,
    count: i64,
}

/// For each matrix product of `function` whose result starts with parts made
/// before, by its place among the operations, what it takes.
fn found(function: &Function) -> HashMap<usize, Take> {
    let numbers = analyze(function);
    let needed = analysis::analyze(function, &facts::analyze(function));
    let integers = constants(function);
    let values = |name: &str| integers.get(name).cloned();
    // The earlier results, by the number of their first part.
    let mut earlier: HashMap<u32, Vec<(&str, &str)>> = HashMap::new();
    let mut found = HashMap::new();
    for (at, op) in function.operations.iter().enumerate() {
        let products = [runtime::MATMUL.name, runtime::MATMUL_NBITS.name];
        if let ([result], [r#type]) = (&op.results[..], &op.result_types[..])
            && products.contains(&op.name.as_str())
            && let Some(value) = numbers.get(result.as_str())
            && let Some(&first) = value.numbers.first()
            && let Some(dims) = read_type(r#type).1
            && let Some(can) = narrowable(op, &dims, &values)
        {
            // The most there is to take, of the latest of those having it.
            let mut best: Option<(i64, Take)> = None;
            for &(from, r#type) in earlier.get(&first).into_iter().flatten().rev() {
                for &axis in value.indexed.iter().filter(|d| can.contains(d)) {
                    let count = value.starts_with(&numbers[from], axis);
                    // Nothing is spared by taking what nothing reads, as of
                    // a product rewritten before and not yet narrowed.
                    if !reads_before(needed.get(result.as_str()), axis, count) {
                        continue;
                    }
                    // The share of the result it spares computing.
                    let share = dims[axis].map_or(0, |size| count * (1 << 20) / size);
                    if count > 0 && best.as_ref().is_none_or(|(most, _)| share > *most) {
                        let take = Take {
                            from: from.into(),
                            r#type: r#type.into(),
                            axis,
                            count,
                        };
                        best = Some((share, take));
                    }
                }
            }
            if let Some((_, take)) = best {
                found.insert(at, take);
            }
        }
        for (result, r#type) in op.results.iter().zip(&op.result_types) {
            if let Some(&first) = numbers.get(result.as_str()).and_then(|v| v.numbers.first()) {
                earlier.entry(first).or_default().push((result, r#type));
            }
        }
    }
    found
}

/// Whether `demand` names an index under `count` along dimension `d`.
fn reads_before(demand: Option<&Demand>, d: usize, count: i64) -> bool {
    match demand {
        None | Some(Demand::Nothing) => false,
        Some(Demand::All) => count > 0,
        Some(Demand::Box(sets)) => match sets.get(d) {
            Some(Along::These(these)) => these.first().is_some_and(|&first| first < count),
            _ => count > 0,
        },
    }
}

/// Rewrites the matrix products of `function` that make parts again, and says
/// how many there were.
fn reuse(function: &mut Function) -> usize {
    let mut found = found(function);
    if found.is_empty() {
        return 0;
    }
    let mut names = Names::of(function);
    let mut operations = Vec::with_capacity(function.operations.len());
    let mut taken = 0;
    for (at, op) in std::mem::take(&mut function.operations)
        .into_iter()
        .enumerate()
    {
        match found
            .remove(&at)
            .and_then(|take| taking(&op, &take, &mut names))
        {
            Some(instead) => {
                operations.extend(instead);
                taken += 1;
            }
            None => operations.push(op),
        }
    }
    function.operations = operations;
    taken
}

/// The operations in place of `op` for its result to start with what `take`
/// says.
fn taking(op: &Operation, take: &Take, names: &mut Names) -> Option<Vec<Operation>> {
    let (result, whole) = (op.results.first()?, op.result_types.first()?);
    let (element, dims) = read_type(whole);
    let (element, dims) = (element?, dims?);
    let size = (*dims.get(take.axis)?)?;
    let of = |count: i64| {
        let dims: String = dims
            .iter()
            .enumerate()
            .map(|(d, &size)| match d == take.axis {
                true => format!("{count}x"),
                false => size.map_or_else(|| "?x".into(), |size| format!("{size}x")),
            })
            .collect();
        format!("tensor<{dims}{element}>")
    };
    let mut found = Vec::new();
    // `to`, holding the indices from `start` to `end` of `from`.
    let part = |found: &mut Vec<Operation>,
                names: &mut Names,
                to: &str,
                from: (&str, &str),
                start: i64,
                end: i64| {
        let indices: Vec<i64> = (start..end).collect();
        let vector = format!("tensor<{}xi64>", indices.len());
        let name = names.fresh(&format!("{result}.indices"));
        found.push(integer_constant(name.clone(), &vector, &indices)?);
        found.push(Operation {
            results: vec![to.into()],
            name: runtime::TAKE.name.into(),
            operands: vec![from.0.into(), name],
            attributes: vec![axis(take.axis)],
            operand_types: vec![from.1.into(), vector],
            result_types: vec![of(end - start)],
            regions: Vec::new(),
        });
        Some(())
    };
    // All of it made before, it is only taken.
    if take.count >= size {
        part(
            &mut found,
            names,
            result,
            (&take.from, &take.r#type),
            0,
            size,
        )?;
        return Some(found);
    }
    let full = names.fresh(&format!("{result}.full"));
    let mut computed = op.clone();
    computed.results = vec![full.clone()];
    found.push(computed);
    let old = names.fresh(&format!("{result}.old"));
    let new = names.fresh(&format!("{result}.new"));
    let from = (take.from.as_str(), take.r#type.as_str());
    part(&mut found, names, &old, from, 0, take.count)?;
    part(&mut found, names, &new, (&full, whole), take.count, size)?;
    found.push(Operation {
        results: vec![result.clone()],
        name: runtime::CAT.name.into(),
        operands: vec![old, new],
        attributes: vec![axis(take.axis)],
        operand_types: vec![of(take.count), of(size - take.count)],
        result_types: vec![whole.clone()],
        regions: Vec::new(),
    });
    Some(found)
}

/// The attribute naming dimension `d`.
fn axis(d: usize) -> Attribute {
    Attribute {
        name: "axis".into(),
        value: Some(format!("{d} : i64")),
    }
}

/// What a rule knows of the function being gone through.
struct Known<'a> {
    values: HashMap<&'a str, Value>,
    facts: HashMap<&'a str, Facts>,
    integers: HashMap<&'a str, Vec<i64>>,
    table: Table,
}

impl Known<'_> {
    /// Whether the element of `value`, of `rank` dimensions, at every element
    /// of the block at `place` is known to be zero.
    fn zero(&self, value: &str, rank: usize, place: &Place) -> bool {
        let Some(facts) = self.facts.get(value) else {
            return false;
        };
        let at: Option<Vec<usize>> = place
            .iter()
            .enumerate()
            .map(|(d, index)| match index {
                Some(index) => usize::try_from(*index).ok(),
                // Alike all along it, any index tells of all.
                None => (!facts.differs(rank, d)).then_some(0),
            })
            .collect();
        at.is_some_and(|at| facts.get(&at) == Fact::Zero)
    }
}

/// The numbers of the parts of every value of `function`.
pub fn analyze(function: &Function) -> HashMap<&str, Value> {
    let mut known = Known {
        values: HashMap::new(),
        facts: facts::analyze(function),
        integers: constants(function),
        table: Table::default(),
    };
    for argument in &function.arguments {
        let dims = read_type(&argument.r#type).1.unwrap_or_default();
        let given = Expr::Given(format!("argument {}", argument.id));
        let whole = known.table.number(given, dims.clone());
        let value = Value::of(&mut known.table, dims, whole);
        known.values.insert(&argument.id, value);
    }
    for (at, op) in function.operations.iter().enumerate() {
        for (result, (name, r#type)) in op.results.iter().zip(&op.result_types).enumerate() {
            let dims = read_type(r#type).1.unwrap_or_default();
            let found = rule(op, &dims, &mut known).unwrap_or_else(|| {
                // What is not followed is the same only given the same, and
                // what leaves the function's hands only itself.
                let apart = !op.regions.is_empty() || op.name == "func.call";
                let mut read = Vec::new();
                if !apart {
                    for operand in &op.operands {
                        read.push(whole(&mut known, operand));
                    }
                }
                let own = if apart { at.to_string() } else { String::new() };
                let written = format!("{} {result} {own} {}", op.name, attributes(op));
                let computed = Expr::Computed(written, read);
                let block = known.table.number(computed, dims.clone());
                Value::of(&mut known.table, dims.clone(), block)
            });
            known.values.insert(name, found);
        }
    }
    known.values
}

/// The number of all of `value`, or one of its own if it is not followed.
fn whole(known: &mut Known<'_>, value: &str) -> u32 {
    match known.values.get(value) {
        Some(found) => {
            let place = vec![None; found.dims.len()];
            found.block(&mut known.table, &place)
        }
        None => known
            .table
            .number(Expr::Given(format!("value {value}")), Vec::new()),
    }
}

/// The attributes of `op`, as it is told apart by them.
fn attributes(op: &Operation) -> String {
    let written = op
        .attributes
        .iter()
        .map(|a| format!("{}={}", a.name, a.value.as_deref().unwrap_or("")));
    written.collect::<Vec<_>>().join(" ")
}

/// The place in operand `dims` read for `place` of a result of `rank`
/// dimensions it is broadcast to.
fn broadcast(dims: &[Option<i64>], place: &Place, rank: usize) -> Option<Place> {
    let lead = rank.checked_sub(dims.len())?;
    let at = dims.iter().enumerate().map(|(d, size)| {
        let index = place[lead + d]?;
        Some(if *size == Some(1) { 0 } else { index })
    });
    Some(at.collect())
}

/// The parts of the result of `op`, of `dims`, if it is one followed.
fn rule(op: &Operation, dims: &Shape, known: &mut Known<'_>) -> Option<Value> {
    if op.results.len() != 1 || !op.regions.is_empty() {
        return None;
    }
    let name = op.name.as_str();
    let rank = dims.len();
    let shapes: Vec<Option<Shape>> = op.operand_types.iter().map(|t| read_type(t).1).collect();
    let attribute = |name: &str| {
        let found = op.attributes.iter().find(|a| a.name == name)?;
        found.value.as_deref()
    };
    let integer =
        |name: &str| -> Option<i64> { attribute(name)?.strip_suffix(" : i64")?.parse().ok() };
    if name == runtime::CONSTANT.name {
        return constant(attribute("value")?, dims, &mut known.table);
    }
    if name == runtime::WEIGHT.name {
        let given = Expr::Given(format!("weight {}", attributes(op)));
        let whole = known.table.number(given, dims.clone());
        return Some(Value::of(&mut known.table, dims.clone(), whole));
    }
    // The operands followed, each with its dimensions.
    let input = |at: usize| Some((op.operands.get(at)?.as_str(), shapes.get(at)?.as_ref()?));
    let integers =
        |at: usize, known: &Known<'_>| known.integers.get(op.operands.get(at)?.as_str()).cloned();
    let elementwise = ELEMENTWISE.iter().any(|def| def.name == name);
    if elementwise || name == runtime::EXPAND.name {
        let written = format!("{name} {}", attributes(op));
        let count = if elementwise { op.operands.len() } else { 1 };
        let operands: Vec<Option<(&str, &Shape)>> = (0..count)
            .map(|at| match op.operand_types[at] == "none" {
                true => Some(None),
                false => input(at).map(Some),
            })
            .collect::<Option<_>>()?;
        for (value, shape) in operands.iter().flatten() {
            known.values.get(value)?;
            rank.checked_sub(shape.len())?;
        }
        return Some(Value::new(dims.clone(), |place| {
            let read: Vec<u32> = operands
                .iter()
                .flatten()
                .filter_map(|(value, shape)| {
                    let at = broadcast(shape, place, rank)?;
                    Some(known.values[value].block(&mut known.table, &at))
                })
                .collect();
            let shape = block_of(dims, place);
            // Repeating nothing, an `expand` gives what it was given.
            match read[..] {
                [one] if !elementwise && *known.table.shape(one) == shape => one,
                _ => known
                    .table
                    .number(Expr::Computed(written.clone(), read), shape),
            }
        }));
    }
    let (first, of) = input(0)?;
    known.values.get(first)?;
    let regroups = [&runtime::RESHAPE, &runtime::SQUEEZE, &runtime::UNSQUEEZE];
    if regroups.iter().any(|def| def.name == name) {
        return Some(Value::new(dims.clone(), |place| {
            let mut at = vec![None; of.len()];
            // The dimensions of the result that are one of the input's, which
            // the others keep the order of the elements without.
            let mut left = place.clone();
            let mut rest: Shape = Vec::new();
            let mut parts = Vec::new();
            for (d, index) in place.iter().enumerate() {
                let found = index.and_then(|_| counterpart(dims, of, d));
                match found.filter(|&e| at[e].is_none()) {
                    Some(e) => {
                        at[e] = *index;
                        left[d] = None;
                    }
                    None => {
                        if let Some(index) = index {
                            parts.push((rest.len(), *index));
                        }
                        rest.push(dims[d]);
                    }
                }
            }
            let read = known.values[first].block(&mut known.table, &at);
            let mut found = known.table.reshape(read, rest);
            for (axis, index) in parts.into_iter().rev() {
                found = known.table.part(found, axis, index);
            }
            found
        }));
    }
    if name == runtime::PERMUTE.name {
        let inside = attribute("perm")?.strip_prefix('[')?.strip_suffix(']')?;
        let order: Vec<usize> = match inside.trim() {
            "" => (0..rank).rev().collect(),
            list => list
                .split(',')
                .map(|d| d.trim().parse().ok())
                .collect::<Option<_>>()?,
        };
        (order.len() == rank && of.len() == rank && order.iter().all(|&d| d < rank))
            .then_some(())?;
        return Some(Value::new(dims.clone(), |place| {
            let mut at = vec![None; rank];
            for (d, &from) in order.iter().enumerate() {
                at[from] = place[d];
            }
            let read = known.values[first].block(&mut known.table, &at);
            // The order of the dimensions left whole.
            let whole: Vec<usize> = (0..rank)
                .filter(|&d| place[d].is_none())
                .map(|d| order[d])
                .collect();
            if whole.is_sorted() {
                return read;
            }
            let mut sorted = whole.clone();
            sorted.sort_unstable();
            let among: Vec<usize> = whole
                .iter()
                .filter_map(|d| sorted.iter().position(|s| s == d))
                .collect();
            let written = Expr::Computed(format!("permute {among:?}"), vec![read]);
            known.table.number(written, block_of(dims, place))
        }));
    }
    if name == runtime::SLICE.name {
        let given = |at: usize| op.operand_types.get(at).is_some_and(|t| t != "none");
        let (starts, ends) = (integers(1, known)?, integers(2, known)?);
        let count = starts.len();
        let axes = match given(3) {
            true => integers(3, known)?,
            false => (0..i64::try_from(count).ok()?).collect(),
        };
        let steps = match given(4) {
            true => integers(4, known)?,
            false => vec![1; count],
        };
        ([ends.len(), axes.len(), steps.len()] == [count; 3] && of.len() == rank).then_some(())?;
        // For each dimension taken a part of, where it starts and its step.
        let mut taken: Vec<Option<(i64, i64)>> = vec![None; rank];
        for ((start, axis), step) in starts.into_iter().zip(axes).zip(steps) {
            let along = wrap(axis, rank)?;
            let size = of[along]?;
            let start = if start < 0 {
                start.saturating_add(size)
            } else {
                start
            };
            let (low, high) = if step > 0 { (0, size) } else { (0, size - 1) };
            (step != 0).then_some(())?;
            taken[along] = Some((start.max(low).min(high), step));
        }
        return Some(Value::new(dims.clone(), |place| {
            let mut cut = String::new();
            let at: Place = place
                .iter()
                .zip(&taken)
                .enumerate()
                .map(|(d, (index, taken))| match (index, taken) {
                    (Some(index), Some((start, step))) => Some(start + index * step),
                    (None, Some((start, step))) => {
                        cut += &format!("{d}: {start} {step} {:?} ", dims[d]);
                        None
                    }
                    (index, None) => *index,
                })
                .collect();
            let read = known.values[first].block(&mut known.table, &at);
            match cut.is_empty() {
                true => read,
                false => {
                    let written = Expr::Computed(format!("slice {cut}"), vec![read]);
                    known.table.number(written, block_of(dims, place))
                }
            }
        }));
    }
    if name == runtime::TAKE.name {
        let (_, indices) = input(1)?;
        let values = integers(1, known)?;
        let axis = wrap(integer("axis")?, of.len())?;
        let named = indices.len();
        (named < 2 && of.len() + named == rank + 1).then_some(())?;
        let size = of[axis]?;
        let places: Vec<i64> = values
            .iter()
            .map(|&i| (-size..size).contains(&i).then(|| (i + size) % size))
            .collect::<Option<_>>()?;
        // Told apart where they name, or there is one with no dimension.
        (named == 0 || indexed(dims).contains(&axis)).then_some(())?;
        return Some(Value::new(dims.clone(), |place| {
            let mut at = place.clone();
            let index = match named {
                0 => places.first().copied(),
                _ => {
                    let i = at.remove(axis).unwrap_or(0);
                    usize::try_from(i).ok().and_then(|i| places.get(i).copied())
                }
            };
            at.insert(axis, index);
            known.values[first].block(&mut known.table, &at)
        }));
    }
    if name == runtime::CAT.name {
        let axis = wrap(integer("axis")?, rank)?;
        let parts: Vec<(&str, i64)> = (0..op.operands.len())
            .map(|at| {
                let (value, shape) = input(at)?;
                known.values.get(value)?;
                (shape.len() == rank).then_some(())?;
                Some((value, shape[axis]?))
            })
            .collect::<Option<_>>()?;
        if !indexed(dims).contains(&axis) {
            // Along an axis not told apart, the parts are put together.
            let written = format!("{name} {axis}");
            return Some(Value::new(dims.clone(), |place| {
                let read = parts
                    .iter()
                    .map(|(value, _)| known.values[value].block(&mut known.table, place))
                    .collect();
                let computed = Expr::Computed(written.clone(), read);
                known.table.number(computed, block_of(dims, place))
            }));
        }
        return Some(Value::new(dims.clone(), |place| {
            let mut index = place[axis].unwrap_or(0);
            let mut at = place.clone();
            for &(value, size) in &parts {
                if index < size {
                    at[axis] = Some(index);
                    return known.values[value].block(&mut known.table, &at);
                }
                index -= size;
            }
            let none = Expr::Given("past the parts of a cat".into());
            known.table.number(none, block_of(dims, place))
        }));
    }
    if name == runtime::UPDATE_SLICE.name {
        let (update, size) = input(1)?;
        known.values.get(update)?;
        let starts = integers(2, known)?;
        (of.len() == rank && size.len() == rank && starts.len() == rank).then_some(())?;
        let told = indexed(dims);
        // Whether what is not told apart is written over whole: of the same
        // size, which one not known is not told to be.
        let whole = (0..rank)
            .filter(|d| !told.contains(d))
            .all(|d| starts[d] == 0 && size[d].is_some() && size[d] == of[d]);
        let sizes: Vec<i64> = (0..rank)
            .map(|d| if told.contains(&d) { size[d] } else { Some(0) })
            .collect::<Option<_>>()?;
        return Some(Value::new(dims.clone(), |place| {
            let within = told.iter().all(|&d| {
                let index = place[d].unwrap_or(0) - starts[d];
                (0..sizes[d]).contains(&index)
            });
            let before = known.values[first].block(&mut known.table, place);
            if !within {
                return before;
            }
            let at: Place = place
                .iter()
                .zip(&starts)
                .enumerate()
                .map(|(d, (index, start))| match told.contains(&d) {
                    true => index.map(|i| i - start),
                    false => *index,
                })
                .collect();
            let written = known.values[update].block(&mut known.table, &at);
            match whole {
                true => written,
                false => {
                    let both = Expr::Computed(format!("update {starts:?}"), vec![before, written]);
                    known.table.number(both, block_of(dims, place))
                }
            }
        }));
    }
    // Making one element of all along the axes reduced, kept as dimensions.
    if [runtime::MEAN_DIM.name, runtime::SUM_DIM.name].contains(&name) {
        (integer("keepdims")? == 1 && of.len() == rank).then_some(())?;
        let axes = match op.operand_types.get(1).is_some_and(|t| t != "none") {
            true => integers(1, known)?,
            false => Vec::new(),
        };
        let all = axes.is_empty();
        if all && integer("noop_with_empty_axes")? != 0 {
            return None;
        }
        let mut reduced = vec![all; rank];
        for axis in axes {
            reduced[wrap(axis, rank)?] = true;
        }
        let written = format!("{name} {reduced:?}");
        return Some(Value::new(dims.clone(), |place| {
            let at: Place = place
                .iter()
                .zip(&reduced)
                .map(|(index, &reduced)| index.filter(|_| !reduced))
                .collect();
            let read = known.values[first].block(&mut known.table, &at);
            let computed = Expr::Computed(written.clone(), vec![read]);
            known.table.number(computed, block_of(dims, place))
        }));
    }
    if name == runtime::SOFTMAX.name {
        let axis = wrap(integer("axis")?, rank)?;
        let size = indexed(dims).contains(&axis).then(|| dims[axis])??;
        (of == dims).then_some(())?;
        let result = op.results.first()?.as_str();
        return Some(Value::new(dims.clone(), |place| {
            let shape = block_of(dims, place);
            if known.zero(result, rank, place) {
                return known.table.number(Expr::Given("zeros".into()), shape);
            }
            // The element weighed, and all those weighed with it, in order.
            let mut read = vec![known.values[first].block(&mut known.table, place)];
            let mut at = place.clone();
            for other in 0..size {
                at[axis] = Some(other);
                if !known.zero(result, rank, &at) {
                    read.push(known.values[first].block(&mut known.table, &at));
                }
            }
            let written = Expr::Computed("softmax".into(), read);
            known.table.number(written, shape)
        }));
    }
    if name == runtime::MATMUL.name {
        let (second, right) = input(1)?;
        known.values.get(second)?;
        (of.len() >= 2 && right.len() >= 2 && rank >= 2).then_some(())?;
        // The dimensions of the two sides, with that they share left whole.
        let sides = |place: &Place| {
            let batch = rank - 2;
            let side = |dims: &Shape, matrix: [Option<i64>; 2]| {
                let own = dims.len() - 2;
                let lead = batch.checked_sub(own)?;
                let mut at: Place = (0..own)
                    .map(|d| {
                        let index = place[lead + d]?;
                        Some(if dims[d] == Some(1) { 0 } else { index })
                    })
                    .collect();
                at.extend(matrix);
                Some(at)
            };
            Some((
                side(of, [place[batch], None])?,
                side(right, [None, place[batch + 1]])?,
            ))
        };
        sides(&vec![None; rank])?;
        let inner = of[of.len() - 1].filter(|_| indexed(of).contains(&(of.len() - 1)));
        let inner = inner.filter(|_| indexed(right).contains(&(right.len() - 2)));
        return Some(Value::new(dims.clone(), |place| {
            let (mut a, mut b) = sides(place).unwrap_or_default();
            let (along, across) = (of.len() - 1, right.len() - 2);
            let mut read = Vec::new();
            match inner {
                // A term at a time, those that are zero left out.
                Some(inner) => {
                    for k in 0..inner {
                        (a[along], b[across]) = (Some(k), Some(k));
                        if known.zero(first, of.len(), &a) {
                            continue;
                        }
                        read.push(known.values[first].block(&mut known.table, &a));
                        read.push(known.values[second].block(&mut known.table, &b));
                    }
                }
                None => {
                    read.push(known.values[first].block(&mut known.table, &a));
                    read.push(known.values[second].block(&mut known.table, &b));
                }
            }
            let terms = if inner.is_some() { "terms" } else { "whole" };
            let written = Expr::Computed(format!("matmul {terms}"), read);
            known.table.number(written, block_of(dims, place))
        }));
    }
    if name == runtime::MATMUL_NBITS.name {
        (of.len() == rank && rank >= 1).then_some(())?;
        let others: Vec<u32> = op.operands[1..]
            .iter()
            .map(|operand| whole(known, operand))
            .collect();
        let written = format!("{name} {}", attributes(op));
        return Some(Value::new(dims.clone(), |place| {
            // The rows of the input; the columns are those of the weights.
            let mut at = place.clone();
            let column = at[rank - 1].take();
            let mut read = vec![known.values[first].block(&mut known.table, &at)];
            read.extend(&others);
            let mut shape = block_of(dims, &at);
            if let Some(last) = shape.last_mut() {
                *last = dims[rank - 1];
            }
            let computed = Expr::Computed(written.clone(), read);
            let found = known.table.number(computed, shape.clone());
            match column {
                Some(column) => known.table.part(found, shape.len() - 1, column),
                None => found,
            }
        }));
    }
    None
}

/// The parts of a constant written as `value`: told by the elements they hold,
/// if those are few enough to be read.
fn constant(value: &str, dims: &Shape, table: &mut Table) -> Option<Value> {
    let literal = Literal::read(value);
    let contents = literal.as_ref().and_then(|l| l.contents.as_ref());
    let Some(contents) = contents else {
        let given = Expr::Given(format!("constant {value}"));
        let whole = table.number(given, dims.clone());
        return Some(Value::of(table, dims.clone(), whole));
    };
    let sizes: Vec<i64> = dims.iter().copied().collect::<Option<_>>()?;
    // The element type, as the attribute ends.
    let element = value.rsplit(['x', '<']).next()?;
    Some(Value::new(dims.clone(), |place| {
        let held: Vec<String> = contents
            .iter()
            .enumerate()
            .filter(|&(mut at, _)| {
                sizes.iter().zip(place).rev().all(|(&size, index)| {
                    let size = usize::try_from(size).unwrap_or(1).max(1);
                    let here = (at % size) as i64;
                    at /= size;
                    index.is_none_or(|i| i == here)
                })
            })
            .map(|(_, found)| format!("{found:?}"))
            .collect();
        let given = Expr::Given(format!("{element} {}", held.join(",")));
        table.number(given, block_of(dims, place))
    }))
}

#[cfg(test)]
mod tests;
