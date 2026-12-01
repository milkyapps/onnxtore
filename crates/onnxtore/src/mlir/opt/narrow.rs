//! Narrowing: computing no more of a value than is read.
//!
//! Where all that reads a result reads, along some dimension, a range of its
//! indices shorter than the dimension, the operation making it is made to
//! compute that range only. What it reads is cut to what it then needs with a
//! `slice`, unless that is computed for it alone and narrows too:
//!
//! ```mlir
//! %1 = "runtime.matmul"(%x, %w)          // : tensor<?x16x1024xf32>
//! %2 = "runtime.take"(%1, %five)         // the sixth of the 16 rows
//!           ──►
//! %x.narrow = "runtime.slice"(%x, ...)   // : tensor<?x1x1024xf32>
//! %1 = "runtime.matmul"(%x.narrow, %w)   // : tensor<?x1x1024xf32>
//! %2 = "runtime.take"(%1, %zero)
//! ```
//!
//! Narrowed are the element-wise operations, `permute`, `reshape`, `expand`,
//! `squeeze_dims`, `unsqueeze_dims`, `cat`, `slice`, `take`, `softmax`,
//! `mean_dim`, `sum_dim` and the matrix products, each along the dimensions it
//! can be narrowed along without computing differently: not that of a
//! reduction, among others, nor the columns of a product of anything but
//! batches of matrices, as cutting the weights of a model would cost it what
//! it saves. Only dimensions of a known size are. A `shape` reads no element,
//! and keeps whole only the dimensions whose sizes are read of its result. All
//! other operations, calls and loops among them, read and compute all, as does
//! what the function returns.
//!
//! Of a function declaring its values finite, the [facts](super::facts) about
//! them narrow more: a matrix product reads neither side for a term that is
//! zero, and a softmax is computed along its axis over what it is read at and
//! what it weighs, which gives the same there.

use std::collections::{BTreeSet, HashMap};
use std::ops::Range;

use anyhow::Result;

use super::copies::{Names, integer_constant};
use super::demand::analysis::{constants, reads};
use super::demand::{Along, Demand, wrap};
use super::facts::{self, Facts};
use super::infer::read_type;
use super::{OptContext, Pass};
use crate::mlir::ast::{Function, Module, Operation};
use crate::mlir::dialects::{runtime, wgpu};

/// The pass.
pub struct Narrow;

impl Pass for Narrow {
    fn name(&self) -> &'static str {
        "narrow"
    }

    fn run(&self, module: &mut Module, context: &mut OptContext) -> Result<bool> {
        let mut done = Done::default();
        for function in module.callees.iter_mut().chain([&mut module.function]) {
            if !function.attributes.iter().any(|a| a.name == wgpu::TARGET.0) {
                narrow(function, &mut done);
            }
        }
        context.writeln(format_args!(
            "{} values narrowed, {} slices taken",
            done.values, done.slices
        ));
        Ok(done.values > 0)
    }
}

/// How much was rewritten.
#[derive(Default)]
struct Done {
    values: usize,
    slices: usize,
}

/// The range of indices kept along each dimension of a tensor, `None`, or no
/// entry at all, keeping all of them.
type Kept = Vec<Option<Range<i64>>>;

fn along(kept: &Kept, dimension: usize) -> Option<&Range<i64>> {
    kept.get(dimension).and_then(Option::as_ref)
}

/// What an operation that can be narrowed is to become.
struct Plan {
    /// What it computes of its result.
    result: Kept,
    /// What it then reads of each operand.
    needs: Vec<Kept>,
    /// For a `take` of known indices, those, counted from the start.
    places: Option<Vec<i64>>,
    /// For a narrowed `reshape` or `expand`, the shape it is to give.
    shape: Option<Shape>,
}

/// The shape of a narrowed `reshape` or `expand`.
enum Shape {
    /// All of it, that of the operation being known.
    Known(Vec<i64>),
    /// The sizes to write over that of the operation, each with its dimension.
    Written(Vec<(usize, i64)>),
}

/// The elements of the operands whose value is known while compiling.
type Values<'a> = &'a dyn Fn(&str) -> Option<Vec<i64>>;

/// The facts known of the values of a function.
type Known<'a> = HashMap<&'a str, Facts>;

/// For each operation of a block, what it is to become, if it can be narrowed:
/// going back, so that all that reads a value says what it needs of it before
/// the operation making it is come to.
fn plans(operations: &[Operation], values: Values<'_>, known: &Known<'_>) -> Vec<Option<Plan>> {
    let mut wanted: HashMap<&str, Demand> = HashMap::new();
    // The dimensions of values whose sizes are read, which are to stay.
    let mut held: HashMap<&str, BTreeSet<usize>> = HashMap::new();
    let mut plans: Vec<Option<Plan>> = operations
        .iter()
        .rev()
        .map(|op| {
            let of_result = op.results.first().and_then(|r| wanted.get(r.as_str()));
            let of_result = of_result.unwrap_or(&Demand::All);
            // A `shape` reads no element, and stays as it is.
            if let (Some(sizes), [operand]) = (sizes_read(op, of_result), &op.operands[..]) {
                held.entry(operand).or_default().extend(sizes);
                return None;
            }
            let stay = op.results.first().and_then(|r| held.get(r.as_str()));
            let Some(found) = plan(op, of_result, stay, values, known) else {
                for inner in op.nested() {
                    for operand in &inner.operands {
                        wanted.insert(operand, Demand::All);
                    }
                }
                return None;
            };
            for (operand, needs) in op.operands.iter().zip(&found.needs) {
                let sets = needs.iter().map(|range| match range {
                    Some(range) => Along::These(range.clone().collect()),
                    None => Along::All,
                });
                wanted
                    .entry(operand)
                    .or_insert(Demand::Nothing)
                    .join(&Demand::within(sets.collect()));
            }
            Some(found)
        })
        .collect();
    plans.reverse();
    plans
}

/// For a `shape`, the dimensions of its operand whose sizes are `wanted` of its
/// result.
fn sizes_read(op: &Operation, wanted: &Demand) -> Option<Vec<usize>> {
    if op.name != runtime::SHAPE.name {
        return None;
    }
    let rank = i64::try_from(shapes(op).into_iter().next()??.len()).ok()?;
    // As the runtime bounds them.
    let bound = |name: &str| {
        let v = integer(op, name)?;
        let v = if v < 0 { v.saturating_add(rank) } else { v };
        usize::try_from(v.clamp(0, rank)).ok()
    };
    let (start, end) = (bound("start")?, bound("end")?);
    let read = |at: usize| match wanted {
        Demand::Nothing => false,
        Demand::All => true,
        Demand::Box(sets) => match sets.first() {
            Some(Along::These(these)) => i64::try_from(at).is_ok_and(|at| these.contains(&at)),
            _ => true,
        },
    };
    Some(
        (start..end.max(start))
            .filter(|&d| read(d - start))
            .collect(),
    )
}

/// What `op` is to become if `wanted` is needed of its result, keeping whole
/// the dimensions that `stay`; `None` if it cannot be narrowed, and so reads
/// all it reads.
fn plan(
    op: &Operation,
    wanted: &Demand,
    stay: Option<&BTreeSet<usize>>,
    values: Values<'_>,
    known: &Known<'_>,
) -> Option<Plan> {
    let ([_], [r#type]) = (op.results.as_slice(), op.result_types.as_slice()) else {
        return None;
    };
    if !op.regions.is_empty() {
        return None;
    }
    let dims = read_type(r#type).1?;
    let mut can = narrowable(op, &dims, values)?;
    // Of no elements there is nothing to save, and what a range of them reads
    // is not told by their indices.
    if dims.contains(&Some(0)) {
        can.clear();
    }
    can.retain(|d| stay.is_none_or(|stay| !stay.contains(d)));
    let mut result: Kept = dims
        .iter()
        .enumerate()
        .map(|(d, size)| hull(wanted, d, (*size)?).filter(|_| can.contains(&d)))
        .collect();
    let needs = needs(op, &dims, &result, values, known);
    // A softmax computes along its axis all it reads: what is read of its
    // result, and what it weighs.
    if op.name == runtime::SOFTMAX.name {
        let axis = wrap(integer(op, "axis")?, dims.len())?;
        let read = needs.first().and_then(|input| along(input, axis).cloned());
        // Unless its size is to stay, in which case all of it is read.
        if can.contains(&axis) {
            *result.get_mut(axis)? = read;
        } else if read.is_some() {
            return None;
        }
    }
    let places = taken(op, values);
    let shape = match result.iter().any(Option::is_some) {
        true if op.name == runtime::RESHAPE.name => reshaped(op, &dims, &result, values),
        true if op.name == runtime::EXPAND.name => expanded(op, &result, values),
        _ => None,
    };
    Some(Plan {
        result,
        needs,
        places,
        shape,
    })
}

/// The smallest range holding the indices `demand` needs along a dimension of
/// `size`, if it is not all of them.
fn hull(demand: &Demand, dimension: usize, size: i64) -> Option<Range<i64>> {
    let Demand::Box(sets) = demand else {
        return None;
    };
    let Along::These(these) = sets.get(dimension)? else {
        return None;
    };
    let range = *these.first()?..these.last()? + 1;
    (range.start >= 0 && range.end <= size && range != (0..size)).then_some(range)
}

/// The dimensions of each operand.
fn shapes(op: &Operation) -> Vec<Option<Vec<Option<i64>>>> {
    op.operand_types.iter().map(|t| read_type(t).1).collect()
}

fn attribute<'a>(op: &'a Operation, name: &str) -> Option<&'a str> {
    op.attributes
        .iter()
        .find(|a| a.name == name)
        .and_then(|a| a.value.as_deref())
}

/// `5 : i64`
fn integer(op: &Operation, name: &str) -> Option<i64> {
    attribute(op, name)?.strip_suffix(" : i64")?.parse().ok()
}

/// The value of an operand holding integers, none if it is omitted.
fn given(op: &Operation, operand: usize, values: Values<'_>) -> Option<Option<Vec<i64>>> {
    match op.operand_types.get(operand) {
        Some(r#type) if r#type != "none" => values(op.operands.get(operand)?).map(Some),
        _ => Some(None),
    }
}

pub(super) const ELEMENTWISE: [&runtime::OpDef; 24] = [
    &runtime::ADD,
    &runtime::SUB,
    &runtime::MUL,
    &runtime::DIV,
    &runtime::POWF,
    &runtime::MAX_PAIR,
    &runtime::NEG,
    &runtime::RECIP,
    &runtime::SQRT,
    &runtime::LOG,
    &runtime::SIN,
    &runtime::COS,
    &runtime::EQUAL,
    &runtime::LOWER,
    &runtime::LOWER_EQUAL,
    &runtime::BOOL_AND,
    &runtime::SELECT,
    &runtime::CLAMP,
    &runtime::CAST,
    &runtime::RELU,
    &runtime::SIGMOID,
    &runtime::TANH,
    &runtime::ELU,
    &runtime::GELU,
];

/// The dimensions of the result, of `dims`, that `op` can compute a range of;
/// `None` if it is not one that is narrowed.
pub(super) fn narrowable(
    op: &Operation,
    dims: &[Option<i64>],
    values: Values<'_>,
) -> Option<BTreeSet<usize>> {
    let shapes = shapes(op);
    let input = shapes.first()?.as_ref()?;
    let rank = dims.len();
    let known = (0..rank).filter(|&d| dims[d].is_some());
    // Whether an operand has, where `dims` has dimension `d` once the last
    // `trailing` dimensions of both are put aside, its size or one.
    let broadcasts = |operand: &[Option<i64>], d: usize, among: usize, trailing: usize| {
        let own = operand.len().saturating_sub(trailing);
        among
            .checked_sub(own)
            .is_some_and(|lead| d < lead || [Some(1), dims[d]].contains(&operand[d - lead]))
    };
    // The dimensions the operand `input` keeps as they are, but for `but`.
    let kept = |but: &dyn Fn(usize) -> bool| -> BTreeSet<usize> {
        known
            .clone()
            .filter(|&d| !but(d) && input.get(d) == Some(&dims[d]))
            .collect()
    };
    let name = op.name.as_str();
    let found = if ELEMENTWISE.iter().any(|def| def.name == name) {
        let present = || {
            shapes
                .iter()
                .zip(&op.operand_types)
                .filter(|(_, t)| *t != "none")
        };
        if present().any(|(shape, _)| shape.is_none()) {
            return None;
        }
        known
            .filter(|&d| {
                present()
                    .all(|(shape, _)| shape.as_ref().is_some_and(|s| broadcasts(s, d, rank, 0)))
            })
            .collect()
    } else if name == runtime::PERMUTE.name {
        known.collect()
    } else if name == runtime::CAT.name {
        let axis = wrap(integer(op, "axis")?, rank)?;
        known
            .filter(|&d| {
                d != axis
                    && shapes
                        .iter()
                        .all(|s| s.as_ref().is_some_and(|s| s.get(d) == Some(&dims[d])))
            })
            .collect()
    } else if name == runtime::SOFTMAX.name {
        // Along its axis too, as far as what it weighs allows.
        kept(&|_| false)
    } else if name == runtime::EXPAND.name {
        // As many sizes as it is given, each to be written where the result is
        // narrowed along its dimension.
        let [Some(length)] = shapes.get(1)?.as_deref()? else {
            return None;
        };
        let lead = rank.checked_sub(input.len())?;
        usize::try_from(*length).ok().filter(|&l| l <= rank)?;
        known
            .filter(|&d| {
                // The input's size, or one it repeats.
                d < lead || [Some(1), dims[d]].contains(&input[d - lead])
            })
            .collect()
    } else if name == runtime::MEAN_DIM.name || name == runtime::SUM_DIM.name {
        // Only where the dimensions of the result are those of the input.
        if integer(op, "keepdims")? != 1 {
            return None;
        }
        let axes = given(op, 1, values)?.unwrap_or_default();
        let reduced = match axes.is_empty() {
            true if integer(op, "noop_with_empty_axes")? == 0 => (0..rank).collect(),
            _ => axes
                .iter()
                .map(|&axis| wrap(axis, rank))
                .collect::<Option<BTreeSet<usize>>>()?,
        };
        kept(&|d| reduced.contains(&d))
    } else if name == runtime::MATMUL.name {
        let right = shapes.get(1)?.as_ref()?;
        if input.is_empty() || right.is_empty() {
            return None;
        }
        let (row, column) = (input.len() > 1, right.len() > 1);
        let batch = rank.checked_sub(usize::from(row) + usize::from(column))?;
        known
            .filter(|&d| {
                if d < batch {
                    [input, right]
                        .iter()
                        .all(|operand| broadcasts(operand, d, batch, 2))
                } else if row && d == batch {
                    input.get(input.len() - 2) == Some(&dims[d])
                } else {
                    // The columns, of batches of matrices.
                    right.len() > 2 && right.last() == Some(&dims[d])
                }
            })
            .collect()
    } else if name == runtime::MATMUL_NBITS.name {
        if input.len() != rank {
            return None;
        }
        kept(&|d| d + 1 == rank)
    } else if name == runtime::SQUEEZE.name || name == runtime::UNSQUEEZE.name {
        // Without axes, a `squeeze_dims` would take away a dimension narrowed
        // to one index.
        if op.operand_types.get(1).is_none_or(|t| t == "none") {
            return None;
        }
        known
            .filter(|&d| counterpart(dims, input, d).is_some())
            .collect()
    } else if name == runtime::RESHAPE.name {
        let shape = values(op.operands.get(1)?);
        // As many sizes as the result has, to be written one by one.
        if shapes.get(1)?.as_deref() != Some(&[i64::try_from(rank).ok()]) {
            return None;
        }
        known
            .filter(|&d| {
                // A zero copies the size of the input where it stands, which
                // is to stay what it is unless that is this dimension. Where
                // the shape is not known, any size may be zero, and is to be
                // written over with that of the result, which is to be known.
                counterpart(dims, input, d).is_some_and(|e| {
                    e == d
                        || match &shape {
                            Some(shape) => shape.get(e) != Some(&0),
                            None => dims.get(e).is_none_or(Option::is_some),
                        }
                })
            })
            .collect()
    } else if name == runtime::TAKE.name {
        let indices = shapes.get(1)?.as_ref()?;
        let axis = wrap(integer(op, "axis")?, input.len())?;
        if input.len() + indices.len() != rank + 1 {
            return None;
        }
        known
            .filter(|&d| {
                let from = if d < axis {
                    Some(d)
                } else {
                    d.checked_sub(axis + indices.len()).map(|d| axis + 1 + d)
                };
                from.is_some_and(|from| input.get(from) == Some(&dims[d]))
            })
            .collect()
    } else if name == runtime::SLICE.name {
        if input.len() != rank {
            return None;
        }
        let sliced = sliced(op, rank, values)?;
        kept(&|d| sliced.contains(&d))
    } else {
        return None;
    };
    Some(found)
}

/// The dimensions of the input a `slice` takes a part of.
fn sliced(op: &Operation, rank: usize, values: Values<'_>) -> Option<BTreeSet<usize>> {
    match given(op, 3, values)? {
        Some(axes) => axes.iter().map(|&axis| wrap(axis, rank)).collect(),
        None => Some((0..given(op, 1, values)??.len()).collect()),
    }
}

/// The dimension of `input` that is dimension `d` of `result`, under another
/// shape of the same elements in the same order: one of its size, with as many
/// elements before it, or after it, all of whose sizes are known. The shapes
/// holding as many elements, they then have as many on the other side too.
pub(super) fn counterpart(
    result: &[Option<i64>],
    input: &[Option<i64>],
    d: usize,
) -> Option<usize> {
    // How many elements the dimensions hold, if all their sizes are known.
    let count = |dims: &[Option<i64>]| {
        dims.iter()
            .try_fold(1_i64, |count, size| count.checked_mul((*size)?))
    };
    let size = result[d]?;
    let (before, after) = (count(&result[..d]), count(&result[d + 1..]));
    // Of no elements, the other side may hold any number.
    if size == 0 || before == Some(0) || after == Some(0) {
        return None;
    }
    (0..input.len()).find(|&e| {
        input[e] == Some(size)
            && (before.is_some() && count(&input[..e]) == before
                || after.is_some() && count(&input[e + 1..]) == after)
    })
}

/// What `op` reads of each operand to compute `result` of its result, of
/// `dims`.
fn needs(
    op: &Operation,
    dims: &[Option<i64>],
    result: &Kept,
    values: Values<'_>,
    known: &Known<'_>,
) -> Vec<Kept> {
    let shapes = shapes(op);
    let regroups = [&runtime::RESHAPE, &runtime::SQUEEZE, &runtime::UNSQUEEZE];
    if regroups.iter().any(|def| def.name == op.name) {
        let mut needs = vec![Kept::new(); op.operands.len()];
        if let Some(Some(input)) = shapes.first() {
            let mut of_input = vec![None; input.len()];
            for (d, range) in result.iter().enumerate() {
                if let Some(e) = range.as_ref().and_then(|_| counterpart(dims, input, d)) {
                    of_input[e].clone_from(range);
                }
            }
            needs[0] = of_input;
        }
        return needs;
    }
    let sets = result.iter().map(|range| match range {
        Some(range) => Along::These(range.clone().collect()),
        None => Along::All,
    });
    let found = reads(op, &[Demand::within(sets.collect())], values, known);
    let mut needs: Vec<Kept> = found
        .iter()
        .zip(&shapes)
        .map(|(demand, shape)| {
            let dims = shape.iter().flatten().enumerate();
            dims.map(|(d, size)| hull(demand, d, (*size)?)).collect()
        })
        .collect();
    // A `slice` takes what it did along the dimensions it takes parts of.
    if op.name == runtime::SLICE.name
        && let Some(Some(input)) = shapes.first()
        && let Some(of_input) = needs.first_mut()
        && let Some(sliced) = sliced(op, input.len(), values)
    {
        for d in sliced {
            if let Some(range) = of_input.get_mut(d) {
                *range = None;
            }
        }
    }
    needs
}

/// The indices of a `take`, counted from the start, if they are known.
fn taken(op: &Operation, values: Values<'_>) -> Option<Vec<i64>> {
    if op.name != runtime::TAKE.name {
        return None;
    }
    let input = shapes(op).into_iter().next()??;
    let axis = wrap(integer(op, "axis")?, input.len())?;
    let size = input[axis]?;
    given(op, 1, values)??
        .into_iter()
        .map(|index| {
            let place = if index < 0 { index + size } else { index };
            (0..size).contains(&place).then_some(place)
        })
        .collect()
}

/// The shape a `reshape` is to give for its result to have `result` of it.
fn reshaped(
    op: &Operation,
    dims: &[Option<i64>],
    result: &Kept,
    values: Values<'_>,
) -> Option<Shape> {
    let input = shapes(op).into_iter().next()??;
    let lengths = result
        .iter()
        .enumerate()
        .filter_map(|(d, range)| Some((d, range.as_ref()?.end - range.as_ref()?.start)));
    let Some(mut shape) = values(op.operands.get(1)?) else {
        let mut written: Vec<(usize, i64)> = lengths.collect();
        // A zero would copy the size of a dimension of the input cut now to a
        // dimension of the result not narrowed: the result's own is written
        // there.
        let copied: Vec<(usize, i64)> = written
            .iter()
            .filter_map(|&(d, _)| counterpart(dims, &input, d).filter(|&e| e != d))
            .filter(|&e| result.get(e).is_some_and(Option::is_none))
            .filter_map(|e| Some((e, (*dims.get(e)?)?)))
            .collect();
        written.extend(copied);
        return Some(Shape::Written(written));
    };
    for (d, length) in lengths {
        let size = shape.get_mut(d)?;
        // A size to be inferred still is, and one copied from the dimension of
        // the input that this one is comes narrowed.
        let copied = *size == 0 && counterpart(dims, &input, d) == Some(d);
        if *size != -1 && !copied {
            *size = length;
        }
    }
    Some(Shape::Known(shape))
}

/// The shape an `expand` is to give for its result to have `result` of it. The
/// sizes it is given are those of the last dimensions of the result.
fn expanded(op: &Operation, result: &Kept, values: Values<'_>) -> Option<Shape> {
    let shapes = shapes(op);
    let [Some(length)] = shapes.get(1)?.as_deref()? else {
        return None;
    };
    let lead = result.len().checked_sub(usize::try_from(*length).ok()?)?;
    let lengths = result.iter().enumerate().filter_map(|(d, range)| {
        let range = range.as_ref()?;
        Some((d.checked_sub(lead)?, range.end - range.start))
    });
    let Some(mut shape) = values(op.operands.get(1)?) else {
        return Some(Shape::Written(lengths.collect()));
    };
    for (at, length) in lengths {
        let size = shape.get_mut(at)?;
        // A one keeps the size of the input, which comes narrowed.
        if *size != 1 {
            *size = length;
        }
    }
    Some(Shape::Known(shape))
}

/// `tensor<...>` of `element`, with `dims`.
fn tensor(dims: &[Option<i64>], element: &str) -> String {
    let dims: String = dims
        .iter()
        .map(|d| d.map_or_else(|| "?x".into(), |d| format!("{d}x")))
        .collect();
    format!("tensor<{dims}{element}>")
}

/// `type` with only `kept` of its dimensions.
fn narrowed(r#type: &str, kept: &Kept) -> Option<String> {
    let (element, dims) = read_type(r#type);
    let dims: Vec<Option<i64>> = dims?
        .into_iter()
        .enumerate()
        .map(|(d, size)| along(kept, d).map_or(size, |r| Some(r.end - r.start)))
        .collect();
    Some(tensor(&dims, element?))
}

/// What a slice takes along a dimension.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
struct Cut {
    dimension: usize,
    start: i64,
    end: i64,
}

/// What a rewrite knows of the values it has come by.
struct Rewrite {
    names: Names,
    /// What is computed of each narrowed value, and its type.
    values: HashMap<String, (Kept, String)>,
    /// The slices taken, by what they are of and what they take.
    slices: HashMap<(String, Vec<Cut>), String>,
    /// The `runtime.none`, once there is one.
    none: Option<String>,
    /// The operations, those made so far.
    operations: Vec<Operation>,
}

impl Rewrite {
    /// A constant vector of `values`, with a name after `wanted`.
    fn constant(&mut self, wanted: &str, r#type: &str, values: &[i64]) -> Option<String> {
        let name = self.names.fresh(wanted);
        let op = integer_constant(name.clone(), r#type, values)?;
        self.operations.push(op);
        Some(name)
    }

    /// The value holding the `cut` of `value`, of `type`.
    fn slice(&mut self, value: &str, r#type: &str, cut: Vec<Cut>) -> Option<String> {
        let key = (value.to_string(), cut);
        if let Some(found) = self.slices.get(&key) {
            return Some(found.clone());
        }
        let cut = &key.1;
        let vector = format!("tensor<{}xi64>", cut.len());
        let mut operands = vec![value.to_string()];
        let parts: [(&str, Vec<i64>); 3] = [
            ("starts", cut.iter().map(|c| c.start).collect()),
            ("ends", cut.iter().map(|c| c.end).collect()),
            (
                "axes",
                cut.iter()
                    .map(|c| i64::try_from(c.dimension).ok())
                    .collect::<Option<_>>()?,
            ),
        ];
        for (part, found) in parts {
            operands.push(self.constant(&format!("{value}.{part}"), &vector, &found)?);
        }
        let none = match &self.none {
            Some(none) => none.clone(),
            None => {
                let name = self.names.fresh("%narrow.none");
                self.operations.push(Operation {
                    results: vec![name.clone()],
                    name: runtime::NONE.name.into(),
                    operands: Vec::new(),
                    attributes: Vec::new(),
                    operand_types: Vec::new(),
                    result_types: vec!["none".into()],
                    regions: Vec::new(),
                });
                self.none.insert(name).clone()
            }
        };
        operands.push(none);
        let kept: Kept = {
            let held = self
                .values
                .get(value)
                .map(|v| v.0.clone())
                .unwrap_or_default();
            let rank = read_type(r#type).1?.len();
            (0..rank)
                .map(|d| {
                    let from = along(&held, d).map_or(0, |r| r.start);
                    match cut.iter().find(|c| c.dimension == d) {
                        Some(c) => Some(from + c.start..from + c.end),
                        None => along(&held, d).cloned(),
                    }
                })
                .collect()
        };
        let lengths: Kept = (0..kept.len())
            .map(|d| {
                cut.iter()
                    .find(|c| c.dimension == d)
                    .map(|c| c.start..c.end)
            })
            .collect();
        let sliced = narrowed(r#type, &lengths)?;
        let name = self.names.fresh(&format!("{value}.narrow"));
        let mut types = vec![r#type.to_string()];
        types.extend([vector.clone(), vector.clone(), vector, "none".into()]);
        self.operations.push(Operation {
            results: vec![name.clone()],
            name: runtime::SLICE.name.into(),
            operands,
            attributes: Vec::new(),
            operand_types: types,
            result_types: vec![sliced.clone()],
            regions: Vec::new(),
        });
        self.values.insert(name.clone(), (kept, sliced));
        self.slices.insert(key, name.clone());
        Some(name)
    }

    /// The vector holding what `shape`, of `type`, does but `size` for the
    /// `dimension`.
    fn written(
        &mut self,
        shape: &str,
        r#type: &str,
        dimension: usize,
        size: i64,
    ) -> Option<String> {
        let one = "tensor<1xi64>";
        let new = self.constant(&format!("{shape}.size"), one, &[size])?;
        let dimension = i64::try_from(dimension).ok()?;
        let at = self.constant(&format!("{shape}.at"), one, &[dimension])?;
        let name = self.names.fresh(&format!("{shape}.narrow"));
        self.operations.push(Operation {
            results: vec![name.clone()],
            name: runtime::UPDATE_SLICE.name.into(),
            operands: vec![shape.into(), new, at],
            attributes: Vec::new(),
            operand_types: vec![r#type.into(), one.into(), one.into()],
            result_types: vec![r#type.into()],
            regions: Vec::new(),
        });
        Some(name)
    }

    /// Adds `op` as it is, but for the types of the narrowed values it reads,
    /// which only a `shape` may.
    fn keep(&mut self, mut op: Operation) {
        for (operand, r#type) in op.operands.iter().zip(&mut op.operand_types) {
            if let Some((_, narrowed)) = self.values.get(operand) {
                r#type.clone_from(narrowed);
            }
        }
        self.operations.push(op);
    }

    /// Adds `op`, made what `plan` says.
    fn narrow(&mut self, mut op: Operation, plan: &Plan, done: &mut Done) -> Option<()> {
        // Along its axis, a `take` reads what there is, by other indices.
        let axis = (op.name == runtime::TAKE.name)
            .then(|| wrap(integer(&op, "axis")?, shapes(&op).first()?.as_ref()?.len()))
            .flatten();
        for k in 0..op.operands.len() {
            let value = op.operands[k].clone();
            let (held, r#type) = match self.values.get(&value) {
                Some((held, r#type)) => (held.clone(), r#type.clone()),
                None => (Kept::new(), op.operand_types[k].clone()),
            };
            op.operand_types[k].clone_from(&r#type);
            let mut cut: Vec<Cut> = plan.needs[k]
                .iter()
                .enumerate()
                .filter_map(|(d, range)| {
                    let range = range.as_ref()?;
                    let held = along(&held, d);
                    let from = held.map_or(0, |held| held.start);
                    (held != Some(range)).then(|| Cut {
                        dimension: d,
                        start: range.start - from,
                        end: range.end - from,
                    })
                })
                .collect();
            // Cutting only along its axis would save a `take` nothing, but a
            // slice made anyway does that too.
            if k == 0 && cut.iter().all(|c| axis == Some(c.dimension)) {
                cut.retain(|c| axis != Some(c.dimension));
            }
            if !cut.is_empty() {
                let before = self.slices.len();
                let sliced = self.slice(&value, &r#type, cut)?;
                done.slices += self.slices.len() - before;
                op.operand_types[k].clone_from(&self.values.get(&sliced)?.1);
                op.operands[k] = sliced;
            }
        }
        if let Some(axis) = axis
            && let Some((held, _)) = self.values.get(&op.operands[0])
            && let Some(from) = along(held, axis).map(|range| range.start)
        {
            let moved: Vec<i64> = plan.places.as_ref()?.iter().map(|i| i - from).collect();
            let r#type = op.operand_types[1].clone();
            op.operands[1] =
                self.constant(&format!("{}.narrow", op.operands[1]), &r#type, &moved)?;
        }
        match &plan.shape {
            Some(Shape::Known(shape)) => {
                let r#type = op.operand_types[1].clone();
                op.operands[1] =
                    self.constant(&format!("{}.narrow", op.operands[1]), &r#type, shape)?;
            }
            Some(Shape::Written(sizes)) => {
                for &(dimension, size) in sizes {
                    op.operands[1] =
                        self.written(&op.operands[1], &op.operand_types[1], dimension, size)?;
                }
            }
            None => {}
        }
        if plan.result.iter().any(Option::is_some) {
            let r#type = narrowed(&op.result_types[0], &plan.result)?;
            op.result_types[0].clone_from(&r#type);
            self.values
                .insert(op.results[0].clone(), (plan.result.clone(), r#type));
            done.values += 1;
        }
        self.operations.push(op);
        Some(())
    }
}

fn narrow(function: &mut Function, done: &mut Done) {
    let known: HashMap<String, Vec<i64>> = constants(function)
        .into_iter()
        .map(|(name, values)| (name.to_string(), values))
        .collect();
    let values = |name: &str| known.get(name).cloned();
    let plans = plans(&function.operations, &values, &facts::analyze(function));
    let narrows = |plan: &Plan| plan.result.iter().any(Option::is_some);
    if !plans.iter().flatten().any(narrows) {
        return;
    }
    let mut rewrite = Rewrite {
        names: Names::of(function),
        values: HashMap::new(),
        slices: HashMap::new(),
        none: None,
        operations: Vec::with_capacity(function.operations.len()),
    };
    let before = function.operations.clone();
    let mut found = Done::default();
    for (op, plan) in std::mem::take(&mut function.operations)
        .into_iter()
        .zip(&plans)
    {
        match plan {
            Some(plan) => {
                // A function that cannot be rewritten as planned stays as it
                // was.
                if rewrite.narrow(op, plan, &mut found).is_none() {
                    function.operations = before;
                    return;
                }
            }
            None => rewrite.keep(op),
        }
    }
    function.operations = rewrite.operations;
    done.values += found.values;
    done.slices += found.slices;
}

#[cfg(test)]
mod tests;
