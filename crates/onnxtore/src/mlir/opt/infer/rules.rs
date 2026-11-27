//! What follows from what: the computations behind `rule` constraints.
//!
//! A rule reads the values it depends on, as far as they are known, and tells
//! what it can of one variable of another value, or nothing yet. It never
//! guesses: what it tells holds whenever the operation runs without an error,
//! and it follows the runtime's arithmetic exactly, since folded constants
//! replace what the runtime would have computed.

use std::fmt;

use super::{Fact, Scalar, TRACKED, View, wrap};

/// An element-wise arithmetic operation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arith {
    Add,
    Sub,
    Mul,
    Div,
}

/// An element-wise operation with a boolean result.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Compare {
    Equal,
    Lower,
    LowerEqual,
    And,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Rule {
    // Shapes.
    /// The shape the operands broadcast to.
    Broadcast,
    /// The shape of `runtime.shape`: how many dimensions it gives.
    ShapeLength {
        start: i64,
        end: i64,
    },
    Reshape {
        allowzero: bool,
    },
    Permute {
        perm: Vec<i64>,
    },
    /// With the `axes` operand, or without (every dimension of size one).
    Squeeze {
        axes: bool,
    },
    Unsqueeze,
    Expand,
    /// Whether the optional `axes` and `steps` operands are there.
    Slice {
        axes: bool,
        steps: bool,
    },
    Take {
        axis: i64,
    },
    RangeLength,
    Reduce {
        keepdims: bool,
        noop: bool,
        axes: bool,
    },
    ArgReduce {
        axis: i64,
        keepdims: bool,
    },
    Matmul,
    MatmulNbits {
        n: i64,
    },
    GatherBlockQuantized {
        bits: i64,
    },
    Concat {
        axis: i64,
    },
    FullShape,

    // Contents.
    /// The contents of `runtime.shape`: the dimensions themselves.
    ShapeOf {
        start: i64,
        end: i64,
    },
    Arith(Arith),
    Compare(Compare),
    Select,
    Neg,
    Cast {
        to: String,
    },
    ExpandContents,
    SliceContents {
        axes: bool,
        steps: bool,
    },
    TakeContents {
        axis: i64,
    },
    RangeContents,
    ConcatContents {
        axis: i64,
    },
    FullContents {
        value: Scalar,
    },
}

impl Rule {
    /// What follows from `inputs`, one for each value the constraint reads.
    pub fn apply(&self, inputs: &[View]) -> Option<Fact> {
        let shape = |dims: Vec<Option<i64>>| Some(Fact::Shape(dims));
        let contents = |items: Vec<Option<Scalar>>| Some(Fact::Contents(items));
        match self {
            Rule::Broadcast => {
                let shapes: Vec<&[Option<i64>]> =
                    inputs.iter().map(|v| v.shape).collect::<Option<_>>()?;
                shape(broadcast(&shapes)?)
            }
            Rule::ShapeLength { start, end } => {
                let [x] = inputs else { return None };
                let (first, last) = shape_range(*start, *end, x.shape?.len());
                shape(vec![Some((last - first) as i64)])
            }
            Rule::ShapeOf { start, end } => {
                let [x] = inputs else { return None };
                let dims = x.shape?;
                let (first, last) = shape_range(*start, *end, dims.len());
                contents(
                    dims[first..last]
                        .iter()
                        .map(|d| d.map(Scalar::Int))
                        .collect(),
                )
            }
            Rule::Reshape { allowzero } => reshape(inputs, *allowzero).and_then(shape),
            Rule::Permute { perm } => {
                let [x] = inputs else { return None };
                let dims = x.shape?;
                if perm.is_empty() {
                    return shape(dims.iter().rev().copied().collect());
                }
                (perm.len() == dims.len()).then_some(())?;
                let order: Vec<usize> = perm
                    .iter()
                    .map(|p| axis(*p, dims.len()))
                    .collect::<Option<_>>()?;
                shape(order.iter().map(|p| dims[*p]).collect())
            }
            Rule::Squeeze { axes } => squeeze(inputs, *axes).and_then(shape),
            Rule::Unsqueeze => {
                let [x, axes] = inputs else { return None };
                let dims = x.shape?;
                let axes = ints(axes)?;
                let rank = dims.len() + axes.len();
                let mut added = vec![false; rank];
                for value in axes {
                    let index = axis(value, rank)?;
                    // A repeated axis is an error.
                    (!std::mem::replace(&mut added[index], true)).then_some(())?;
                }
                let mut old = dims.iter();
                let out = added
                    .iter()
                    .map(|new| {
                        if *new {
                            Some(Some(1))
                        } else {
                            old.next().copied()
                        }
                    })
                    .collect::<Option<_>>()?;
                shape(out)
            }
            Rule::Expand => {
                let [x, target] = inputs else { return None };
                let target = wanted(target)?;
                // A negative size is an error.
                target
                    .iter()
                    .all(|d| d.is_none_or(|d| d >= 0))
                    .then_some(())?;
                shape(broadcast(&[x.shape?, &target])?)
            }
            Rule::ExpandContents => {
                let [x, target] = inputs else { return None };
                let dims = known(x)?;
                let target = ints(target)?;
                let out: Vec<i64> = broadcast(&[&some(&dims), &some(&target)])?
                    .into_iter()
                    .collect::<Option<_>>()?;
                contents(spread(x.contents?, &dims, &out)?)
            }
            Rule::Slice { axes, steps } => {
                let x = inputs.first()?;
                let dims = x.shape?;
                let spec = slice_spec(inputs, *axes, *steps)?;
                let mut out = dims.to_vec();
                let mut seen = vec![false; dims.len()];
                for (start, end, along, step) in spec {
                    let index = axis(along, dims.len())?;
                    (!std::mem::replace(&mut seen[index], true)).then_some(())?;
                    out[index] = match dims[index] {
                        Some(size) => Some(bounds(size, start, end, step)?.1),
                        None => None,
                    };
                }
                shape(out)
            }
            Rule::SliceContents { axes, steps } => {
                let x = inputs.first()?;
                let ([_], Some(items)) = (x.shape?, x.contents) else {
                    return None;
                };
                let spec = slice_spec(inputs, *axes, *steps)?;
                match spec.as_slice() {
                    [] => contents(items.to_vec()),
                    [(start, end, along, step)] => {
                        axis(*along, 1)?;
                        let (first, length) = bounds(items.len() as i64, *start, *end, *step)?;
                        contents(
                            (0..length)
                                .map(|i| items[(first + i * step) as usize])
                                .collect(),
                        )
                    }
                    _ => None,
                }
            }
            Rule::Take { axis: along } => {
                let [data, indices] = inputs else { return None };
                let dims = data.shape?;
                let index = axis(*along, dims.len())?;
                shape([&dims[..index], indices.shape?, &dims[index + 1..]].concat())
            }
            Rule::TakeContents { axis: along } => {
                let [data, indices] = inputs else { return None };
                let ([_], Some(items)) = (data.shape?, data.contents) else {
                    return None;
                };
                axis(*along, 1)?;
                let count = items.len() as i64;
                let picked = ints(indices)?
                    .into_iter()
                    .map(|i| {
                        // Out of range is an error.
                        let i = if i < 0 { i + count } else { i };
                        (0..count).contains(&i).then(|| items[i as usize])
                    })
                    .collect::<Option<_>>()?;
                contents(picked)
            }
            Rule::RangeLength => {
                let (_, _, count) = range(inputs)?;
                shape(vec![Some(i64::try_from(count).ok()?)])
            }
            Rule::RangeContents => {
                let (start, delta, count) = range(inputs)?;
                (count <= TRACKED as u64).then_some(())?;
                contents(
                    (0..count as i64)
                        .map(|i| Some(Scalar::Int(start + i * delta)))
                        .collect(),
                )
            }
            Rule::Reduce {
                keepdims,
                noop,
                axes,
            } => {
                let dims = inputs.first()?.shape?;
                let list = match axes {
                    true => ints(inputs.get(1)?)?,
                    false => Vec::new(),
                };
                if list.is_empty() && *noop {
                    return shape(dims.to_vec());
                }
                let mut reduced = vec![list.is_empty(); dims.len()];
                for value in list {
                    reduced[axis(value, dims.len())?] = true;
                }
                shape(kept(dims, &reduced, *keepdims))
            }
            Rule::ArgReduce {
                axis: along,
                keepdims,
            } => {
                let dims = inputs.first()?.shape?;
                let mut reduced = vec![false; dims.len()];
                reduced[axis(*along, dims.len())?] = true;
                shape(kept(dims, &reduced, *keepdims))
            }
            Rule::Matmul => matmul(inputs).and_then(shape),
            Rule::MatmulNbits { n } => {
                let mut dims = inputs.first()?.shape?.to_vec();
                *dims.last_mut()? = Some(*n);
                shape(dims)
            }
            Rule::GatherBlockQuantized { bits } => {
                let [data, indices] = inputs else { return None };
                let per_byte = match bits {
                    2 | 4 | 8 => 8 / bits,
                    _ => return None,
                };
                let dims = data.shape?;
                (dims.len() >= 2).then_some(())?;
                let mut row = dims[1..].to_vec();
                if let Some(last) = row.last_mut() {
                    *last = last.map(|d| d * per_byte);
                }
                shape([indices.shape?, &row].concat())
            }
            Rule::Concat { axis: along } => concat(inputs, *along).and_then(shape),
            Rule::ConcatContents { axis: along } => {
                let mut items = Vec::new();
                for input in inputs {
                    let [_] = input.shape? else { return None };
                    items.extend_from_slice(input.contents?);
                }
                axis(*along, 1)?;
                (items.len() <= TRACKED).then_some(())?;
                contents(items)
            }
            Rule::FullShape => {
                let [target] = inputs else { return None };
                let dims = wanted(target)?;
                dims.iter()
                    .all(|d| d.is_none_or(|d| d >= 0))
                    .then_some(())?;
                shape(dims)
            }
            Rule::FullContents { value } => {
                let [target] = inputs else { return None };
                let count = count(&ints(target)?)?;
                (count <= TRACKED).then_some(())?;
                contents(vec![Some(*value); count])
            }
            Rule::Arith(op) => {
                let element = inputs.first()?.element?;
                elementwise(inputs, |items| match items {
                    [x, y] => arith(*op, element, *x, *y),
                    _ => None,
                })
                .and_then(contents)
            }
            Rule::Compare(op) => elementwise(inputs, |items| match items {
                [x, y] => compare(*op, *x, *y),
                _ => None,
            })
            .and_then(contents),
            Rule::Select => elementwise(inputs, |items| match items {
                [Scalar::Int(flag), yes, no] => Some(if *flag != 0 { *yes } else { *no }),
                _ => None,
            })
            .and_then(contents),
            Rule::Neg => {
                let element = inputs.first()?.element?;
                elementwise(inputs, |items| match items {
                    [Scalar::Int(value)] => wrap(-i128::from(*value), element).map(Scalar::Int),
                    [Scalar::Float(value)] => Some(Scalar::Float(-value)),
                    _ => None,
                })
                .and_then(contents)
            }
            Rule::Cast { to } => {
                let [x] = inputs else { return None };
                let items = x
                    .contents?
                    .iter()
                    .map(|item| match item {
                        Some(value) => cast(*value, to).map(Some),
                        None => Some(None),
                    })
                    .collect::<Option<_>>()?;
                contents(items)
            }
        }
    }
}

/// All the dimensions of a value, if they are all known.
fn known(view: &View) -> Option<Vec<i64>> {
    view.shape?.iter().copied().collect()
}

/// Known dimensions, as dimensions that may not be.
fn some(dims: &[i64]) -> Vec<Option<i64>> {
    dims.iter().map(|d| Some(*d)).collect()
}

/// The elements of a value, if they are all known integers.
fn ints(view: &View) -> Option<Vec<i64>> {
    view.contents?
        .iter()
        .map(|item| match item {
            Some(Scalar::Int(value)) => Some(*value),
            _ => None,
        })
        .collect()
}

/// The single integer of a value of one element.
fn int(view: &View) -> Option<i64> {
    match ints(view)?.as_slice() {
        [one] => Some(*one),
        _ => None,
    }
}

/// A shape held by a value, such as the operand of `reshape`: its elements as
/// far as they are known, or as many unknown dimensions as it has elements.
fn wanted(view: &View) -> Option<Vec<Option<i64>>> {
    match view.contents {
        Some(items) => Some(
            items
                .iter()
                .map(|item| match item {
                    Some(Scalar::Int(value)) => Some(*value),
                    _ => None,
                })
                .collect(),
        ),
        None => match view.shape? {
            [Some(length)] => Some(vec![None; usize::try_from(*length).ok()?]),
            _ => None,
        },
    }
}

/// How many elements a shape holds.
fn count(dims: &[i64]) -> Option<usize> {
    dims.iter()
        .try_fold(1usize, |n, d| n.checked_mul(usize::try_from(*d).ok()?))
}

/// `value` counted from the front, if it is an axis of something of `rank`.
fn axis(value: i64, rank: usize) -> Option<usize> {
    let rank = i64::try_from(rank).ok()?;
    let index = if value < 0 { value + rank } else { value };
    (0..rank).contains(&index).then_some(index as usize)
}

/// The dimensions `runtime.shape` gives, as for ONNX `Shape`.
fn shape_range(start: i64, end: i64, rank: usize) -> (usize, usize) {
    let rank = rank as i64;
    let clamp = |v: i64| if v < 0 { v.saturating_add(rank) } else { v }.clamp(0, rank) as usize;
    let (first, last) = (clamp(start), clamp(end));
    (first, last.max(first))
}

/// NumPy broadcasting, as far as the dimensions are known. A known dimension
/// other than one decides; shapes that cannot broadcast give nothing.
fn broadcast(shapes: &[&[Option<i64>]]) -> Option<Vec<Option<i64>>> {
    let rank = shapes.iter().map(|s| s.len()).max()?;
    (0..rank)
        .map(|i| {
            let mut decided = None;
            let mut unknown = false;
            for dims in shapes {
                // Missing leading dimensions count as one.
                match (i + dims.len())
                    .checked_sub(rank)
                    .map_or(Some(1), |j| dims[j])
                {
                    Some(1) => {}
                    Some(size) => match decided {
                        None => decided = Some(size),
                        Some(other) if other == size => {}
                        Some(_) => return Err(()),
                    },
                    None => unknown = true,
                }
            }
            Ok(match decided {
                Some(size) => Some(size),
                None if unknown => None,
                None => Some(1),
            })
        })
        .collect::<Result<_, ()>>()
        .ok()
}

/// `items`, of a tensor of shape `dims`, repeated to the shape `out` it
/// broadcasts to.
fn spread(items: &[Option<Scalar>], dims: &[i64], out: &[i64]) -> Option<Vec<Option<Scalar>>> {
    let total = count(out)?;
    (total <= TRACKED && items.len() == count(dims)?).then_some(())?;
    let offset = out.len().checked_sub(dims.len())?;
    let mut strides = vec![0; out.len()];
    let mut step = 1;
    for (i, size) in dims.iter().enumerate().rev() {
        (*size == 1 || *size == out[i + offset]).then_some(())?;
        if *size != 1 {
            strides[i + offset] = step;
        }
        step *= *size as usize;
    }
    let mut spread = Vec::with_capacity(total);
    for flat in 0..total {
        let (mut rest, mut at) = (flat, 0);
        for (size, stride) in out.iter().zip(&strides).rev() {
            let size = *size as usize;
            at += rest % size * stride;
            rest /= size;
        }
        spread.push(items[at]);
    }
    Some(spread)
}

/// Applies `op` to the elements of `inputs`, broadcast together. An element
/// not known gives one not known; `op` giving nothing means the operation
/// fails, so nothing is told.
fn elementwise(
    inputs: &[View],
    op: impl Fn(&[Scalar]) -> Option<Scalar>,
) -> Option<Vec<Option<Scalar>>> {
    let shapes: Vec<Vec<i64>> = inputs.iter().map(known).collect::<Option<_>>()?;
    let refs: Vec<Vec<Option<i64>>> = shapes.iter().map(|d| some(d)).collect();
    let refs: Vec<&[Option<i64>]> = refs.iter().map(Vec::as_slice).collect();
    let out: Vec<i64> = broadcast(&refs)?.into_iter().collect::<Option<_>>()?;
    let spread: Vec<Vec<Option<Scalar>>> = inputs
        .iter()
        .zip(&shapes)
        .map(|(view, dims)| spread(view.contents?, dims, &out))
        .collect::<Option<_>>()?;
    (0..count(&out)?)
        .map(|i| {
            let items: Option<Vec<Scalar>> = spread.iter().map(|items| items[i]).collect();
            match items {
                Some(items) => op(&items).map(Some),
                None => Some(None),
            }
        })
        .collect()
}

/// As the runtime does it: integers wrap, and dividing one by zero is an error.
fn arith(op: Arith, element: &str, x: Scalar, y: Scalar) -> Option<Scalar> {
    match (x, y) {
        (Scalar::Int(a), Scalar::Int(b)) => {
            let (a, b) = (i128::from(a), i128::from(b));
            let value = match op {
                Arith::Add => a + b,
                Arith::Sub => a - b,
                Arith::Mul => a * b,
                Arith::Div => a.checked_div(b)?,
            };
            wrap(value, element).map(Scalar::Int)
        }
        (Scalar::Float(a), Scalar::Float(b)) => Some(Scalar::Float(match element {
            "f32" => {
                let (a, b) = (a as f32, b as f32);
                f64::from(match op {
                    Arith::Add => a + b,
                    Arith::Sub => a - b,
                    Arith::Mul => a * b,
                    Arith::Div => a / b,
                })
            }
            "f64" => match op {
                Arith::Add => a + b,
                Arith::Sub => a - b,
                Arith::Mul => a * b,
                Arith::Div => a / b,
            },
            _ => return None,
        })),
        _ => None,
    }
}

fn compare(op: Compare, x: Scalar, y: Scalar) -> Option<Scalar> {
    let result = match (op, x, y) {
        (Compare::And, Scalar::Int(a), Scalar::Int(b)) => a != 0 && b != 0,
        (Compare::Equal, Scalar::Int(a), Scalar::Int(b)) => a == b,
        (Compare::Lower, Scalar::Int(a), Scalar::Int(b)) => a < b,
        (Compare::LowerEqual, Scalar::Int(a), Scalar::Int(b)) => a <= b,
        (Compare::Equal, Scalar::Float(a), Scalar::Float(b)) => a == b,
        (Compare::Lower, Scalar::Float(a), Scalar::Float(b)) => a < b,
        (Compare::LowerEqual, Scalar::Float(a), Scalar::Float(b)) => a <= b,
        _ => return None,
    };
    Some(Scalar::Int(i64::from(result)))
}

/// As the runtime's `cast`: between integers the high bits are dropped, floats
/// saturate into integers, and anything not zero is `true`.
fn cast(value: Scalar, to: &str) -> Option<Scalar> {
    let int = |value: i128| wrap(value, to).map(Scalar::Int);
    match (value, to) {
        (Scalar::Int(i), "i1") => Some(Scalar::Int(i64::from(i != 0))),
        (Scalar::Float(f), "i1") => Some(Scalar::Int(i64::from(f != 0.0))),
        (Scalar::Int(i), "f32") => Some(Scalar::Float(f64::from(i128::from(i) as f32))),
        (Scalar::Int(i), "f64") => Some(Scalar::Float(i128::from(i) as f64)),
        (Scalar::Float(f), "f32") => Some(Scalar::Float(f64::from(f as f32))),
        (Scalar::Float(f), "f64") => Some(Scalar::Float(f)),
        (Scalar::Int(i), _) => int(i128::from(i)),
        (Scalar::Float(f), "i8") => int(i128::from(f as i8)),
        (Scalar::Float(f), "i16") => int(i128::from(f as i16)),
        (Scalar::Float(f), "i32") => int(i128::from(f as i32)),
        (Scalar::Float(f), "i64") => int(i128::from(f as i64)),
        (Scalar::Float(f), "ui8") => int(i128::from(f as u8)),
        (Scalar::Float(f), "ui16") => int(i128::from(f as u16)),
        (Scalar::Float(f), "ui32") => int(i128::from(f as u32)),
        _ => None,
    }
}

/// `reshape`'s shape: a `0` keeps the input's dimension (unless `allowzero`),
/// and one `-1` is whatever makes the sizes agree.
fn reshape(inputs: &[View], allowzero: bool) -> Option<Vec<Option<i64>>> {
    let [x, target] = inputs else { return None };
    let target = wanted(target)?;
    let mut out = Vec::with_capacity(target.len());
    let mut inferred = None;
    for (i, wanted) in target.iter().enumerate() {
        out.push(match wanted {
            Some(-1) if inferred.is_none() => {
                inferred = Some(i);
                None
            }
            Some(0) if !allowzero => x.shape.and_then(|dims| dims.get(i).copied().flatten()),
            Some(size) if *size >= 0 => Some(*size),
            Some(_) => return None,
            None => None,
        });
    }
    if let Some(i) = inferred {
        let others: Option<Vec<i64>> = out
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, d)| *d)
            .collect();
        if let (Some(total), Some(others)) = (known(x).and_then(|d| count(&d)), others) {
            let others = count(&others)?;
            if others != 0 && total % others == 0 {
                out[i] = Some(i64::try_from(total / others).ok()?);
            }
        }
    }
    Some(out)
}

fn squeeze(inputs: &[View], given: bool) -> Option<Vec<Option<i64>>> {
    let dims = inputs.first()?.shape?;
    if !given {
        // Every dimension of size one, which needs them all known.
        let dims: Vec<i64> = dims.iter().copied().collect::<Option<_>>()?;
        return Some(dims.into_iter().filter(|d| *d != 1).map(Some).collect());
    }
    let mut removed = vec![false; dims.len()];
    for value in ints(inputs.get(1)?)? {
        let index = axis(value, dims.len())?;
        // Removing a dimension that is not one, or one twice, is an error.
        (dims[index].is_none_or(|d| d == 1) && !removed[index]).then_some(())?;
        removed[index] = true;
    }
    Some(
        dims.iter()
            .zip(removed)
            .filter_map(|(d, removed)| (!removed).then_some(*d))
            .collect(),
    )
}

/// The dimensions left after reducing those marked, kept as ones if `keepdims`.
fn kept(dims: &[Option<i64>], reduced: &[bool], keepdims: bool) -> Vec<Option<i64>> {
    dims.iter()
        .zip(reduced)
        .filter_map(|(d, reduced)| match (reduced, keepdims) {
            (false, _) => Some(*d),
            (true, true) => Some(Some(1)),
            (true, false) => None,
        })
        .collect()
}

/// `(start, end, axis, step)` of each sliced axis, from the operands.
fn slice_spec(inputs: &[View], axes: bool, steps: bool) -> Option<Vec<(i64, i64, i64, i64)>> {
    let starts = ints(inputs.get(1)?)?;
    let ends = ints(inputs.get(2)?)?;
    let mut next = 3;
    let along = match axes {
        true => {
            next += 1;
            ints(inputs.get(next - 1)?)?
        }
        false => (0..starts.len() as i64).collect(),
    };
    let steps = match steps {
        true => ints(inputs.get(next)?)?,
        false => vec![1; starts.len()],
    };
    let count = starts.len();
    ([ends.len(), along.len(), steps.len()] == [count; 3]).then_some(())?;
    Some(
        (0..count)
            .map(|i| (starts[i], ends[i], along[i], steps[i]))
            .collect(),
    )
}

/// The first index and the length of a slice of a dimension of `size`, as for
/// ONNX `Slice`. A zero step is an error.
fn bounds(size: i64, start: i64, end: i64, step: i64) -> Option<(i64, i64)> {
    if step == 0 {
        return None;
    }
    let from_back = |v: i64| if v < 0 { v.saturating_add(size) } else { v };
    // Walking backwards may stop one before the start.
    let (low, high) = if step > 0 {
        ((0, size), (0, size))
    } else {
        ((0, size - 1), (-1, size - 1))
    };
    let first = from_back(start).max(low.0).min(low.1);
    let last = from_back(end).max(high.0).min(high.1);
    let distance = if step > 0 { last - first } else { first - last };
    let length = match u64::try_from(distance) {
        Ok(distance) => distance.div_ceil(step.unsigned_abs()) as i64,
        Err(_) => 0,
    };
    Some((first, length))
}

/// `(start, delta, count)` of `runtime.range` over integers, as the runtime
/// counts them.
fn range(inputs: &[View]) -> Option<(i64, i64, u64)> {
    let [start, limit, delta] = inputs else {
        return None;
    };
    let (start, limit, delta) = (int(start)?, int(limit)?, int(delta)?);
    if delta == 0 {
        return None;
    }
    let distance = i128::from(limit) - i128::from(start);
    let step = i128::from(delta);
    let count =
        (distance / step + i128::from(distance % step != 0 && (distance < 0) == (step < 0))).max(0);
    Some((start, delta, u64::try_from(count).ok()?))
}

/// NumPy's `matmul`: the last two dimensions are matrices and the ones before
/// broadcast; a vector on the left is a row, on the right a column, and that
/// added dimension is left out.
fn matmul(inputs: &[View]) -> Option<Vec<Option<i64>>> {
    let [a, b] = inputs else { return None };
    let (a, b) = (a.shape?, b.shape?);
    let (a_batch, rows, a_inner) = match a {
        [] => return None,
        [inner] => (&[][..], None, *inner),
        [batch @ .., rows, inner] => (batch, Some(*rows), *inner),
    };
    let (b_batch, b_inner, columns) = match b {
        [] => return None,
        [inner] => (&[][..], *inner, None),
        [batch @ .., inner, columns] => (batch, *inner, Some(*columns)),
    };
    if let (Some(x), Some(y)) = (a_inner, b_inner) {
        (x == y).then_some(())?;
    }
    let mut out = broadcast(&[a_batch, b_batch])?;
    out.extend(rows);
    out.extend(columns);
    Some(out)
}

fn concat(inputs: &[View], along: i64) -> Option<Vec<Option<i64>>> {
    let shapes: Vec<&[Option<i64>]> = inputs.iter().map(|v| v.shape).collect::<Option<_>>()?;
    let rank = shapes.first()?.len();
    shapes.iter().all(|s| s.len() == rank).then_some(())?;
    let index = axis(along, rank)?;
    Some(
        (0..rank)
            .map(|d| {
                let sizes = shapes.iter().map(|s| s[d]);
                if d == index {
                    sizes.sum()
                } else {
                    sizes.flatten().next()
                }
            })
            .collect(),
    )
}

impl fmt::Display for Arith {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Arith::Add => "add",
            Arith::Sub => "sub",
            Arith::Mul => "mul",
            Arith::Div => "div",
        })
    }
}

impl fmt::Display for Compare {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Compare::Equal => "equal",
            Compare::Lower => "lower",
            Compare::LowerEqual => "lower_equal",
            Compare::And => "and",
        })
    }
}

/// The rule's name and settings, as the constraint graph shows them.
impl fmt::Display for Rule {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Rule::Broadcast => f.write_str("broadcast"),
            Rule::ShapeLength { start, end } => write!(f, "shape_length[{start}..{end}]"),
            Rule::ShapeOf { start, end } => write!(f, "shape_of[{start}..{end}]"),
            Rule::Reshape { allowzero } => write!(f, "reshape[allowzero={}]", u8::from(*allowzero)),
            Rule::Permute { perm } => write!(f, "permute{perm:?}"),
            Rule::Squeeze { .. } => f.write_str("squeeze"),
            Rule::Unsqueeze => f.write_str("unsqueeze"),
            Rule::Expand => f.write_str("expand"),
            Rule::ExpandContents => f.write_str("expand_contents"),
            Rule::Slice { .. } => f.write_str("slice"),
            Rule::SliceContents { .. } => f.write_str("slice_contents"),
            Rule::Take { axis } => write!(f, "take[axis={axis}]"),
            Rule::TakeContents { axis } => write!(f, "take_contents[axis={axis}]"),
            Rule::RangeLength => f.write_str("range_length"),
            Rule::RangeContents => f.write_str("range_contents"),
            Rule::Reduce { keepdims, .. } => {
                write!(f, "reduce[keepdims={}]", u8::from(*keepdims))
            }
            Rule::ArgReduce { axis, keepdims } => {
                write!(
                    f,
                    "arg_reduce[axis={axis}, keepdims={}]",
                    u8::from(*keepdims)
                )
            }
            Rule::Matmul => f.write_str("matmul"),
            Rule::MatmulNbits { n } => write!(f, "matmul_nbits[N={n}]"),
            Rule::GatherBlockQuantized { bits } => write!(f, "gather_block_quantized[bits={bits}]"),
            Rule::Concat { axis } => write!(f, "concat[axis={axis}]"),
            Rule::ConcatContents { axis } => write!(f, "concat_contents[axis={axis}]"),
            Rule::FullShape => f.write_str("full_shape"),
            Rule::FullContents { value } => write!(f, "full_contents[{value}]"),
            Rule::Arith(op) => write!(f, "{op}"),
            Rule::Compare(op) => write!(f, "{op}"),
            Rule::Select => f.write_str("select"),
            Rule::Neg => f.write_str("neg"),
            Rule::Cast { to } => write!(f, "cast[{to}]"),
        }
    }
}
