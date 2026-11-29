//! What follows from what: the computations behind `rule` constraints.
//!
//! A rule reads the values it depends on, as far as they are known, and tells
//! what it can of one variable of another value, or nothing yet. It never
//! guesses: what it tells holds whenever the operation runs without an error,
//! and it follows the runtime's arithmetic exactly, since folded constants
//! replace what the runtime would have computed.

use std::fmt;

use super::dim::Dim;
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
    /// The contents of `runtime.shape`: the dimensions themselves — a known
    /// number as `Int`, a symbolic one as `Symbolic`, so that `shape(x)[0]`
    /// is the symbol `batch` rather than unknown.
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
        let shape = |dims: Vec<Option<Dim>>| Some(Fact::Shape(dims));
        let contents = |items: Vec<Option<Scalar>>| Some(Fact::Contents(items));
        match self {
            Rule::Broadcast => {
                let shapes: Vec<&[Option<Dim>]> =
                    inputs.iter().map(|v| v.shape).collect::<Option<_>>()?;
                shape(broadcast(&shapes)?)
            }
            Rule::ShapeLength { start, end } => {
                let [x] = inputs else { return None };
                let (first, last) = shape_range(*start, *end, x.shape?.len());
                shape(vec![Some(Dim::from((last - first) as i64))])
            }
            Rule::ShapeOf { start, end } => {
                let [x] = inputs else { return None };
                let dims = x.shape?;
                let (first, last) = shape_range(*start, *end, dims.len());
                contents(
                    dims[first..last]
                        .iter()
                        .map(|d| match d {
                            Some(Dim::Const(size)) => Some(Scalar::Int(*size)),
                            // A named symbol survives as itself: what it is
                            // stays unknown, but *which* dimension it is is
                            // now known.
                            Some(dim) => Some(Scalar::Symbolic(dim.clone())),
                            None => None,
                        })
                        .collect(),
                )
            }
            Rule::Reshape { allowzero } => reshape(inputs, *allowzero).and_then(shape),
            Rule::Permute { perm } => {
                let [x] = inputs else { return None };
                let dims = x.shape?;
                if perm.is_empty() {
                    return shape(dims.iter().rev().cloned().collect());
                }
                (perm.len() == dims.len()).then_some(())?;
                let order: Vec<usize> = perm
                    .iter()
                    .map(|p| axis(*p, dims.len()))
                    .collect::<Option<_>>()?;
                shape(order.iter().map(|p| dims[*p].clone()).collect())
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
                            Some(Some(Dim::from(1)))
                        } else {
                            old.next().cloned()
                        }
                    })
                    .collect::<Option<_>>()?;
                shape(out)
            }
            Rule::Expand => {
                let [x, target] = inputs else { return None };
                let target = wanted(target)?;
                // A negative size is an error; a symbolic one is a size only
                // as a bare named name — a computed expression could evaluate
                // to `0` or `-1` and claims no dimension, leaving that one
                // unknown instead (`names_a_size`).
                target
                    .iter()
                    .all(|d| d.as_ref().and_then(Dim::as_const).is_none_or(|d| d >= 0))
                    .then_some(())?;
                let target: Vec<Option<Dim>> = target
                    .iter()
                    .map(|d| d.clone().filter(names_a_size))
                    .collect();
                shape(broadcast(&[x.shape?, &target])?)
            }
            Rule::ExpandContents => {
                let [x, target] = inputs else { return None };
                let dims = known(x)?;
                let target = ints(target)?;
                let out: Vec<i64> = broadcast(&[&some(&dims), &some(&target)])?
                    .into_iter()
                    .map(|d| d.and_then(|d| d.as_const()))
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
                    let dim = dims[index].as_ref();
                    out[index] = match dim.and_then(Dim::as_const) {
                        Some(size) => Some(Dim::from(bounds(size, start, end, step)?.1)),
                        // A slice that covers a whole dimension whatever it
                        // is — from `0`, past the largest value a dimension
                        // can hold, one step at a time: `Slice` clamps the
                        // bounds to the dimension's length — keeps the
                        // dimension as it is, symbol included. Dropping the
                        // symbol here would lose it exactly where it was
                        // earned.
                        None => dim
                            .filter(|_| start == 0 && end == i64::MAX && step == 1)
                            .cloned(),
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
                                .map(|i| items[(first + i * step) as usize].clone())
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
                        (0..count).contains(&i).then(|| items[i as usize].clone())
                    })
                    .collect::<Option<_>>()?;
                contents(picked)
            }
            Rule::RangeLength => {
                let (_, _, count) = range(inputs)?;
                shape(vec![Some(Dim::from(i64::try_from(count).ok()?))])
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
                *dims.last_mut()? = Some(Dim::from(*n));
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
                    *last = last
                        .as_ref()
                        .and_then(Dim::as_const)
                        .map(|d| Dim::from(d * per_byte));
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
                // As in `Expand`: a negative size is an error, and a
                // computed symbolic expression claims no dimension, leaving
                // that one unknown instead (`names_a_size`).
                dims.iter()
                    .all(|d| d.as_ref().and_then(Dim::as_const).is_none_or(|d| d >= 0))
                    .then_some(())?;
                let dims: Vec<Option<Dim>> = dims
                    .iter()
                    .map(|d| d.clone().filter(names_a_size))
                    .collect();
                shape(dims)
            }
            Rule::FullContents { value } => {
                let [target] = inputs else { return None };
                let count = count(&ints(target)?)?;
                (count <= TRACKED).then_some(())?;
                contents(vec![Some(value.clone()); count])
            }
            Rule::Arith(op) => {
                let element = inputs.first()?.element?;
                elementwise(inputs, |items| match items {
                    [x, y] => arith(*op, element, x, y),
                    _ => None,
                })
                .and_then(contents)
            }
            Rule::Compare(op) => elementwise(inputs, |items| match items {
                [x, y] => compare(*op, x, y),
                _ => None,
            })
            .and_then(contents),
            Rule::Select => elementwise(inputs, |items| match items {
                [Scalar::Int(flag), yes, no] => {
                    Some(if *flag != 0 { yes.clone() } else { no.clone() })
                }
                _ => None,
            })
            .and_then(contents),
            Rule::Neg => {
                let element = inputs.first()?.element?;
                elementwise(inputs, |items| match items {
                    [Scalar::Int(value)] => wrap(-i128::from(*value), element).map(Scalar::Int),
                    [Scalar::Float(value)] => Some(Scalar::Float(-*value)),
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
                        Some(value) => cast(value, to).map(Some),
                        None => Some(None),
                    })
                    .collect::<Option<_>>()?;
                contents(items)
            }
        }
    }
}

/// All the dimensions of a value, as numbers, if they are all known ones; a
/// symbolic dimension counts as not known yet.
fn known(view: &View) -> Option<Vec<i64>> {
    view.shape?
        .iter()
        .map(|d| d.as_ref().and_then(Dim::as_const))
        .collect()
}

/// Known dimensions, as dimensions that may not be.
fn some(dims: &[i64]) -> Vec<Option<Dim>> {
    dims.iter().map(|d| Some(Dim::from(*d))).collect()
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
/// far as they are known — an `Int` becomes its number, a `Symbolic` carries
/// its expression (a rules consumer that cannot act on an expression treats
/// it as not known yet) — or as many unknown dimensions as it has elements.
fn wanted(view: &View) -> Option<Vec<Option<Dim>>> {
    match view.contents {
        Some(items) => Some(
            items
                .iter()
                .map(|item| match item {
                    Some(Scalar::Int(value)) => Some(Dim::from(*value)),
                    Some(Scalar::Symbolic(dim)) => Some(dim.clone()),
                    _ => None,
                })
                .collect(),
        ),
        None => match view.shape? {
            // Rank is never symbolic.
            [Some(length)] => {
                let length = length.as_const()?;
                Some(vec![None; usize::try_from(length).ok()?])
            }
            _ => None,
        },
    }
}

/// How many elements a shape holds.
fn count(dims: &[i64]) -> Option<usize> {
    dims.iter()
        .try_fold(1usize, |n, d| n.checked_mul(usize::try_from(*d).ok()?))
}

/// How many elements a tensor of `dims` has, as a dimension: the product of
/// the known ones, numbers or expressions alike. `None` if any dimension is
/// unknown, or if the product gives up.
fn count_dims(dims: &[Option<Dim>]) -> Option<Dim> {
    dims.iter()
        .try_fold(Dim::from(1), |total, dim| total.mul(dim.as_ref()?))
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

/// NumPy broadcasting, as far as the dimensions are known. A dimension known
/// to be one is neutral; the first other known dimension decides, whatever it
/// is, and dimensions equal to it agree — two equal symbolic dimensions agree
/// as that symbol. A dimension not known at all leaves that one not known. A
/// disagreement between two known *numbers* is broadcasting failing: nothing
/// is told about the shape, as before. A disagreement involving a symbolic
/// dimension tells nothing about that one dimension only, the others still
/// computing: the broadcast could well hold (a symbolic dimension may turn out
/// to be one, or to be the other), so deciding either side could state a
/// wrong dimension, and inventing a symbol to cover the disagreement is not
/// what this rule may do.
fn broadcast(shapes: &[&[Option<Dim>]]) -> Option<Vec<Option<Dim>>> {
    let rank = shapes.iter().map(|s| s.len()).max()?;
    (0..rank)
        .map(|i| {
            let mut decided: Option<Dim> = None;
            let mut unknown = false;
            let mut disagrees = false;
            for dims in shapes {
                // Missing leading dimensions count as one.
                let dim = (i + dims.len())
                    .checked_sub(rank)
                    .map_or(Some(Dim::from(1)), |j| dims[j].clone());
                match dim {
                    Some(Dim::Const(1)) => {}
                    Some(dim) => match &decided {
                        None => decided = Some(dim),
                        Some(other) => {
                            if other == &dim {
                            } else if other.as_const().is_some() && dim.as_const().is_some() {
                                // Two different numbers: broadcasting cannot do it.
                                return Err(());
                            } else {
                                disagrees = true;
                            }
                        }
                    },
                    None => unknown = true,
                }
            }
            Ok(match decided {
                Some(_) if disagrees => None,
                Some(dim) => Some(dim),
                None if unknown => None,
                None => Some(Dim::from(1)),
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
        spread.push(items[at].clone());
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
    let refs: Vec<Vec<Option<Dim>>> = shapes.iter().map(|d| some(d)).collect();
    let refs: Vec<&[Option<Dim>]> = refs.iter().map(Vec::as_slice).collect();
    let out: Vec<i64> = broadcast(&refs)?
        .into_iter()
        .map(|d| d.and_then(|d| d.as_const()))
        .collect::<Option<_>>()?;
    let spread: Vec<Vec<Option<Scalar>>> = inputs
        .iter()
        .zip(&shapes)
        .map(|(view, dims)| spread(view.contents?, dims, &out))
        .collect::<Option<_>>()?;
    (0..count(&out)?)
        .map(|i| {
            let items: Option<Vec<Scalar>> = spread.iter().map(|items| items[i].clone()).collect();
            match items {
                Some(items) => op(&items).map(Some),
                None => Some(None),
            }
        })
        .collect()
}

/// As the runtime does it: integers wrap, and dividing one by zero is an error.
///
/// A side that is a dimension expression is computed as a `Dim` instead, and
/// is never wrapped: `Add`, `Sub` and `Mul` build the new expression through
/// `Dim`'s checked arithmetic — which gives up on overflow, and on a sum or
/// product past its term cap, the way an unknown dimension does, rather than
/// guessing — and `Div` answers only when [`Dim::div_exact`] can prove the
/// quotient exact. What collapses to a number is an `Int`; a mix of floats and
/// expressions tells nothing.
fn arith(op: Arith, element: &str, x: &Scalar, y: &Scalar) -> Option<Scalar> {
    match (x, y) {
        (Scalar::Int(a), Scalar::Int(b)) => {
            let (a, b) = (i128::from(*a), i128::from(*b));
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
                let (a, b) = (*a as f32, *b as f32);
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
        // Neither side is a float and at least one is an expression: the
        // arithmetic of dimensions, which never wraps.
        _ => {
            let dimension = |value: &Scalar| match value {
                Scalar::Int(number) => Some(Dim::from(*number)),
                Scalar::Symbolic(expression) => Some(expression.clone()),
                Scalar::Float(_) => None,
            };
            let (a, b) = (dimension(x)?, dimension(y)?);
            let expression = match op {
                Arith::Add => a.add(&b),
                Arith::Sub => a.add(&b.neg()?),
                Arith::Mul => a.mul(&b),
                Arith::Div => Dim::div_exact(&a, &b),
            };
            Some(match expression? {
                // A sum or quotient that collapses to a number is one, as
                // much as any other known dimension.
                Dim::Const(number) => Scalar::Int(number),
                expression => Scalar::Symbolic(expression),
            })
        }
    }
}

fn compare(op: Compare, x: &Scalar, y: &Scalar) -> Option<Scalar> {
    let result = match (op, x, y) {
        (Compare::And, Scalar::Int(a), Scalar::Int(b)) => *a != 0 && *b != 0,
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
fn cast(value: &Scalar, to: &str) -> Option<Scalar> {
    let int = |value: i128| wrap(value, to).map(Scalar::Int);
    match (value, to) {
        (Scalar::Int(i), "i1") => Some(Scalar::Int(i64::from(*i != 0))),
        (Scalar::Float(f), "i1") => Some(Scalar::Int(i64::from(*f != 0.0))),
        (Scalar::Int(i), "f32") => Some(Scalar::Float(f64::from(i128::from(*i) as f32))),
        (Scalar::Int(i), "f64") => Some(Scalar::Float(i128::from(*i) as f64)),
        (Scalar::Float(f), "f32") => Some(Scalar::Float(f64::from(*f as f32))),
        (Scalar::Float(f), "f64") => Some(Scalar::Float(*f)),
        (Scalar::Int(i), _) => int(i128::from(*i)),
        (Scalar::Float(f), "i8") => int(i128::from(*f as i8)),
        (Scalar::Float(f), "i16") => int(i128::from(*f as i16)),
        (Scalar::Float(f), "i32") => int(i128::from(*f as i32)),
        (Scalar::Float(f), "i64") => int(i128::from(*f as i64)),
        (Scalar::Float(f), "ui8") => int(i128::from(*f as u8)),
        (Scalar::Float(f), "ui16") => int(i128::from(*f as u16)),
        (Scalar::Float(f), "ui32") => int(i128::from(*f as u32)),
        _ => None,
    }
}

/// Whether a symbolic `Dim` may stand for a claimed output size.
///
/// The boundary is a bare named symbol against a computed expression. A
/// name (`batch`) is a declared dimension — `dim_params` names a dimension
/// a tensor actually holds — and the pass's standing assumption (`dim.rs`)
/// is that these are real, non-negative dimensions, so a bare name states
/// its own value wherever it is claimed; nothing computes it from other
/// values at run time. A sum, difference or product (`batch - 1`,
/// `2 * batch`) is computed at run time and can evaluate to `0` or even
/// `-1`, and the `reshape` runtime keys both of its markers on the *value*
/// a target element holds, not on whether a compiler proved it constant
/// (`runtime/src/ops/reshape.rs:20-27`): a `0` makes that position *keep*
/// the input's dimension, a `-1` makes the runtime *infer* it — neither is
/// the expression the rules would have claimed. Since the rules read the
/// value at compile time and cannot tell which of the three a run does, a
/// compound entry stands for no size and its output position stays
/// unknown. The remaining corner — a *name* that evaluates to `0`, where
/// `reshape` keeps the input's dimension there — is left to the same
/// real-dimension assumption `Dim::div_exact` already leans on (`dim.rs`).
fn names_a_size(dim: &Dim) -> bool {
    match dim {
        Dim::Const(_) => true,
        Dim::Poly { constant, terms } => {
            *constant == 0
                && terms.len() == 1
                && terms.iter().next().is_some_and(|(monomial, coefficient)| {
                    *coefficient == 1
                        && monomial.len() == 1
                        && monomial.values().next().is_some_and(|power| *power == 1)
                })
        }
    }
}

/// `reshape`'s shape: a `0` keeps the input's dimension (unless `allowzero`),
/// a bare named symbol of the target is kept as the dimension it names
/// ([`names_a_size`]), a computed symbolic expression claims no dimension,
/// and one `-1` is whatever makes the sizes agree — the input's element count
/// divided by the product of the other output dimensions, and only when
/// [`Dim::div_exact`] can prove the quotient exact: an inexact or symbolic
/// division leaves that dimension unknown, never a guessed one.
fn reshape(inputs: &[View], allowzero: bool) -> Option<Vec<Option<Dim>>> {
    let [x, target] = inputs else { return None };
    let target = wanted(target)?;
    let mut out = Vec::with_capacity(target.len());
    let mut inferred = None;
    for (i, wanted) in target.iter().enumerate() {
        out.push(match wanted.as_ref() {
            // A `-1` is only ever a known `-1`.
            Some(Dim::Const(-1)) if inferred.is_none() => {
                inferred = Some(i);
                None
            }
            // The input's dimension, number or expression alike.
            Some(Dim::Const(0)) if !allowzero => {
                x.shape.and_then(|dims| dims.get(i)).cloned().flatten()
            }
            Some(Dim::Const(size)) if *size >= 0 => Some(Dim::from(*size)),
            Some(Dim::Const(_)) => return None,
            // A symbolic target element stands for a size only as a bare
            // named name; a computed expression could evaluate to `0` or
            // `-1`, which `reshape` reads as its keep/infer markers, so
            // that position is left unknown rather than claimed as the
            // expression (`names_a_size`).
            Some(dim) if names_a_size(dim) => Some(dim.clone()),
            Some(_) => None,
            None => None,
        });
    }
    if let Some(i) = inferred {
        let others: Vec<Option<Dim>> = out
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, d)| d.clone())
            .collect();
        if let (Some(total), Some(others)) = (count_dims(x.shape?), count_dims(&others)) {
            // As the runtime's `reshape` (`runtime/src/ops/reshape.rs`): a
            // known zero among the others fits any size, and the runtime
            // errors rather than pick one, so nothing is told; a known
            // negative dimension is not a length at all. Symbolic ones are
            // assumed non-negative, as everywhere (`dim.rs`).
            let length = |d: &Dim, least: i64| d.as_const().is_none_or(|c| c >= least);
            if length(&total, 0) && length(&others, 1) {
                out[i] = Dim::div_exact(&total, &others);
            }
        }
    }
    Some(out)
}

fn squeeze(inputs: &[View], given: bool) -> Option<Vec<Option<Dim>>> {
    let dims = inputs.first()?.shape?;
    if !given {
        // Only a dimension known to be the number one can be dropped; a
        // symbolic or unknown one is kept, since nothing proves it is not
        // one. Declared types are trusted, and an exporter that squeezed a
        // traced dimension of size one wrote a `1` there, not a `?` — every
        // existing test of this path keeps its snapshot, so keeping the
        // unknown ones (rather than giving up the whole shape) stands.
        return Some(
            dims.iter()
                .filter(|d| !matches!(d.as_ref(), Some(Dim::Const(1))))
                .cloned()
                .collect(),
        );
    }
    let mut removed = vec![false; dims.len()];
    for value in ints(inputs.get(1)?)? {
        let index = axis(value, dims.len())?;
        // Removing a dimension that is not one, or one twice, is an error.
        let is_one = dims[index]
            .as_ref()
            .is_none_or(|d| d.as_const().is_none_or(|d| d == 1));
        (is_one && !removed[index]).then_some(())?;
        removed[index] = true;
    }
    Some(
        dims.iter()
            .zip(removed)
            .filter(|(_, removed)| !*removed)
            .map(|(d, _)| d.clone())
            .collect(),
    )
}

/// The dimensions left after reducing those marked, kept as ones if `keepdims`.
fn kept(dims: &[Option<Dim>], reduced: &[bool], keepdims: bool) -> Vec<Option<Dim>> {
    dims.iter()
        .zip(reduced)
        .filter_map(|(d, reduced)| match (reduced, keepdims) {
            (false, _) => Some(d.clone()),
            (true, true) => Some(Some(Dim::from(1))),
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
///
/// The inner dimensions, where both are known, have to agree — equal numbers
/// as ever, and equal expressions are equal as values, so two `batch`s agree
/// and their symbol passes into the result. An agreement that a symbolic
/// dimension cannot give — a number against an expression, or two different
/// expressions — gives up the whole shape rather than erroring: the runtime
/// would take whichever the operands actually hold, and guessing it here
/// could state a wrong dimension.
fn matmul(inputs: &[View]) -> Option<Vec<Option<Dim>>> {
    let [a, b] = inputs else { return None };
    let (a, b) = (a.shape?, b.shape?);
    let (a_batch, rows, a_inner) = match a {
        [] => return None,
        [inner] => (&[][..], None, inner.clone()),
        [batch @ .., rows, inner] => (batch, Some(rows.clone()), inner.clone()),
    };
    let (b_batch, b_inner, columns) = match b {
        [] => return None,
        [inner] => (&[][..], inner.clone(), None),
        [batch @ .., inner, columns] => (batch, inner.clone(), Some(columns.clone())),
    };
    if let (Some(x), Some(y)) = (&a_inner, &b_inner) {
        (x == y).then_some(())?;
    }
    let mut out = broadcast(&[a_batch, b_batch])?;
    out.extend(rows);
    out.extend(columns);
    Some(out)
}

fn concat(inputs: &[View], along: i64) -> Option<Vec<Option<Dim>>> {
    let shapes: Vec<&[Option<Dim>]> = inputs.iter().map(|v| v.shape).collect::<Option<_>>()?;
    let rank = shapes.first()?.len();
    shapes.iter().all(|s| s.len() == rank).then_some(())?;
    let index = axis(along, rank)?;
    Some(
        (0..rank)
            .map(|d| -> Option<Dim> {
                let sizes: Vec<&Option<Dim>> = shapes.iter().map(|s| &s[d]).collect();
                if d == index {
                    // The sum of the sizes along the axis, when every one of
                    // them is known at all — numbers and expressions add, so
                    // two `batch` dimensions make `2 * batch` — and, as the
                    // plain sum was before, one not known makes the whole sum
                    // not known.
                    sizes
                        .into_iter()
                        .try_fold(Dim::from(0), |total, size| total.add(size.as_ref()?))
                } else {
                    sizes.into_iter().flatten().next().cloned()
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
