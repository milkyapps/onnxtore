//! Facts about the elements of values, going from a function's constants on
//! through its operations: which are exactly zero, which are the lowest, as an
//! attention mask holds where it hides, and which are neither.
//!
//! They hold of a function that declares its values finite
//! ([`ASSUME_FINITE`](crate::mlir::dialects::runtime::ASSUME_FINITE)), and take
//! of it what the declaration says. Nothing is claimed of the others.
//!
//! The facts of a tensor are alike along every dimension but a few, so that
//! those of a mask of 16 by 16 positions are 256, whatever the tensor it is
//! added to. They come from the constants, follow the elements through the
//! operations that move them, and are computed by `add`, `sub`, `mul`, `neg`,
//! `cast`, the matrix products and `softmax`, which gives zero where it is
//! given the lowest beside something that is not. Of any other operation, a
//! call or a loop, nothing is known.

use std::collections::{BTreeSet, HashMap};

use super::demand::analysis::constants;
use super::demand::{Along, wrap};
use super::infer::{Literal, Scalar, read_type};
use super::narrow::counterpart;
use crate::mlir::ast::{Function, Operation};
use crate::mlir::dialects::runtime;

/// The most facts kept of a tensor.
const LIMIT: usize = 1 << 16;

/// What the magnitudes of ordinary values stay under.
pub const ORDINARY: f64 = 1e30;

/// What is known of an element.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fact {
    /// It is 0 or -0.
    Zero,
    /// It is the lowest `f32` or about, or negative infinity.
    Low,
    /// It is finite and of a magnitude under [`ORDINARY`].
    Ordinary,
    Unknown,
}

impl Fact {
    /// What holds of an element that is one or the other.
    fn either(self, other: Self) -> Self {
        match (self, other) {
            (a, b) if a == b => a,
            (Self::Zero, Self::Ordinary) | (Self::Ordinary, Self::Zero) => Self::Ordinary,
            _ => Self::Unknown,
        }
    }

    fn add(self, other: Self) -> Self {
        use Fact::{Low, Ordinary, Unknown, Zero};
        match (self, other) {
            (Zero, x) | (x, Zero) => x,
            (Ordinary, Ordinary) => Ordinary,
            (Low, Low | Ordinary) | (Ordinary, Low) => Low,
            _ => Unknown,
        }
    }

    fn sub(self, other: Self) -> Self {
        use Fact::{Ordinary, Unknown, Zero};
        match (self, other) {
            (x, Zero) => x,
            (Zero | Ordinary, Ordinary) => Ordinary,
            _ => Unknown,
        }
    }

    fn mul(self, other: Self) -> Self {
        use Fact::{Low, Ordinary, Unknown, Zero};
        match (self, other) {
            // The lowest may be infinite, and zero times it is no number.
            (Zero, Low) | (Low, Zero) => Unknown,
            // Any other value is finite.
            (Zero, _) | (_, Zero) => Zero,
            (Ordinary, Ordinary) => Ordinary,
            _ => Unknown,
        }
    }
}

/// The facts of the elements of a tensor.
#[derive(Clone, Debug, PartialEq)]
pub struct Facts {
    /// Matched with those of the tensor from the last: along each dimension its
    /// size, if the facts differ along it, and else 1, as along any before
    /// these.
    dims: Vec<usize>,
    /// In the order of `dims`.
    elements: Vec<Fact>,
}

impl Facts {
    /// `fact` of every element.
    fn all(fact: Fact) -> Self {
        Self {
            dims: Vec::new(),
            elements: vec![fact],
        }
    }

    /// Those given by `at` for each place within `dims`, kept along the
    /// dimensions they differ in only.
    fn of(dims: Vec<usize>, mut at: impl FnMut(&[usize]) -> Fact) -> Self {
        let count = dims
            .iter()
            .try_fold(1_usize, |n, &d| n.checked_mul(d))
            .filter(|&n| n <= LIMIT);
        let Some(count) = count else {
            return Self::all(Fact::Unknown);
        };
        let elements = places(&dims, count).map(|place| at(&place)).collect();
        let mut found = Self { dims, elements };
        for d in 0..found.dims.len() {
            found.flatten(d);
        }
        found
    }

    /// Keeps one of dimension `d` if the facts are alike all along it.
    fn flatten(&mut self, d: usize) {
        let size = self.dims[d];
        if size < 2 {
            return;
        }
        let after: usize = self.dims[d + 1..].iter().product();
        let alike = self
            .elements
            .chunks(size * after)
            .all(|chunk| chunk.chunks(after).all(|part| *part == chunk[..after]));
        if alike {
            self.elements = self
                .elements
                .chunks(size * after)
                .flat_map(|chunk| chunk[..after].to_vec())
                .collect();
            self.dims[d] = 1;
        }
    }

    /// The fact of the element at `place` of the tensor.
    pub fn get(&self, place: &[usize]) -> Fact {
        let mut index = 0;
        let own = self.dims.len();
        for (d, &size) in self.dims.iter().enumerate() {
            let along = match size {
                1 => 0,
                _ => (place.len() + d)
                    .checked_sub(own)
                    .and_then(|d| place.get(d))
                    .copied()
                    .unwrap_or(0),
            };
            index = index * size + along;
        }
        self.elements.get(index).copied().unwrap_or(Fact::Unknown)
    }

    /// The indices along dimension `along`, of a tensor of `rank` dimensions,
    /// of the elements within `sets` of the others that are not known to be
    /// `fact`; `None` if the facts are alike along it.
    pub fn indices_without(
        &self,
        rank: usize,
        along: usize,
        sets: &[Along],
        fact: Fact,
    ) -> Option<BTreeSet<i64>> {
        let dims = self.padded(rank)?;
        if dims.get(along).is_none_or(|&size| size == 1) {
            return None;
        }
        let named = |place: &[usize]| {
            sets.iter().enumerate().all(|(d, set)| match set {
                // Where the facts are alike, any index stands for all.
                Along::These(these) if d != along && dims[d] > 1 => {
                    i64::try_from(place[d]).is_ok_and(|i| these.contains(&i))
                }
                _ => true,
            })
        };
        places(&dims, dims.iter().product())
            .filter(|place| named(place) && self.get(place) != fact)
            .map(|place| i64::try_from(place[along]).ok())
            .collect()
    }

    /// Whether the facts differ along dimension `d` of a tensor of `rank`
    /// dimensions.
    pub fn differs(&self, rank: usize, d: usize) -> bool {
        let lead = rank.checked_sub(self.dims.len());
        let own = lead.and_then(|lead| d.checked_sub(lead));
        own.is_some_and(|d| self.dims.get(d).is_some_and(|&size| size > 1))
    }

    /// How many of the facts kept are `fact`, and how many are kept.
    pub fn count(&self, fact: Fact) -> (usize, usize) {
        let found = self.elements.iter().filter(|&&f| f == fact).count();
        (found, self.elements.len())
    }

    /// What holds of any element.
    fn any(&self) -> Fact {
        let mut elements = self.elements.iter().copied();
        let first = elements.next().unwrap_or(Fact::Unknown);
        elements.fold(first, Fact::either)
    }

    /// Whether any element may be the lowest.
    fn has_low(&self) -> bool {
        self.elements.contains(&Fact::Low)
    }

    /// The dimensions as those of a tensor of `rank`.
    fn padded(&self, rank: usize) -> Option<Vec<usize>> {
        let lead = rank.checked_sub(self.dims.len())?;
        Some([vec![1; lead], self.dims.clone()].concat())
    }

    fn map(&self, change: impl Fn(Fact) -> Fact) -> Self {
        Self::of(self.dims.clone(), |place| change(self.get(place)))
    }

    /// `combine` of the elements of the two, broadcast together.
    fn broadcast(&self, other: &Self, combine: impl Fn(Fact, Fact) -> Fact) -> Self {
        let rank = self.dims.len().max(other.dims.len());
        let (Some(a), Some(b)) = (self.padded(rank), other.padded(rank)) else {
            return Self::all(Fact::Unknown);
        };
        if a.iter().zip(&b).any(|(&a, &b)| a != b && a != 1 && b != 1) {
            return Self::all(Fact::Unknown);
        }
        let dims = a.iter().zip(&b).map(|(&a, &b)| a.max(b)).collect();
        Self::of(dims, |place| combine(self.get(place), other.get(place)))
    }
}

/// Every place within `dims`, which hold `count` of them.
fn places(dims: &[usize], count: usize) -> impl Iterator<Item = Vec<usize>> + '_ {
    (0..count).map(move |mut index| {
        let mut place = vec![0; dims.len()];
        for (d, &size) in dims.iter().enumerate().rev() {
            place[d] = index % size;
            index /= size;
        }
        place
    })
}

/// The facts of each value of `function` of which any are known.
pub fn analyze(function: &Function) -> HashMap<&str, Facts> {
    let mut found: HashMap<&str, Facts> = HashMap::new();
    let declared = runtime::ASSUME_FINITE;
    if !function.attributes.iter().any(|a| a.name == declared) {
        return found;
    }
    let integers = constants(function);
    for op in &function.operations {
        let ([result], true) = (op.results.as_slice(), op.regions.is_empty()) else {
            continue;
        };
        let of = |operand: usize| {
            op.operands
                .get(operand)
                .and_then(|name| found.get(name.as_str()))
                .cloned()
                .unwrap_or_else(|| Facts::all(Fact::Unknown))
        };
        let values = |operand: usize| integers.get(op.operands.get(operand)?.as_str()).cloned();
        let facts = rule(op, &of, &values).unwrap_or_else(|| Facts::all(Fact::Unknown));
        if facts != Facts::all(Fact::Unknown) {
            found.insert(result, facts);
        }
    }
    found
}

/// The facts of the result of `op`, given those of its operands and the values
/// of those holding known integers; `None` if nothing is known.
fn rule(
    op: &Operation,
    of: &dyn Fn(usize) -> Facts,
    values: &dyn Fn(usize) -> Option<Vec<i64>>,
) -> Option<Facts> {
    let name = op.name.strip_prefix("runtime.")?;
    let dims = |r#type: &str| read_type(r#type).1;
    let result = dims(op.result_types.first()?)?;
    let input = || dims(op.operand_types.first()?);
    let attribute = |name: &str| {
        let found = op.attributes.iter().find(|a| a.name == name)?;
        found.value.as_deref()
    };
    let axis = |rank: usize| {
        let axis = attribute("axis")?.strip_suffix(" : i64")?.parse().ok()?;
        wrap(axis, rank)
    };
    Some(match name {
        "constant" => constant(attribute("value")?)?,
        "add" => of(0).broadcast(&of(1), Fact::add),
        "sub" => of(0).broadcast(&of(1), Fact::sub),
        "mul" => of(0).broadcast(&of(1), Fact::mul),
        "neg" => of(0).map(|f| match f {
            Fact::Low => Fact::Unknown,
            other => other,
        }),
        "cast" => {
            let float = ["f16", "bf16", "f32", "f64"].contains(&attribute("dtype")?);
            of(0).map(move |f| match f {
                Fact::Low if !float => Fact::Unknown,
                other => other,
            })
        }
        // A product of the lowest values may be as large as any.
        "matmul" | "matmul_nbits" => {
            let low = of(0).has_low() || name == "matmul" && of(1).has_low();
            Facts::all(if low { Fact::Unknown } else { Fact::Ordinary })
        }
        "softmax" => softmax(&of(0), &input()?, axis(result.len())?),
        // Each element of the result is one of the input, or broadcast.
        "expand" => of(0),
        "permute" => permute(&of(0), input()?.len(), attribute("perm")?)?,
        "reshape" | "squeeze_dims" | "unsqueeze_dims" => regroup(&of(0), &input()?, &result),
        "slice" => slice(op, &of(0), &input()?, values)?,
        "take" => {
            let input = input()?;
            let indices = dims(op.operand_types.get(1)?)?.len();
            take(&of(0), input.len(), axis(input.len())?, indices, values(1))?
        }
        "cat" => {
            let parts = (1..op.operands.len()).map(of);
            let fact = parts.fold(of(0).any(), |fact, part| fact.either(part.any()));
            Facts::all(fact)
        }
        _ => return None,
    })
}

/// The facts of a constant written as `value`.
fn constant(value: &str) -> Option<Facts> {
    let literal = Literal::read(value)?;
    let contents = literal.contents?;
    let dims: Vec<usize> = literal
        .dims
        .iter()
        .map(|&d| usize::try_from(d).ok())
        .collect::<Option<_>>()?;
    let lowest = -f64::from(f32::MAX);
    let facts: Vec<Fact> = contents
        .iter()
        .map(|element| match element {
            Some(Scalar::Int(0)) => Fact::Zero,
            Some(Scalar::Int(_)) => Fact::Ordinary,
            Some(Scalar::Float(v)) if *v == 0.0 => Fact::Zero,
            Some(Scalar::Float(v)) if *v <= lowest => Fact::Low,
            Some(Scalar::Float(v)) if v.abs() < ORDINARY => Fact::Ordinary,
            _ => Fact::Unknown,
        })
        .collect();
    let sizes = dims.clone();
    Some(Facts::of(dims, |place| {
        let index = place.iter().zip(&sizes).fold(0, |i, (&p, &s)| i * s + p);
        facts[index]
    }))
}

fn softmax(input: &Facts, dims: &[Option<i64>], axis: usize) -> Facts {
    let rank = dims.len();
    let Some(own) = input.padded(rank) else {
        return Facts::all(Fact::Ordinary);
    };
    // What is alike along the axis is not low beside anything that is not.
    let size = own[axis];
    Facts::of(own, |place| {
        let mut other = place.to_vec();
        let beside = (0..size).any(|i| {
            other[axis] = i;
            matches!(input.get(&other), Fact::Zero | Fact::Ordinary)
        });
        match input.get(place) {
            Fact::Low if beside => Fact::Zero,
            _ => Fact::Ordinary,
        }
    })
}

fn permute(input: &Facts, rank: usize, perm: &str) -> Option<Facts> {
    let own = input.padded(rank)?;
    let inside = perm.strip_prefix('[')?.strip_suffix(']')?;
    let order: Vec<usize> = match inside.trim() {
        "" => (0..rank).rev().collect(),
        list => list
            .split(',')
            .map(|d| d.trim().parse().ok())
            .collect::<Option<_>>()?,
    };
    if order.len() != rank {
        return None;
    }
    let dims = order
        .iter()
        .map(|&d| own.get(d).copied())
        .collect::<Option<_>>()?;
    Some(Facts::of(dims, |place| {
        let mut from = vec![0; rank];
        for (&p, &d) in place.iter().zip(&order) {
            from[d] = p;
        }
        input.get(&from)
    }))
}

/// The facts after an operation keeping the elements in order, under another
/// shape.
fn regroup(input: &Facts, dims: &[Option<i64>], result: &[Option<i64>]) -> Facts {
    let anywhere = || Facts::all(input.any());
    let Some(own) = input.padded(dims.len()) else {
        return anywhere();
    };
    // Where each dimension the facts differ along goes.
    let mut to = vec![None; result.len()];
    for (d, &size) in own.iter().enumerate().filter(|(_, size)| **size > 1) {
        match counterpart(dims, result, d) {
            Some(e) => to[e] = Some((d, size)),
            None => return anywhere(),
        }
    }
    let sizes = to.iter().map(|to| to.map_or(1, |(_, size)| size)).collect();
    Facts::of(sizes, |place| {
        let mut from = vec![0; own.len()];
        for (&p, to) in place.iter().zip(&to) {
            if let Some((d, _)) = to {
                from[*d] = p;
            }
        }
        input.get(&from)
    })
}

fn slice(
    op: &Operation,
    input: &Facts,
    dims: &[Option<i64>],
    values: &dyn Fn(usize) -> Option<Vec<i64>>,
) -> Option<Facts> {
    let rank = dims.len();
    let mut own = input.padded(rank)?;
    let given = |operand: usize| op.operand_types.get(operand).is_some_and(|t| t != "none");
    let (starts, ends) = (values(1)?, values(2)?);
    let count = starts.len();
    let axes = match given(3) {
        true => values(3)?,
        false => (0..i64::try_from(count).ok()?).collect(),
    };
    let steps = match given(4) {
        true => values(4)?,
        false => vec![1; count],
    };
    if [ends.len(), axes.len(), steps.len()] != [count; 3] {
        return None;
    }
    // The indices of the input at those of the result, where they differ.
    let mut taken: Vec<Option<Vec<usize>>> = vec![None; rank];
    for (((start, end), axis), step) in starts.into_iter().zip(ends).zip(axes).zip(steps) {
        let along = wrap(axis, rank)?;
        if own[along] == 1 {
            continue;
        }
        let size = i64::try_from(own[along]).ok()?;
        if step == 0 {
            return None;
        }
        // As the runtime bounds them.
        let from_back = |v: i64| if v < 0 { v.saturating_add(size) } else { v };
        let (low, high) = match step > 0 {
            true => ((0, size), (0, size)),
            false => ((0, size - 1), (-1, size - 1)),
        };
        let start = from_back(start).max(low.0).min(low.1);
        let end = from_back(end).max(high.0).min(high.1);
        let mut indices = Vec::new();
        let mut index = start;
        while (step > 0 && index < end) || (step < 0 && index > end) {
            indices.push(usize::try_from(index).ok()?);
            index = index.saturating_add(step);
        }
        own[along] = indices.len();
        taken[along] = Some(indices);
    }
    Some(Facts::of(own, |place| {
        let from: Vec<usize> = place
            .iter()
            .zip(&taken)
            .map(|(&p, taken)| taken.as_ref().map_or(p, |t| t[p]))
            .collect();
        input.get(&from)
    }))
}

fn take(
    input: &Facts,
    rank: usize,
    axis: usize,
    indices: usize,
    values: Option<Vec<i64>>,
) -> Option<Facts> {
    let own = input.padded(rank)?;
    let size = own[axis];
    // Alike along the axis, or taken from along it by indices of one dimension
    // at most, which are known.
    let known = values.filter(|_| indices < 2).filter(|_| size > 1);
    if size > 1 && known.is_none() {
        return Some(Facts::all(input.any()));
    }
    let places: Option<Vec<usize>> = match &known {
        Some(values) => Some(
            values
                .iter()
                .map(|&index| wrap(index, size))
                .collect::<Option<_>>()?,
        ),
        None => None,
    };
    let mut dims = own.clone();
    let along = (0..indices).map(|_| places.as_ref().map_or(1, Vec::len));
    dims.splice(axis..=axis, along);
    Some(Facts::of(dims, |place| {
        let mut from = place.to_vec();
        let index = match &places {
            Some(places) if indices == 1 => places[from[axis]],
            Some(places) => places[0],
            None => 0,
        };
        from.splice(axis..axis + indices, [index]);
        input.get(&from)
    }))
}

#[cfg(test)]
mod tests;
