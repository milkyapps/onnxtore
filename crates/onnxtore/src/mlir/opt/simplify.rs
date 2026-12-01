//! Simplification: operations done a cheaper way, or not at all.
//!
//! - A `cast` to the type its operand already has goes, and what read its result
//!   reads the operand. One whose result the function returns stays.
//! - Numbers computed from constants become constants: `arith.addi` and
//!   `arith.index_cast` give an `arith.constant`, and `tensor.from_elements` a
//!   `runtime.constant`, which the passes can read.
//! - A `take` from a `cat`, along the same axis, of constant indices that are
//!   all in one part reads that part:
//!
//! ```mlir
//! %c = "runtime.cat"(%a, %b) {axis = 0}                 // %a has 2 rows
//! %r = "runtime.take"(%c, %i) {axis = 0}                // %i is 3
//!                 ──►  %r = "runtime.take"(%b, %j) {axis = 0}   // %j is 1
//! ```
//!
//! - An operation whose results nothing reads goes, unless it has regions or is
//!   of a dialect, such as `func`, whose operations may do more than make them.
//! - `powf` of an `f32` tensor to a constant scalar 2 becomes the `mul` of the
//!   tensor by itself, which rounds the same, and the constant goes if nothing
//!   else reads it:
//!
//! ```mlir
//! %2 = "runtime.constant"() {value = dense<2.0> : tensor<f32>}
//! %3 = "runtime.powf"(%x, %2)      ──►  %3 = "runtime.mul"(%x, %x)
//! ```
//!
//! Both are cheaper, and neither leaves the GPU anything it cannot run between
//! the operations it can (see [`outline`](super::outline)). Every function is
//! simplified, the blocks of its loops included.

use std::collections::{HashMap, HashSet};

use anyhow::Result;

use super::copies::Names;
use super::demand::wrap;
use super::infer::{Literal, Scalar, read_type};
use super::{OptContext, Pass, unroll};
use crate::mlir;
use crate::mlir::ast::{Attribute, Function, Module, Operation};
use crate::mlir::dialects::runtime;

/// The pass.
pub struct Simplify;

impl Pass for Simplify {
    fn name(&self) -> &'static str {
        "simplify"
    }

    fn run(&self, module: &mut Module, context: &mut OptContext) -> Result<bool> {
        let mut done = Done::default();
        for function in module.callees.iter_mut().chain([&mut module.function]) {
            simplify(function, &mut done);
        }
        context.writeln(format_args!(
            "{} casts removed, {} squares rewritten, {} numbers computed",
            done.casts, done.squares, done.numbers
        ));
        context.writeln(format_args!(
            "{} takes of one part, {} unread operations removed",
            done.takes, done.unread
        ));
        Ok(done.casts + done.squares + done.numbers + done.takes + done.unread > 0)
    }
}

/// How much was rewritten.
#[derive(Default)]
struct Done {
    casts: usize,
    squares: usize,
    numbers: usize,
    takes: usize,
    unread: usize,
}

fn simplify(function: &mut Function, done: &mut Done) {
    let mut seen = Seen {
        returned: function
            .operations
            .last()
            .into_iter()
            .flat_map(|op| op.operands.clone())
            .collect(),
        names: Names::of(function),
        twos: HashSet::new(),
        instead: HashMap::new(),
        constants: HashMap::new(),
        indices: HashMap::new(),
        cats: HashMap::new(),
    };
    rewrite(&mut function.operations, &mut seen, done);
    remove_unread(&mut function.operations, &mut HashSet::new(), done);
}

/// What is known of a function while going through it.
struct Seen {
    /// The names its values have, for new ones.
    names: Names,
    /// The values it returns.
    returned: HashSet<String>,
    /// For each result of a removed operation, the value to read instead.
    instead: HashMap<String, String>,
    /// The scalar constants that are 2.
    twos: HashSet<String>,
    /// The values of the `arith.constant` operations.
    constants: HashMap<String, i64>,
    /// The elements of the integer constants small enough to be followed.
    indices: HashMap<String, Vec<i64>>,
    /// The `cat` operations, by their results.
    cats: HashMap<String, Operation>,
}

/// Rewrites a block, and those of its operations' regions, in the order of the
/// text, in which values are defined before they are read.
fn rewrite(operations: &mut Vec<Operation>, seen: &mut Seen, done: &mut Done) {
    let mut kept = Vec::with_capacity(operations.len());
    for mut op in std::mem::take(operations) {
        for operand in &mut op.operands {
            if let Some(value) = seen.instead.get(operand) {
                operand.clone_from(value);
            }
        }
        if let Some(computed) = compute(&op, &seen.constants) {
            op = computed;
            done.numbers += 1;
        }
        if let (Some(value), [result]) = (unroll::number(&op), op.results.as_slice()) {
            seen.constants.insert(result.clone(), value);
        }
        // The part may be a `cat` of its own.
        while let Some(constant) = take_part(&mut op, seen) {
            kept.extend(constant);
            done.takes += 1;
        }
        if let [result] = op.results.as_slice() {
            if op.name == runtime::CAT.name {
                seen.cats.insert(result.clone(), op.clone());
            } else if op.name == runtime::CONSTANT.name
                && let Some(values) = integers(&op)
            {
                seen.indices.insert(result.clone(), values);
            }
        }
        if op.name == runtime::CONSTANT.name && is_two(&op) {
            seen.twos.extend(op.results.iter().cloned());
        } else if op.name == runtime::CAST.name
            && changes_nothing(&op)
            && let ([result], [operand]) = (&op.results[..], &op.operands[..])
            && !seen.returned.contains(result)
        {
            seen.instead.insert(result.clone(), operand.clone());
            done.casts += 1;
            continue;
        } else if op.name == runtime::POWF.name
            && let [base, exponent] = &op.operands[..]
            && seen.twos.contains(exponent)
            && op.result_types.iter().all(|t| element(t) == Some("f32"))
            && element(&op.operand_types[0]) == Some("f32")
        {
            op.operands = vec![base.clone(), base.clone()];
            op.operand_types = vec![op.operand_types[0].clone(); 2];
            op.name = runtime::MUL.name.into();
            done.squares += 1;
        }
        for region in &mut op.regions {
            rewrite(&mut region.operations, seen, done);
        }
        kept.push(op);
    }
    *operations = kept;
}

/// The constant `op` comes to, if it computes numbers from `constants`.
fn compute(op: &Operation, constants: &HashMap<String, i64>) -> Option<Operation> {
    let ([_], [r#type]) = (op.results.as_slice(), op.result_types.as_slice()) else {
        return None;
    };
    let known: Vec<i64> = op
        .operands
        .iter()
        .map(|operand| constants.get(operand).copied())
        .collect::<Option<_>>()?;
    let (name, value) = match (op.name.as_str(), known.as_slice()) {
        ("arith.addi", [a, b]) => {
            let sum = a.checked_add(*b)?;
            ("arith.constant", format!("{sum} : {type}"))
        }
        ("arith.index_cast", [value]) => ("arith.constant", format!("{value} : {type}")),
        // A vector of them, as the lowering makes it.
        ("tensor.from_elements", values)
            if !values.is_empty()
                && *r#type == format!("tensor<{}xi64>", values.len())
                && op.operand_types.iter().all(|t| t == "i64") =>
        {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let dims = [i64::try_from(values.len()).ok()?];
            let mut dense = Vec::new();
            mlir::write_dense(&mut dense, r#type, &dims, &bytes, false).ok()?;
            (runtime::CONSTANT.name, String::from_utf8(dense).ok()?)
        }
        _ => return None,
    };
    Some(constant(
        name,
        value,
        op.results.clone(),
        op.result_types.clone(),
    ))
}

/// An operation of `name` giving `value`.
fn constant(name: &str, value: String, results: Vec<String>, types: Vec<String>) -> Operation {
    Operation {
        results,
        name: name.into(),
        operands: Vec::new(),
        attributes: vec![Attribute {
            name: "value".into(),
            value: Some(value),
        }],
        operand_types: Vec::new(),
        result_types: types,
        regions: Vec::new(),
    }
}

/// The elements of a `runtime.constant` of integers.
fn integers(op: &Operation) -> Option<Vec<i64>> {
    Literal::read(attribute(op, "value")?)?
        .contents?
        .into_iter()
        .map(|element| match element {
            Some(Scalar::Int(value)) => Some(value),
            _ => None,
        })
        .collect()
}

/// Makes a `take` from a `cat` read the one part all its indices are in, if
/// there is one, and gives the constant of the indices within it, if they are
/// not those it had.
fn take_part(op: &mut Operation, seen: &mut Seen) -> Option<Option<Operation>> {
    if op.name != runtime::TAKE.name {
        return None;
    }
    let [input, indices] = op.operands.as_slice() else {
        return None;
    };
    let cat = seen.cats.get(input)?;
    let values = seen.indices.get(indices)?;
    let rank = read_type(cat.result_types.first()?).1?.len();
    let along = |op: &Operation| {
        wrap(
            attribute(op, "axis")?
                .strip_suffix(" : i64")?
                .parse()
                .ok()?,
            rank,
        )
    };
    let axis = along(op)?;
    if along(cat)? != axis {
        return None;
    }
    // The size of each part along the axis.
    let sizes: Vec<usize> = cat
        .operand_types
        .iter()
        .map(|t| usize::try_from((*read_type(t).1?.get(axis)?)?).ok())
        .collect::<Option<_>>()?;
    let total = sizes.iter().sum();
    // An index out of range is left for the runtime to refuse.
    let places: Vec<usize> = values
        .iter()
        .map(|&index| wrap(index, total))
        .collect::<Option<_>>()?;
    let first = *places.first()?;
    let mut start = 0;
    let part = sizes.iter().position(|&size| {
        let holds = first < start + size;
        if !holds {
            start += size;
        }
        holds
    })?;
    let end = start + sizes[part];
    if !places.iter().all(|place| (start..end).contains(place)) {
        return None;
    }
    let moved: Vec<i64> = places
        .iter()
        .map(|place| i64::try_from(place - start).ok())
        .collect::<Option<_>>()?;
    let new = if moved == *values {
        None
    } else {
        let r#type = op.operand_types.get(1)?;
        let (element, dims) = read_type(r#type);
        let dims: Vec<i64> = dims?.into_iter().collect::<Option<_>>()?;
        let bytes: Vec<u8> = match element? {
            "i64" => moved.iter().flat_map(|v| v.to_le_bytes()).collect(),
            "i32" => moved
                .iter()
                .map(|&v| i32::try_from(v).ok().map(i32::to_le_bytes))
                .collect::<Option<Vec<_>>>()?
                .concat(),
            _ => return None,
        };
        let mut dense = Vec::new();
        mlir::write_dense(&mut dense, r#type, &dims, &bytes, false).ok()?;
        let value = String::from_utf8(dense).ok()?;
        Some((value, r#type.clone()))
    };
    let whole = cat.operands.get(part)?.clone();
    let whole_type = cat.operand_types.get(part)?.clone();
    let new = new.map(|(value, r#type)| {
        let name = seen.names.fresh(&format!("{}.part", op.operands[1]));
        seen.indices.insert(name.clone(), moved);
        op.operands[1].clone_from(&name);
        constant(runtime::CONSTANT.name, value, vec![name], vec![r#type])
    });
    op.operands[0] = whole;
    op.operand_types[0] = whole_type;
    Some(new)
}

/// Whether all an operation does is make its results.
fn only_makes_results(op: &Operation) -> bool {
    let of = ["runtime.", "arith.", "tensor."];
    of.iter().any(|dialect| op.name.starts_with(dialect))
        && !op.results.is_empty()
        && op.regions.is_empty()
}

/// Removes the operations of a block, and of the blocks within it, whose results
/// nothing reads, adding to `read` what the others do. Going back, all that read
/// a value come before what defines it, so the operations only an unread one
/// read go too.
fn remove_unread(operations: &mut Vec<Operation>, read: &mut HashSet<String>, done: &mut Done) {
    let mut kept = Vec::with_capacity(operations.len());
    for mut op in std::mem::take(operations).into_iter().rev() {
        if only_makes_results(&op) && !op.results.iter().any(|r| read.contains(r)) {
            done.unread += 1;
            continue;
        }
        for region in &mut op.regions {
            remove_unread(&mut region.operations, read, done);
        }
        read.extend(op.operands.iter().cloned());
        kept.push(op);
    }
    kept.reverse();
    *operations = kept;
}

/// The element type of a `tensor<...>` type.
fn element(r#type: &str) -> Option<&str> {
    r#type
        .strip_prefix("tensor<")?
        .strip_suffix('>')?
        .rsplit('x')
        .next()
}

/// Whether a `cast` is to the type its operand has.
fn changes_nothing(op: &Operation) -> bool {
    let to = attribute(op, "dtype");
    op.operand_types == op.result_types
        && to.is_some()
        && op.result_types.iter().all(|t| element(t) == to)
}

/// Whether a `constant` is the number 2, as a tensor of no dimensions.
fn is_two(op: &Operation) -> bool {
    attribute(op, "value")
        .and_then(Literal::read)
        .is_some_and(|literal| {
            literal.dims.is_empty()
                && matches!(
                    literal.contents.as_deref(),
                    Some([Some(value)])
                        if *value == Scalar::Float(2.0) || *value == Scalar::Int(2)
                )
        })
}

fn attribute<'a>(op: &'a Operation, name: &str) -> Option<&'a str> {
    op.attributes
        .iter()
        .find(|a| a.name == name)
        .and_then(|a| a.value.as_deref())
}

#[cfg(test)]
mod tests;
