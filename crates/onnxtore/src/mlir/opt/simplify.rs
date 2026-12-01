//! Simplification: operations done a cheaper way, or not at all.
//!
//! - A `cast` to the type its operand already has goes, and what read its result
//!   reads the operand. One whose result the function returns stays.
//! - Numbers computed from constants become constants: `arith.addi` and
//!   `arith.index_cast` give an `arith.constant`, and `tensor.from_elements` a
//!   `runtime.constant`, which the passes can read.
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

use super::infer::{Literal, Scalar};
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
        Ok(done.casts + done.squares + done.numbers > 0)
    }
}

/// How much was rewritten.
#[derive(Default)]
struct Done {
    casts: usize,
    squares: usize,
    numbers: usize,
}

fn simplify(function: &mut Function, done: &mut Done) {
    let mut seen = Seen {
        returned: function
            .operations
            .last()
            .into_iter()
            .flat_map(|op| op.operands.clone())
            .collect(),
        ..Seen::default()
    };
    rewrite(&mut function.operations, &mut seen, done);
    let read: HashSet<&String> = function
        .operations
        .iter()
        .flat_map(|op| op.nested())
        .flat_map(|op| &op.operands)
        .collect();
    let unread: HashSet<String> = seen
        .spared
        .into_iter()
        .filter(|value| !read.contains(value))
        .collect();
    remove(&mut function.operations, &unread);
}

/// What is known of a function while going through it.
#[derive(Default)]
struct Seen {
    /// The values it returns.
    returned: HashSet<String>,
    /// For each result of a removed operation, the value to read instead.
    instead: HashMap<String, String>,
    /// The scalar constants that are 2.
    twos: HashSet<String>,
    /// Those of them a rewrite no longer reads.
    spared: HashSet<String>,
    /// The values of the `arith.constant` operations.
    constants: HashMap<String, i64>,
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
            seen.spared.insert(exponent.clone());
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
    Some(Operation {
        results: op.results.clone(),
        name: name.into(),
        operands: Vec::new(),
        attributes: vec![Attribute {
            name: "value".into(),
            value: Some(value),
        }],
        operand_types: Vec::new(),
        result_types: op.result_types.clone(),
        regions: Vec::new(),
    })
}

/// Removes the operations defining any of `values`.
fn remove(operations: &mut Vec<Operation>, values: &HashSet<String>) {
    operations.retain(|op| !op.results.iter().any(|result| values.contains(result)));
    for op in operations {
        for region in &mut op.regions {
            remove(&mut region.operations, values);
        }
    }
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
