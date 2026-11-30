//! Simplification: operations done a cheaper way, or not at all.
//!
//! - A `cast` to the type its operand already has goes, and what read its result
//!   reads the operand. One whose result the function returns stays.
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
//! the operations it can (see [`outline`](super::outline)).

use std::collections::{HashMap, HashSet};

use anyhow::Result;

use super::infer::{Literal, Scalar};
use super::{OptContext, Pass};
use crate::mlir::ast::{Function, Module, Operation};
use crate::mlir::dialects::runtime;

/// The pass.
pub struct Simplify;

impl Pass for Simplify {
    fn name(&self) -> &'static str {
        "simplify"
    }

    fn run(&self, module: &mut Module, context: &mut OptContext) -> Result<bool> {
        // Values read inside a region would keep the names rewrites remove.
        if module.has_regions() {
            context.writeln("skipped: the pass does not look into regions");
            return Ok(false);
        }
        let mut done = Done::default();
        for function in module.callees.iter_mut().chain([&mut module.function]) {
            simplify(function, &mut done);
        }
        context.writeln(format_args!(
            "{} casts removed, {} squares rewritten",
            done.casts, done.squares
        ));
        Ok(done.casts + done.squares > 0)
    }
}

/// How much was rewritten.
#[derive(Default)]
struct Done {
    casts: usize,
    squares: usize,
}

fn simplify(function: &mut Function, done: &mut Done) {
    let returned: HashSet<String> = function
        .operations
        .last()
        .into_iter()
        .flat_map(|op| op.operands.clone())
        .collect();
    // For each result of a removed operation, the value to read instead.
    let mut instead: HashMap<String, String> = HashMap::new();
    // The scalar constants that are 2.
    let mut twos: HashSet<String> = HashSet::new();
    // Those of them a rewrite no longer reads.
    let mut spared: HashSet<String> = HashSet::new();
    let mut operations = Vec::with_capacity(function.operations.len());
    for mut op in std::mem::take(&mut function.operations) {
        for operand in &mut op.operands {
            if let Some(value) = instead.get(operand) {
                operand.clone_from(value);
            }
        }
        if op.name == runtime::CONSTANT.name && is_two(&op) {
            twos.extend(op.results.iter().cloned());
        } else if op.name == runtime::CAST.name
            && changes_nothing(&op)
            && let ([result], [operand]) = (&op.results[..], &op.operands[..])
            && !returned.contains(result)
        {
            instead.insert(result.clone(), operand.clone());
            done.casts += 1;
            continue;
        } else if op.name == runtime::POWF.name
            && let [base, exponent] = &op.operands[..]
            && twos.contains(exponent)
            && op.result_types.iter().all(|t| element(t) == Some("f32"))
            && element(&op.operand_types[0]) == Some("f32")
        {
            spared.insert(exponent.clone());
            op.operands = vec![base.clone(), base.clone()];
            op.operand_types = vec![op.operand_types[0].clone(); 2];
            op.name = runtime::MUL.name.into();
            done.squares += 1;
        }
        operations.push(op);
    }
    let read: HashSet<&String> = operations.iter().flat_map(|op| &op.operands).collect();
    let unread: HashSet<String> = spared.into_iter().filter(|v| !read.contains(v)).collect();
    operations.retain(|op| !op.results.iter().any(|result| unread.contains(result)));
    function.operations = operations;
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
