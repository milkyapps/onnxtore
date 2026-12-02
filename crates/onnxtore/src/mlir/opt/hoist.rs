//! Computing once what weights and constants alone decide, such as a table a
//! model prepares from its weights each time it runs:
//!
//! ```mlir
//! %w = "runtime.weight"() {name = "codebook"}   %n = "func.call"() {callee = @f.once, runtime.once}
//! %s = "runtime.mul"(%w, %w)                 ──►  %y = "runtime.matmul"(%x, %n)
//! %n = "runtime.permute"(%s)
//! %y = "runtime.matmul"(%x, %n)
//! ```
//!
//! The operations move into a private function of no arguments, and the call to
//! it is marked [`runtime::ONCE`]: the runtime keeps what it returns, and calls
//! it again only once weights are loaded anew.
//!
//! An operation is computed alike by every call of its function if it reads only
//! weights, constants and what such operations make: arguments, and what calls
//! and loops give, are not. It is moved if its work is at least [`WORTH`], or if
//! it reads what is moved, with what it needs; operations within blocks stay.
//! What is moved is kept, for as long as the weights are.

use std::collections::{HashMap, HashSet};

use anyhow::Result;

use super::parallel::work;
use super::{OptContext, Pass};
use crate::mlir::ast::{Attribute, Function, Module, Operation, Output};
use crate::mlir::dialects::runtime;

/// The least work of an operation, as [`super::parallel`] counts it, worth
/// keeping its result for.
pub const WORTH: u64 = 10_000;

/// The pass.
pub struct Hoist;

impl Pass for Hoist {
    fn name(&self) -> &'static str {
        "hoist"
    }

    fn run(&self, module: &mut Module, context: &mut OptContext) -> Result<bool> {
        let declared = module.externals.iter().map(|d| d.name.clone());
        let mut names: HashSet<String> = module
            .functions()
            .map(|f| f.name.clone())
            .chain(declared)
            .collect();
        // What is already computed once stays as it is.
        let kept: HashSet<String> = module
            .functions()
            .flat_map(|f| &f.operations)
            .flat_map(Operation::nested)
            .filter(|op| op.attributes.iter().any(|a| a.name == runtime::ONCE))
            .filter_map(|op| callee(op).map(str::to_string))
            .collect();
        let mut changed = false;
        let mut report = |function: &Function, once: &Function| {
            let moved = once.operations.iter().filter(|op| !leaf(op)).count() - 1;
            context.writeln(format_args!(
                "@{}: {moved} operations are computed once, in @{}",
                function.name, once.name
            ));
        };
        // What is made for a function goes before it, as what it calls does.
        for mut function in std::mem::take(&mut module.callees) {
            let once = (!kept.contains(&function.name))
                .then(|| hoist(&mut function, &mut names))
                .flatten();
            if let Some(once) = once {
                report(&function, &once);
                module.callees.push(once);
                changed = true;
            }
            module.callees.push(function);
        }
        if let Some(once) = hoist(&mut module.function, &mut names) {
            report(&module.function, &once);
            module.callees.push(once);
            changed = true;
        }
        Ok(changed)
    }
}

/// The function `op` calls, without the `@`.
fn callee(op: &Operation) -> Option<&str> {
    let attribute = op.attributes.iter().find(|a| a.name == "callee")?;
    attribute.value.as_deref()?.strip_prefix('@')
}

/// Whether `op` only names a value there is without computing.
fn leaf(op: &Operation) -> bool {
    let leaves = [&runtime::WEIGHT, &runtime::CONSTANT, &runtime::NONE];
    op.name == "arith.constant" || leaves.iter().any(|def| def.name == op.name)
}

/// Whether `op` gives the same each time, reading what is `alike` itself.
fn repeats(op: &Operation, alike: &HashSet<&str>) -> bool {
    let computes = ["runtime.", "arith.", "tensor."];
    leaf(op)
        || op.regions.is_empty()
            && computes.iter().any(|prefix| op.name.starts_with(prefix))
            && !op.operands.is_empty()
            && op.operands.iter().all(|o| alike.contains(o.as_str()))
}

/// Moves what every call of `function` computes alike into a function of its
/// own, named after it and unlike `names`, if there is anything worth it.
fn hoist(function: &mut Function, names: &mut HashSet<String>) -> Option<Function> {
    let operations = &function.operations;
    let mut alike: HashSet<&str> = HashSet::new();
    // Where each value of the function's own block is made.
    let mut made: HashMap<&str, usize> = HashMap::new();
    let mut moved = vec![false; operations.len()];
    for (at, op) in operations.iter().enumerate() {
        for result in &op.results {
            made.insert(result, at);
        }
        if !repeats(op, &alike) {
            continue;
        }
        alike.extend(op.results.iter().map(String::as_str));
        let follows = op
            .operands
            .iter()
            .any(|o| made.get(o.as_str()).is_some_and(|&from| moved[from]));
        moved[at] = !leaf(op) && (work(op) >= WORTH || follows);
    }
    // What those read moves too, and what names it needs is made there as well.
    let mut needed = vec![false; operations.len()];
    for at in (0..operations.len()).rev() {
        if !moved[at] {
            continue;
        }
        for operand in &operations[at].operands {
            let &from = made.get(operand.as_str())?;
            if leaf(&operations[from]) {
                needed[from] = true;
            } else {
                moved[from] = true;
            }
        }
    }
    let read: HashSet<&str> = operations
        .iter()
        .zip(&moved)
        .filter(|(_, moved)| !**moved)
        .flat_map(|(op, _)| op.nested())
        .flat_map(|op| op.operands.iter().map(String::as_str))
        .collect();
    // What the function still reads of what moved, with the types.
    let (kept, types): (Vec<String>, Vec<String>) = operations
        .iter()
        .zip(&moved)
        .filter(|(_, moved)| **moved)
        .flat_map(|(op, _)| op.results.iter().zip(&op.result_types))
        .filter(|(result, _)| read.contains(result.as_str()))
        .map(|(result, r#type)| (result.clone(), r#type.clone()))
        .unzip();
    if kept.is_empty() {
        return None;
    }
    let mut name = format!("{}.once", function.name);
    while !names.insert(name.clone()) {
        name.push('_');
    }
    let mut body: Vec<Operation> = operations
        .iter()
        .enumerate()
        .filter(|&(at, _)| moved[at] || needed[at])
        .map(|(_, op)| op.clone())
        .collect();
    body.push(Operation {
        results: Vec::new(),
        name: "func.return".into(),
        operands: kept.clone(),
        attributes: Vec::new(),
        operand_types: types.clone(),
        result_types: Vec::new(),
        regions: Vec::new(),
    });
    let once = Function {
        name: name.clone(),
        arguments: Vec::new(),
        results: types
            .iter()
            .map(|r#type| Output {
                r#type: r#type.clone(),
                attributes: Vec::new(),
            })
            .collect(),
        attributes: Vec::new(),
        operations: body,
    };
    // The names read by nothing else go with what moved.
    let unread: Vec<bool> = operations
        .iter()
        .enumerate()
        .map(|(at, op)| needed[at] && !op.results.iter().any(|r| read.contains(r.as_str())))
        .collect();
    let call = Operation {
        results: kept,
        name: "func.call".into(),
        operands: Vec::new(),
        attributes: vec![
            Attribute {
                name: "callee".into(),
                value: Some(format!("@{name}")),
            },
            Attribute {
                name: runtime::ONCE.into(),
                value: None,
            },
        ],
        operand_types: Vec::new(),
        result_types: types,
        regions: Vec::new(),
    };
    let mut at = 0;
    function.operations.retain(|_| {
        at += 1;
        !moved[at - 1] && !unread[at - 1]
    });
    // It reads nothing, so it can come before all that reads it.
    function.operations.insert(0, call);
    Some(once)
}

#[cfg(test)]
mod tests;
