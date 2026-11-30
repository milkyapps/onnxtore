//! Putting what was learned into the module.

use std::collections::{HashMap, HashSet};

use super::dim::Dim;
use super::solve::Solution;
use super::{Problem, Scalar, View, encode, size, write_type};
use crate::mlir;
use crate::mlir::ast::{Attribute, Module, Operation};
use crate::weights::INLINE_LIMIT;

/// What a rewrite changed.
#[derive(Debug, Default, PartialEq)]
pub struct Changes {
    /// Results whose type now says more, among the operations left.
    pub types: usize,
    /// Operations left that are now constants.
    pub folded: usize,
    /// Operations whose results nothing reads any more.
    pub removed: usize,
}

impl Changes {
    pub fn any(&self) -> bool {
        *self != Self::default()
    }
}

/// Folds what is known into constants, removes what nothing reads, and writes
/// the types.
///
/// The signature stays as it is, so arguments and returned values keep their
/// types, and returned values are not folded: `func.return` must match it.
pub fn rewrite(module: &mut Module, problem: &Problem, solution: &Solution) -> Changes {
    let ids: HashMap<&str, usize> = problem
        .values
        .iter()
        .enumerate()
        .map(|(value, name)| (name.as_str(), value))
        .collect();
    let view = |name: &str| ids.get(name).map(|value| solution.view(*value));
    let externals: HashSet<String> = module
        .externals
        .iter()
        .map(|e| format!("@{}", e.name))
        .collect();
    let asks_the_host = |op: &Operation| {
        op.name == "func.call"
            && op
                .attributes
                .iter()
                .any(|a| a.value.as_ref().is_some_and(|v| externals.contains(v)))
    };
    let function = &mut module.function;
    // The values whose types a signature spells: those returned, and those
    // passed to or from a host function.
    let returned: HashSet<String> = function
        .operations
        .iter()
        .flat_map(|op| match () {
            () if op.name == "func.return" => op.operands.clone(),
            () if asks_the_host(op) => [op.operands.clone(), op.results.clone()].concat(),
            () => Vec::new(),
        })
        .collect();

    // What each operation folds to, if it does.
    let folds: Vec<Option<(String, String)>> = function
        .operations
        .iter()
        .map(|op| {
            let foldable = op.name.starts_with("runtime.")
                && !matches!(
                    op.name.as_str(),
                    "runtime.constant" | "runtime.weight" | "runtime.none"
                );
            match op.results.as_slice() {
                [result] if foldable && !returned.contains(result) => {
                    view(result).and_then(constant)
                }
                _ => None,
            }
        })
        .collect();

    // What is still read, last use first, so that everything only a dead
    // operation read goes too. A folded operation reads nothing.
    let mut live: HashSet<&str> = HashSet::new();
    let mut keep = vec![false; function.operations.len()];
    for (index, op) in function.operations.iter().enumerate().rev() {
        // What the host does is more than what it returns.
        if op.results.is_empty()
            || asks_the_host(op)
            || op.results.iter().any(|r| live.contains(r.as_str()))
        {
            keep[index] = true;
            if folds[index].is_none() {
                live.extend(op.operands.iter().map(String::as_str));
            }
        }
    }

    let mut changes = Changes::default();
    let operations = std::mem::take(&mut function.operations);
    for ((mut op, fold), kept) in operations.into_iter().zip(folds).zip(keep) {
        if !kept {
            changes.removed += 1;
            continue;
        }
        if let Some((r#type, dense)) = fold {
            op = Operation {
                regions: Vec::new(),
                results: op.results,
                name: "runtime.constant".into(),
                operands: Vec::new(),
                attributes: vec![Attribute {
                    name: "value".into(),
                    value: Some(dense),
                }],
                operand_types: Vec::new(),
                result_types: vec![r#type],
            };
            changes.folded += 1;
        }
        for (result, r#type) in op.results.iter().zip(&mut op.result_types) {
            let known = view(result).and_then(|v| write_type(v.element, v.shape));
            if let Some(known) = known
                && !returned.contains(result)
                && *r#type != known
            {
                *r#type = known;
                changes.types += 1;
            }
        }
        function.operations.push(op);
    }

    // Uses say what the definitions say.
    let mut types: HashMap<String, String> = function
        .arguments
        .iter()
        .map(|a| (a.id.clone(), a.r#type.clone()))
        .collect();
    for op in &function.operations {
        for (result, r#type) in op.results.iter().zip(&op.result_types) {
            types.insert(result.clone(), r#type.clone());
        }
    }
    for op in &mut function.operations {
        for (operand, r#type) in op.operands.iter().zip(&mut op.operand_types) {
            if let Some(known) = types.get(operand) {
                r#type.clone_from(known);
            }
        }
    }
    changes
}

/// The type and the `dense<...>` attribute of a value known entirely, if it is
/// small enough to be written in the module. A symbolic dimension is not a
/// known one, and `encode` refuses a symbolic element, so nothing symbolic
/// folds.
fn constant(view: View) -> Option<(String, String)> {
    let element = view.element?;
    let dims: Vec<i64> = view
        .shape?
        .iter()
        .map(|d| d.as_ref().and_then(Dim::as_const))
        .collect::<Option<_>>()?;
    let items: Vec<Scalar> = view.contents?.iter().cloned().collect::<Option<_>>()?;
    let count = dims
        .iter()
        .try_fold(1usize, |n, d| n.checked_mul(usize::try_from(*d).ok()?))?;
    let size = size(element)?;
    (items.len() == count && count * size <= INLINE_LIMIT).then_some(())?;
    let mut bytes = Vec::with_capacity(count * size);
    for item in items {
        encode(element, item, &mut bytes)?;
    }
    let r#type = write_type(Some(element), view.shape)?;
    let mut dense = Vec::new();
    mlir::write_dense(&mut dense, &r#type, &dims, &bytes, element == "i1").ok()?;
    Some((r#type, String::from_utf8(dense).ok()?))
}
