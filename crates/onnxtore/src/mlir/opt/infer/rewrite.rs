//! Putting what was learned into the module.

use std::collections::{HashMap, HashSet};

use super::dim::Dim;
use super::solve::Solution;
use super::{Problem, Scalar, View, encode, size, write_type};
use crate::mlir;
use crate::mlir::ast::{Attribute, Function, Operation};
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

    pub fn add(&mut self, other: Self) {
        self.types += other.types;
        self.folded += other.folded;
        self.removed += other.removed;
    }
}

/// Folds what is known into constants, removes what nothing reads, and writes
/// the types.
///
/// The signature stays as it is, so arguments and returned values keep their
/// types, and returned values are not folded: `func.return` must match it. For
/// the same reason, so does what passes into or out of a call or an operation
/// with regions, and neither is removed: a function may call the host, which is
/// more than what it returns.
pub fn rewrite(function: &mut Function, problem: &Problem, solution: &Solution) -> Changes {
    let ids: HashMap<&str, usize> = problem
        .values
        .iter()
        .enumerate()
        .map(|(value, name)| (name.as_str(), value))
        .collect();
    let view = |name: &str| ids.get(name).map(|value| solution.view(*value));
    let mut fixed = HashSet::new();
    spelled(&function.operations, false, &mut fixed);

    // What each operation folds to, if it does, by its result.
    let folds: HashMap<String, (String, String)> = function
        .operations
        .iter()
        .flat_map(|op| op.nested())
        .filter_map(|op| {
            let foldable = op.name.starts_with("runtime.")
                && !matches!(
                    op.name.as_str(),
                    "runtime.constant" | "runtime.weight" | "runtime.none"
                );
            match op.results.as_slice() {
                [result] if foldable && !fixed.contains(result.as_str()) => {
                    Some((result.clone(), view(result).and_then(constant)?))
                }
                _ => None,
            }
        })
        .collect();

    let mut dead = HashSet::new();
    mark(&function.operations, &folds, &mut HashSet::new(), &mut dead);

    let mut changes = Changes::default();
    let learned = |name: &str| {
        let view = view(name).filter(|_| !fixed.contains(name))?;
        write_type(view.element, view.shape)
    };
    let found = Found {
        folds,
        dead,
        learned: &learned,
    };
    found.apply(&mut function.operations, &mut changes);

    // Uses say what the definitions say.
    let mut types = HashMap::new();
    function.definitions(&mut |name, r#type| {
        types.insert(name.to_string(), r#type.to_string());
    });
    retype(&mut function.operations, &types);
    changes
}

/// Adds to `fixed` the values of a block whose types something else spells: a
/// signature, a call, an operation with regions, or what ends its blocks.
fn spelled(operations: &[Operation], in_a_region: bool, fixed: &mut HashSet<String>) {
    for op in operations {
        if matches!(op.name.as_str(), "func.return" | "func.call")
            || !op.regions.is_empty()
            || (in_a_region && op.results.is_empty())
        {
            fixed.extend(op.operands.iter().chain(&op.results).cloned());
        }
        for region in &op.regions {
            fixed.extend(region.arguments.iter().map(|a| a.id.clone()));
            spelled(&region.operations, true, fixed);
        }
    }
}

/// Adds to `dead` the first result of each operation of a block that nothing
/// reads, going from the last use to the first, so that everything only a dead
/// operation read goes too. A folded operation reads nothing.
fn mark<'a>(
    operations: &'a [Operation],
    folds: &HashMap<String, (String, String)>,
    live: &mut HashSet<&'a str>,
    dead: &mut HashSet<String>,
) {
    for op in operations.iter().rev() {
        let needed = op.name == "func.call"
            || !op.regions.is_empty()
            || op.results.iter().any(|r| live.contains(r.as_str()));
        match op.results.first() {
            Some(first) if !needed => {
                dead.insert(first.clone());
            }
            first => {
                // What the blocks read, then the operation itself.
                for region in op.regions.iter().rev() {
                    mark(&region.operations, folds, live, dead);
                }
                if !first.is_some_and(|first| folds.contains_key(first)) {
                    live.extend(op.operands.iter().map(String::as_str));
                }
            }
        }
    }
}

/// What is to be done to the operations of a function.
struct Found<'a> {
    folds: HashMap<String, (String, String)>,
    dead: HashSet<String>,
    /// The type a value is now known to have, if it may change.
    learned: &'a dyn Fn(&str) -> Option<String>,
}

impl Found<'_> {
    fn apply(&self, operations: &mut Vec<Operation>, changes: &mut Changes) {
        for mut op in std::mem::take(operations) {
            let first = op.results.first();
            if first.is_some_and(|first| self.dead.contains(first)) {
                changes.removed += 1;
                continue;
            }
            if let Some((r#type, dense)) = first.and_then(|first| self.folds.get(first)) {
                op = Operation {
                    regions: Vec::new(),
                    results: op.results,
                    name: "runtime.constant".into(),
                    operands: Vec::new(),
                    attributes: vec![Attribute {
                        name: "value".into(),
                        value: Some(dense.clone()),
                    }],
                    operand_types: Vec::new(),
                    result_types: vec![r#type.clone()],
                };
                changes.folded += 1;
            }
            for (result, r#type) in op.results.iter().zip(&mut op.result_types) {
                if let Some(known) = (self.learned)(result)
                    && *r#type != known
                {
                    *r#type = known;
                    changes.types += 1;
                }
            }
            for region in &mut op.regions {
                self.apply(&mut region.operations, changes);
            }
            operations.push(op);
        }
    }
}

/// Gives the operands of a block's operations the types of `types`.
fn retype(operations: &mut [Operation], types: &HashMap<String, String>) {
    for op in operations {
        for (operand, r#type) in op.operands.iter().zip(&mut op.operand_types) {
            if let Some(known) = types.get(operand) {
                r#type.clone_from(known);
            }
        }
        for region in &mut op.regions {
            retype(&mut region.operations, types);
        }
    }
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
