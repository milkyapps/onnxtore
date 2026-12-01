//! Naming the copies passes make of operations, so that each value keeps a name
//! of its own.

use std::collections::{HashMap, HashSet};

use crate::mlir::ast::{Function, Operation};

/// The names the values of a function have.
pub struct Names(HashSet<String>);

impl Names {
    pub fn of(function: &Function) -> Self {
        let mut taken = HashSet::new();
        function.definitions(&mut |name, _| {
            taken.insert(name.to_string());
        });
        Self(taken)
    }

    /// `wanted`, or else `wanted_1`, `wanted_2` and so on: the first that no
    /// value has, which one now does. A name starting with a digit must be all
    /// digits, so any other gets `_` before it: `%7.0` is `%_7.0`.
    pub fn fresh(&mut self, wanted: &str) -> String {
        let bare = wanted.trim_start_matches('%');
        let numbered = bare.starts_with(|c: char| c.is_ascii_digit())
            && !bare.bytes().all(|b| b.is_ascii_digit());
        let wanted = match numbered {
            true => format!("%_{bare}"),
            false => wanted.to_string(),
        };
        let mut name = wanted.clone();
        let mut next = 0;
        while !self.0.insert(name.clone()) {
            next += 1;
            name = format!("{wanted}_{next}");
        }
        name
    }
}

/// Gives every value of a block that `to` names its new name, where it is
/// defined and where it is read.
pub fn rename(operations: &mut [Operation], to: &HashMap<String, String>) {
    let change = |value: &mut String| {
        if let Some(new) = to.get(value) {
            value.clone_from(new);
        }
    };
    for op in operations {
        op.results.iter_mut().for_each(change);
        op.operands.iter_mut().for_each(change);
        for region in &mut op.regions {
            region.arguments.iter_mut().for_each(|a| change(&mut a.id));
            rename(&mut region.operations, to);
        }
    }
}
