//! Unrolling: a loop that runs a number of times known while compiling becomes
//! that many copies of its block, one after another.
//!
//! ```mlir
//! %1 = "scf.for"(%zero, %two, %one, %0) ({    %i.0 = "arith.constant"() {value = 0 : index}
//! ^bb0(%i: index, %x: tensor<f32>):           %2.0 = "f"(%i.0, %0)
//!   %2 = "f"(%i, %x)                     ──►  %i.1 = "arith.constant"() {value = 1 : index}
//!   "scf.yield"(%2)                           %2.1 = "f"(%i.1, %2.0)
//! }) ...
//! ```
//!
//! What read the results of the loop reads what the last copy yields. Each copy
//! can then be simplified for what its counter is, and the passes see what one
//! takes of the one before. Constants and weights, which every copy would make
//! alike, are made once, before the copies.
//!
//! A loop is unrolled if its bounds and its step are constants, and the copies
//! have at most [`LIMIT`] operations in all. The loops within a block are
//! unrolled first; one whose bounds depend on the counter around it can only be
//! once that is unrolled and its numbers computed, in a later round.

use std::collections::HashMap;

use anyhow::Result;

use super::copies::{Names, rename};
use super::{OptContext, Pass};
use crate::mlir::ast::{Attribute, Function, Module, Operation};
use crate::mlir::dialects::{runtime, wgpu};

/// The most operations the copies of one loop may have.
const LIMIT: usize = 20_000;

/// The pass.
pub struct Unroll;

impl Pass for Unroll {
    fn name(&self) -> &'static str {
        "unroll"
    }

    fn run(&self, module: &mut Module, context: &mut OptContext) -> Result<bool> {
        let mut done = Done::default();
        for function in module.callees.iter_mut().chain([&mut module.function]) {
            if !function.attributes.iter().any(|a| a.name == wgpu::TARGET.0) {
                unroll(function, &mut done);
            }
        }
        context.writeln(format_args!(
            "{} loops unrolled into {} copies, {} too large to be",
            done.loops, done.copies, done.large
        ));
        Ok(done.loops > 0)
    }
}

/// How much was unrolled.
#[derive(Default)]
struct Done {
    loops: usize,
    copies: u64,
    /// The loops left for their size.
    large: usize,
}

/// A function being unrolled.
struct Unroller<'a> {
    names: Names,
    /// The values of its `arith.constant` operations.
    constants: HashMap<String, i64>,
    /// For each result of an unrolled loop, the value to read instead.
    instead: HashMap<String, String>,
    done: &'a mut Done,
}

fn unroll(function: &mut Function, done: &mut Done) {
    let mut unroller = Unroller {
        names: Names::of(function),
        constants: HashMap::new(),
        instead: HashMap::new(),
        done,
    };
    unroller.block(&mut function.operations);
}

/// The value of an `arith.constant`, `N : index` or `N : i64`.
pub fn number(op: &Operation) -> Option<i64> {
    let value = op.attributes.iter().find(|a| a.name == "value")?;
    let (number, _) = value.value.as_deref()?.split_once(" : ")?;
    number.parse().ok().filter(|_| op.name == "arith.constant")
}

/// Whether `op` makes the same value wherever it is: it reads nothing.
fn invariant(op: &Operation) -> bool {
    op.operands.is_empty()
        && op.regions.is_empty()
        && [
            "arith.constant",
            runtime::CONSTANT.name,
            runtime::WEIGHT.name,
            runtime::NONE.name,
        ]
        .contains(&op.name.as_str())
}

impl Unroller<'_> {
    /// Unrolls the loops of a block and of those within it, in the order of the
    /// text, in which values are defined before they are read.
    fn block(&mut self, operations: &mut Vec<Operation>) {
        for mut op in std::mem::take(operations) {
            for operand in &mut op.operands {
                if let Some(value) = self.instead.get(operand) {
                    operand.clone_from(value);
                }
            }
            if let (Some(value), [result]) = (number(&op), op.results.as_slice()) {
                self.constants.insert(result.clone(), value);
            }
            for region in &mut op.regions {
                self.block(&mut region.operations);
            }
            match self.expand(&op) {
                Some(copies) => operations.extend(copies),
                None => operations.push(op),
            }
        }
    }

    /// The operations to put in place of `op`, if it is a loop to unroll,
    /// noting what its results are then called.
    fn expand(&mut self, op: &Operation) -> Option<Vec<Operation>> {
        let [region] = op.regions.as_slice() else {
            return None;
        };
        let [lower, upper, step, initial @ ..] = op.operands.as_slice() else {
            return None;
        };
        let [counter, carried @ ..] = region.arguments.as_slice() else {
            return None;
        };
        let (yielding, body) = region.operations.split_last()?;
        // A loop that does not fit is left for the lowering to report.
        let count = initial.len();
        let fits = op.name == "scf.for"
            && yielding.name == "scf.yield"
            && op.attributes.is_empty()
            && [carried.len(), op.results.len(), yielding.operands.len()] == [count; 3]
            && carried.iter().enumerate().all(|(k, argument)| {
                let spelled = Some(&argument.r#type);
                op.operand_types.get(3 + k) == spelled
                    && op.result_types.get(k) == spelled
                    && yielding.operand_types.get(k) == spelled
            });
        if !fits {
            return None;
        }
        let bound = |name: &String| self.constants.get(name).copied().map(i128::from);
        let (lower, upper, step) = (bound(lower)?, bound(upper)?, bound(step)?);
        if step <= 0 {
            return None;
        }
        let trips = u64::try_from(((upper - lower).max(0) + step - 1) / step).ok()?;
        let (once, each): (Vec<&Operation>, Vec<&Operation>) =
            body.iter().partition(|op| invariant(op));
        let reads_counter = yielding.operands.contains(&counter.id)
            || each
                .iter()
                .flat_map(|op| op.nested())
                .any(|op| op.operands.contains(&counter.id));
        // A copy of each operation, and of the counter's constant if it is read.
        let size =
            each.iter().map(|op| op.nested().len()).sum::<usize>() + usize::from(reads_counter);
        let all = usize::try_from(trips)
            .ok()
            .and_then(|n| n.checked_mul(size.max(1)));
        if all.is_none_or(|all| all > LIMIT) {
            self.done.large += 1;
            return None;
        }

        let mut copies: Vec<Operation> = once.into_iter().cloned().collect();
        let each: Vec<Operation> = each.into_iter().cloned().collect();
        let mut held = initial.to_vec();
        for trip in 0..trips {
            let mut to: HashMap<String, String> = carried
                .iter()
                .map(|argument| argument.id.clone())
                .zip(held)
                .collect();
            // `%x` in the third copy is `%x.2`.
            let of_trip = |names: &mut Names, value: &str| names.fresh(&format!("{value}.{trip}"));
            if reads_counter {
                let name = of_trip(&mut self.names, &counter.id);
                // Between the bounds, which are both `i64`.
                let value = i64::try_from(lower + i128::from(trip) * step).ok()?;
                copies.push(constant(&name, value));
                to.insert(counter.id.clone(), name);
            }
            for op in &each {
                op.definitions(&mut |value, _| {
                    to.insert(value.to_string(), of_trip(&mut self.names, value));
                });
            }
            let mut copy = each.clone();
            rename(&mut copy, &to);
            copies.extend(copy);
            held = yielding
                .operands
                .iter()
                .map(|value| to.get(value).unwrap_or(value).clone())
                .collect();
        }
        self.instead.extend(op.results.iter().cloned().zip(held));
        self.done.loops += 1;
        self.done.copies += trips;
        Some(copies)
    }
}

/// `%name = "arith.constant"() {value = N : index} : () -> index`
fn constant(name: &str, value: i64) -> Operation {
    Operation {
        results: vec![name.to_string()],
        name: "arith.constant".into(),
        operands: Vec::new(),
        attributes: vec![Attribute {
            name: "value".into(),
            value: Some(format!("{value} : index")),
        }],
        operand_types: Vec::new(),
        result_types: vec!["index".into()],
        regions: Vec::new(),
    }
}

#[cfg(test)]
mod tests;
