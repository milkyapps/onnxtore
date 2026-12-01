//! What the [facts](crate::mlir::opt::facts) about a function's values take out
//! of what its [rules](super) ask for. A term of a matrix product that is zero
//! adds nothing to it, so that neither side is read for it; what a softmax gives
//! no weight is read for none of the others.
//!
//! ```mlir
//! %p = "runtime.softmax"(%a) {axis = -1}   // zero after each position
//! %r = "runtime.matmul"(%p, %v)            // of which the second row is needed
//!         ──►  of %p and %v, the first two positions
//! ```
//!
//! Unlike what the rules alone say, this holds only as long as the values that
//! are zero or the lowest stay so: changing an element left out may change what
//! is computed if it changes what is known of it.

use std::collections::{BTreeSet, HashMap};

use super::{Along, Demand, wrap};
use crate::mlir::ast::Operation;
use crate::mlir::dialects::runtime;
use crate::mlir::opt::facts::{Fact, Facts};
use crate::mlir::opt::infer::read_type;

/// Takes out of `found`, what the rules say `op` reads of its operands to make
/// `demanded` of its results, what the facts `known` of the values show it need
/// not.
pub fn leave_out(
    op: &Operation,
    demanded: &[Demand],
    found: &mut [Demand],
    known: &HashMap<&str, Facts>,
) {
    if op.name == runtime::MATMUL.name {
        product(op, found, known);
    } else if op.name == runtime::SOFTMAX.name {
        softmax(op, demanded, found, known);
    }
}

/// The number of dimensions of operand `operand`.
fn rank(op: &Operation, operand: usize) -> Option<usize> {
    Some(read_type(op.operand_types.get(operand)?).1?.len())
}

/// A set for each of `rank` dimensions of what `demand` names, if it names any.
fn sets(demand: &Demand, rank: usize) -> Option<Vec<Along>> {
    match demand {
        Demand::Nothing => None,
        Demand::All => Some(vec![Along::All; rank]),
        Demand::Box(sets) => (sets.len() == rank).then(|| sets.clone()),
    }
}

/// The indices of `set` that are in `kept`.
fn within(set: &Along, kept: BTreeSet<i64>) -> Along {
    Along::These(match set {
        Along::All => kept,
        Along::These(these) => these.intersection(&kept).copied().collect(),
    })
}

/// A `matmul` of two matrices, or of batches of them.
fn product(op: &Operation, found: &mut [Demand], known: &HashMap<&str, Facts>) {
    let reduced = || {
        let (left, right) = (rank(op, 0)?, rank(op, 1)?);
        if left < 2 || right < 2 {
            return None;
        }
        // The dimension the two sides share, in each.
        let along = [left - 1, right - 2];
        let mut sides = [sets(found.first()?, left)?, sets(found.get(1)?, right)?];
        // The terms along it that are not zero on one side, nor on the other.
        let kept = (0..2)
            .filter_map(|side| {
                let facts = known.get(op.operands.get(side)?.as_str())?;
                let rank = sides[side].len();
                facts.indices_without(rank, along[side], &sides[side], Fact::Zero)
            })
            .reduce(|a, b| a.intersection(&b).copied().collect())?;
        // A product of no terms at all would still have a shape to give.
        if kept.is_empty() {
            return None;
        }
        for (side, &d) in sides.iter_mut().zip(&along) {
            side[d] = within(&side[d], kept.clone());
        }
        Some(sides.map(Demand::within))
    };
    if let Some([left, right]) = reduced() {
        found[0] = left;
        found[1] = right;
    }
}

/// A `softmax`, whose input is read along its axis at the elements weighed, and
/// at those the result is needed at.
fn softmax(
    op: &Operation,
    demanded: &[Demand],
    found: &mut [Demand],
    known: &HashMap<&str, Facts>,
) {
    let reduced = || {
        let rank = rank(op, 0)?;
        let axis = op.attributes.iter().find(|a| a.name == "axis")?;
        let axis = axis.value.as_deref()?.strip_suffix(" : i64")?;
        let axis = wrap(axis.parse().ok()?, rank)?;
        let mut input = sets(found.first()?, rank)?;
        let result = sets(demanded.first()?, rank)?;
        let Along::These(wanted) = &result[axis] else {
            return None;
        };
        let facts = known.get(op.results.first()?.as_str())?;
        let mut kept = facts.indices_without(rank, axis, &input, Fact::Zero)?;
        kept.extend(wanted);
        input[axis] = Along::These(kept);
        Some(Demand::within(input))
    };
    if let Some(input) = reduced() {
        found[0] = input;
    }
}
