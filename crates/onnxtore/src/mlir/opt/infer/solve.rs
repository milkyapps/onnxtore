//! Solving the constraints.
//!
//! Variables that are the same are joined first, with union-find, and share
//! one fact. Then every `is` adds what it says, and the rules run from a
//! worklist, as in AC-3: whenever a variable is better known, the rules that
//! read its value run again. A fact only ever grows, from unknown to partly
//! known to known, so the worklist empties.
//!
//! The items of a shape and of a contents list merge through the lattices of
//! [`merge_dim`] and [`merge_scalar`]: a known number refines a symbolic
//! expression, but two different expressions give up and make that slot
//! unknown instead of erroring — a slot holds a wrong expression never,
//! and a give-up requeues a slot's readers only while its inputs keep
//! getting weaker, so the worklist still drains.

use std::collections::VecDeque;

use anyhow::{Context, Result, bail};

use super::dim::Dim;
use super::{ASPECTS, Constraint, Fact, Problem, Scalar, Value, Var, View};

/// What is known of every variable.
pub struct Solution {
    /// The variable each one was joined with and shares its fact with.
    root: Vec<usize>,
    /// By root.
    facts: Vec<Option<Fact>>,
}

impl Solution {
    pub fn fact(&self, var: Var) -> Option<&Fact> {
        self.facts[self.root[var.index()]].as_ref()
    }

    /// What is known of `value`.
    pub fn view(&self, value: Value) -> View<'_> {
        let [element, shape, contents] = ASPECTS.map(|aspect| self.fact(Var { value, aspect }));
        View {
            element: match element {
                Some(Fact::Element(element)) => Some(element.as_str()),
                _ => None,
            },
            shape: match shape {
                Some(Fact::Shape(dims)) => Some(dims.as_slice()),
                _ => None,
            },
            contents: match contents {
                Some(Fact::Contents(items)) => Some(items.as_slice()),
                _ => None,
            },
        }
    }

    /// How many variables are known at all.
    pub fn known(&self) -> usize {
        (0..self.root.len())
            .filter(|var| self.facts[self.root[*var]].is_some())
            .count()
    }

    /// Adds `fact` to what is known of `var`; returns whether that grew.
    fn learn(&mut self, var: Var, fact: Fact) -> Result<bool> {
        let slot = &mut self.facts[self.root[var.index()]];
        match slot {
            None => {
                *slot = Some(fact);
                Ok(true)
            }
            Some(old) => refine(old, fact),
        }
    }
}

/// Adds `new` to `old`; returns whether `old` grew. Two known numbers that
/// disagree are an error; a symbolic item that disagrees is resolved by the
/// lattices of [`merge_dim`] and [`merge_scalar`], not an error.
fn refine(old: &mut Fact, new: Fact) -> Result<bool> {
    // `None` if they disagree; `Some(None)` if `new` adds nothing.
    let merged = match (&*old, &new) {
        (Fact::Element(a), Fact::Element(b)) => (a == b).then_some(None),
        (Fact::Shape(a), Fact::Shape(b)) => merge(a, b, merge_dim).map(|m| m.map(Fact::Shape)),
        (Fact::Contents(a), Fact::Contents(b)) => {
            merge(a, b, merge_scalar).map(|m| m.map(Fact::Contents))
        }
        _ => None,
    };
    let Some(merged) = merged else {
        bail!("known as {old}, but also as {new}");
    };
    Ok(match merged {
        Some(grown) => {
            *old = grown;
            true
        }
        None => false,
    })
}

/// The items of both lists: `None` if they differ in length, or if `item`
/// calls two items a contradiction; `Some(None)` if the merged list is the
/// old one, item for item — every item held its value, so nothing grew *or*
/// gave up; `Some(Some(merged))` if some slot changed, to a new value or to
/// unknown. `Clone` rather than `Copy`: a shape item can hold a dimension
/// expression.
fn merge<T: Clone + PartialEq>(
    old: &[Option<T>],
    new: &[Option<T>],
    mut item: impl FnMut(&T, &T) -> Option<Option<T>>,
) -> Option<Option<Vec<Option<T>>>> {
    if old.len() != new.len() {
        return None;
    }
    let merged = old
        .iter()
        .zip(new)
        .map(|(a, b)| match (a, b) {
            (Some(a), Some(b)) => Some(item(a, b)?),
            (Some(a), None) => Some(Some(a.clone())),
            (None, Some(b)) => Some(Some(b.clone())),
            (None, None) => Some(None),
        })
        .collect::<Option<Vec<_>>>()?;
    Some((merged != *old).then_some(merged))
}

/// The lattice for one dimension. Outer `None` is a contradiction (an error);
/// `Some(None)` is "this slot becomes unknown"; `Some(Some(d))` is "the slot
/// holds `d`" — whether it grew, stayed or gave up is decided by comparing
/// the merged list with the old one ([`merge`]), so a value kept is not a
/// change and nothing that reads the slot is requeued.
///
/// The lattice is a deliberate weakening of the old equality, in one
/// direction only: a known number refines a symbolic expression, but two
/// different symbolic expressions make the slot *unknown* rather than
/// erroring or keeping one of them. Keeping one was unsound, not merely
/// incomplete: the surviving expression is exactly what `View::shape` hands
/// to the rules, which derive new facts from it and the pass writes them —
/// an output `dim_param` named `seq` constrained equal to an argument's
/// `batch` would leave `seq` in the slot and `reshape` would happily build
/// `8 * seq` from it, a dimension that is false whenever the axis is really
/// `batch`. Giving up states no wrong dimension, and it also removes the
/// source-order dependence that keeping had: there is no surviving symbol to
/// depend on, the slot is unknown once both names have arrived, and every
/// `is` fact is seeded before any rule runs, so a disagreement between two
/// declared names is unknown before anything is derived from it. Joining
/// symbols is future work (see the "Join the symbols" item in the pass
/// docs); the weakening is chosen to avoid new false errors on real models,
/// whose exporters name the same dimension differently all the time.
///
/// A known number refines a symbolic expression — but a slot that already
/// holds a number keeps it as its value, which is no change: answering the
/// old value back as "grew" would requeue the rules that read the slot,
/// which would re-derive the same expression, which would "grow" again,
/// forever. So a slot moves `None → expression → Const`, and an expression
/// pair demotes the slot to `None` once. A demotion is a real change and
/// requeues the slot's readers exactly once: a rule rerun reads a *less*
/// known input than before, so it can re-learn at most what its remaining
/// inputs still prove, and two expressions that already disagreed cannot
/// arrive afresh. Each slot changes a bounded number of times and the AC-3
/// worklist drains.
///
/// A `Const` refining a `Poly` does not substitute that symbol inside *other*
/// facts: two facts that share a symbol can end up with a number in one slot
/// and the expression in another. (Two different numbers in the *same* slot
/// are still the error they always were.)
fn merge_dim(old: &Dim, new: &Dim) -> Option<Option<Dim>> {
    match (old, new) {
        (a, b) if a == b => Some(Some(new.clone())),
        (Dim::Const(_), Dim::Const(_)) => None,
        (Dim::Poly { .. }, known @ Dim::Const(_)) => Some(Some(known.clone())),
        (Dim::Const(_), Dim::Poly { .. }) => Some(Some(old.clone())),
        (Dim::Poly { .. }, Dim::Poly { .. }) => Some(None),
    }
}

/// The same lattice for one contents item. Two unequal `Int`s stay the error
/// they have always been, and floats are unchanged: unequal floats contradict.
/// `Int` is a known number and refines a `Symbolic` expression; a slot that
/// is already `Int` holds it, no change; two different expressions give the
/// slot up, for the same soundness and termination reasons as [`merge_dim`]:
/// contents feed `arith` and the folded constants, so a surviving wrong
/// expression would be a wrong value, not just a missed one.
fn merge_scalar(old: &Scalar, new: &Scalar) -> Option<Option<Scalar>> {
    match (old, new) {
        (a, b) if a == b => Some(Some(new.clone())),
        (Scalar::Symbolic(..), known @ Scalar::Int(_)) => Some(Some(known.clone())),
        (Scalar::Int(..), Scalar::Symbolic(..)) => Some(Some(old.clone())),
        (Scalar::Symbolic(..), Scalar::Symbolic(..)) => Some(None),
        _ => None,
    }
}

/// Everything that follows from the constraints.
pub fn solve(problem: &Problem) -> Result<Solution> {
    let count = problem.variables();
    let mut parent: Vec<usize> = (0..count).collect();
    fn find(parent: &mut [usize], mut var: usize) -> usize {
        while parent[var] != var {
            parent[var] = parent[parent[var]];
            var = parent[var];
        }
        var
    }
    for entry in &problem.entries {
        if let Constraint::Same(a, b) = &entry.constraint {
            let (a, b) = (find(&mut parent, a.index()), find(&mut parent, b.index()));
            parent[a.max(b)] = a.min(b);
        }
    }
    let root = (0..count).map(|var| find(&mut parent, var)).collect();
    let mut solution = Solution {
        root,
        facts: vec![None; count],
    };

    let at =
        |line: usize, constraint: &Constraint| format!("line {line}: {}", problem.show(constraint));
    for entry in &problem.entries {
        if let Constraint::Is(var, fact) = &entry.constraint {
            solution
                .learn(*var, fact.clone())
                .with_context(|| at(entry.line, &entry.constraint))?;
        }
    }

    let rules: Vec<_> = problem
        .entries
        .iter()
        .filter(|entry| matches!(entry.constraint, Constraint::Rule { .. }))
        .collect();
    // The rules to run again when a variable grows, by root.
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); count];
    for (index, entry) in rules.iter().enumerate() {
        let Constraint::Rule { inputs, .. } = &entry.constraint else {
            continue;
        };
        for value in inputs {
            for aspect in ASPECTS {
                let root = solution.root[Var {
                    value: *value,
                    aspect,
                }
                .index()];
                if readers[root].last() != Some(&index) {
                    readers[root].push(index);
                }
            }
        }
    }
    let mut queue: VecDeque<usize> = (0..rules.len()).collect();
    let mut queued = vec![true; rules.len()];
    while let Some(index) = queue.pop_front() {
        queued[index] = false;
        let entry = rules[index];
        let Constraint::Rule {
            rule,
            inputs,
            output,
        } = &entry.constraint
        else {
            continue;
        };
        let views: Vec<View> = inputs.iter().map(|v| solution.view(*v)).collect();
        let Some(fact) = rule.apply(&views) else {
            continue;
        };
        let grew = solution
            .learn(*output, fact)
            .with_context(|| at(entry.line, &entry.constraint))?;
        if grew {
            for reader in &readers[solution.root[output.index()]] {
                if !queued[*reader] {
                    queued[*reader] = true;
                    queue.push_back(*reader);
                }
            }
        }
    }
    Ok(solution)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;

    /// A symbolic dimension. Module text cannot hold a symbol yet, so the
    /// lattice is driven on `Dim` and `Scalar` values directly.
    fn symbol(name: &str) -> Dim {
        Dim::sym(Rc::from(name))
    }

    /// A symbolic contents item.
    fn symbolic(name: &str) -> Scalar {
        Scalar::Symbolic(symbol(name))
    }

    /// Equal items hold their value, in either form; two different numbers
    /// contradict; a number refines an expression, and a slot that already
    /// holds the number holds it; two different expressions give the slot up.
    #[test]
    fn dimension_lattice() {
        assert_eq!(
            merge_dim(&Dim::from(4), &Dim::from(4)),
            Some(Some(Dim::from(4)))
        );
        let batch = symbol("batch");
        assert_eq!(merge_dim(&batch, &batch), Some(Some(batch.clone())));
        assert_eq!(merge_dim(&batch, &Dim::from(4)), Some(Some(Dim::from(4))));
        assert_eq!(merge_dim(&Dim::from(4), &batch), Some(Some(Dim::from(4))));
        assert_eq!(merge_dim(&batch, &symbol("seq")), Some(None));
        assert_eq!(
            merge_dim(&batch, &batch.add(&Dim::from(1)).unwrap()),
            Some(None)
        );
        assert_eq!(merge_dim(&Dim::from(4), &Dim::from(5)), None);
    }

    /// The same for contents: `Int` refines `Symbolic`, unequal `Symbolic`s
    /// give the slot up, and unequal `Int`s and unequal `Float`s stay the
    /// errors they have always been.
    #[test]
    fn contents_lattice() {
        let batch = symbolic("batch");
        assert_eq!(merge_scalar(&batch, &batch), Some(Some(batch.clone())));
        assert_eq!(
            merge_scalar(&batch, &Scalar::Int(4)),
            Some(Some(Scalar::Int(4)))
        );
        assert_eq!(
            merge_scalar(&Scalar::Int(4), &batch),
            Some(Some(Scalar::Int(4)))
        );
        assert_eq!(merge_scalar(&batch, &symbolic("seq")), Some(None));
        assert_eq!(merge_scalar(&Scalar::Int(4), &Scalar::Int(5)), None);
        assert_eq!(merge_scalar(&Scalar::Float(1.0), &Scalar::Float(2.0)), None);
        assert_eq!(
            merge_scalar(&Scalar::Float(1.0), &Scalar::Float(1.0)),
            Some(Some(Scalar::Float(1.0)))
        );
    }

    /// A slot going `None → expression → number` grows at each step, and the
    /// expression arriving after the number is refused without growth — the
    /// direction a slot may move, which is what makes the worklist drain.
    #[test]
    fn a_slot_grows_from_unknown_to_expression_to_number() {
        let mut old = Fact::Shape(vec![None, Some(Dim::from(16))]);
        assert!(
            refine(
                &mut old,
                Fact::Shape(vec![Some(symbol("batch")), Some(Dim::from(16))]),
            )
            .unwrap()
        );
        assert!(
            refine(
                &mut old,
                Fact::Shape(vec![Some(Dim::from(4)), Some(Dim::from(16))]),
            )
            .unwrap()
        );
        assert_eq!(
            old,
            Fact::Shape(vec![Some(Dim::from(4)), Some(Dim::from(16))])
        );
        assert!(
            !refine(
                &mut old,
                Fact::Shape(vec![Some(symbol("batch")), Some(Dim::from(16))]),
            )
            .unwrap()
        );
    }

    /// Two different expressions in one slot give the slot up: no error and
    /// no surviving symbol — neither `batch` nor `seq` is claimed, because
    /// either could be the false one, and which one stood would depend on
    /// arrival order.
    #[test]
    fn two_expressions_make_the_slot_unknown() {
        let batch = symbol("batch");
        let mut old = Fact::Shape(vec![Some(batch.clone())]);
        assert!(refine(&mut old, Fact::Shape(vec![Some(symbol("seq"))])).unwrap());
        assert_eq!(old, Fact::Shape(vec![None]));
    }

    /// Two different numbers in one slot are still the error `facts_that_disagree_are_an_error`
    /// shows at pass level.
    #[test]
    fn two_numbers_still_error() {
        let mut old = Fact::Shape(vec![Some(Dim::from(3))]);
        assert!(refine(&mut old, Fact::Shape(vec![Some(Dim::from(2))])).is_err());
        let mut old = Fact::Contents(vec![Some(Scalar::Int(3))]);
        assert!(refine(&mut old, Fact::Contents(vec![Some(Scalar::Int(2))])).is_err());
    }
}
