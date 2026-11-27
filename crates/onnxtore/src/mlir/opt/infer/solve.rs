//! Solving the constraints.
//!
//! Variables that are the same are joined first, with union-find, and share
//! one fact. Then every `is` adds what it says, and the rules run from a
//! worklist, as in AC-3: whenever a variable is better known, the rules that
//! read its value run again. A fact only ever grows, from unknown to partly
//! known to known, so the worklist empties.

use std::collections::VecDeque;

use anyhow::{Context, Result, bail};

use super::{ASPECTS, Constraint, Fact, Problem, Value, Var, View};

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

/// Adds `new` to `old`; returns whether `old` grew. Facts that disagree are an
/// error.
fn refine(old: &mut Fact, new: Fact) -> Result<bool> {
    // `None` if they disagree; `Some(None)` if `new` adds nothing.
    let merged = match (&*old, &new) {
        (Fact::Element(a), Fact::Element(b)) => (a == b).then_some(None),
        (Fact::Shape(a), Fact::Shape(b)) => merge(a, b).map(|m| m.map(Fact::Shape)),
        (Fact::Contents(a), Fact::Contents(b)) => merge(a, b).map(|m| m.map(Fact::Contents)),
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

/// The items of both lists: `None` if they differ in length or in an item
/// known to both, `Some(None)` if `new` adds nothing to `old`.
fn merge<T: Copy + PartialEq>(
    old: &[Option<T>],
    new: &[Option<T>],
) -> Option<Option<Vec<Option<T>>>> {
    if old.len() != new.len() {
        return None;
    }
    let mut grew = false;
    let merged = old
        .iter()
        .zip(new)
        .map(|(a, b)| match (a, b) {
            (Some(a), Some(b)) => (a == b).then_some(Some(*a)),
            (Some(a), None) => Some(Some(*a)),
            (None, Some(b)) => {
                grew = true;
                Some(Some(*b))
            }
            (None, None) => Some(None),
        })
        .collect::<Option<Vec<_>>>()?;
    Some(grew.then_some(merged))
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
