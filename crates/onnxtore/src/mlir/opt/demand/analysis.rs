//! What a function needs of every value it computes, going back from what it
//! returns and what it passes on in calls, one operation at a time with the
//! [rules](super), and the pass reporting it.
//!
//! Of a function declaring its values finite, the [facts](facts) about them
//! take out the terms of matrix products that are zero, and what a softmax
//! gives no weight.
//!
//! The report says which results are needed in part or not at all, and how many
//! of the multiplications of the matrix products are needed, those of needed
//! elements and terms that are not zero: what a pass could save by computing no
//! more. And how many of those of a function declaring its values finite make
//! [parts made before](reuse), which a pass could save by computing them once.
//! Operations with regions, and calls, need all that they read. A size no type
//! tells, such as that of a batch, counts as one.

use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::Result;

use super::{Along, Demand, hidden, operands};
use crate::mlir::ast::{Function, Module, Operation};
use crate::mlir::dialects::{runtime, wgpu};
use crate::mlir::opt::facts::{self, Fact, Facts};
use crate::mlir::opt::infer::{Literal, Scalar, read_type};
use crate::mlir::opt::{OptContext, Pass, reuse};

/// How many kinds of results the report lists without being asked for more.
const LISTED: usize = 20;

/// What `op` reads of its operands to make `demanded` of its results, given the
/// facts `known` of the values.
pub(in crate::mlir::opt) fn reads(
    op: &Operation,
    demanded: &[Demand],
    values: &dyn Fn(&str) -> Option<Vec<i64>>,
    known: &HashMap<&str, Facts>,
) -> Vec<Demand> {
    let mut found = operands(op, demanded, values);
    hidden::leave_out(op, demanded, &mut found, known);
    found
}

/// What is needed of each result of `op`, given what is `needed` of values.
fn of_results(op: &Operation, needed: &HashMap<&str, Demand>) -> Vec<Demand> {
    op.results
        .iter()
        .map(|r| needed.get(r.as_str()).cloned().unwrap_or(Demand::Nothing))
        .collect()
}

/// What is needed of each value of `function` that something needs, given the
/// facts `known` of them.
pub fn analyze<'a>(
    function: &'a Function,
    known: &HashMap<&str, Facts>,
) -> HashMap<&'a str, Demand> {
    let constants = constants(function);
    let values = |name: &str| constants.get(name).cloned();
    let mut needed: HashMap<&str, Demand> = HashMap::new();
    // Every value is read after the operation defining it, so going back, all
    // its readers come first.
    for op in function.operations.iter().rev() {
        // What a call or a return passes on leaves the function's hands, and
        // what a region reads is not followed.
        let opaque = !op.regions.is_empty() || op.results.is_empty() || op.name == "func.call";
        if opaque {
            for inner in op.nested() {
                for operand in &inner.operands {
                    needed.insert(operand, Demand::All);
                }
            }
            continue;
        }
        let found = reads(op, &of_results(op, &needed), &values, known);
        for (operand, demand) in op.operands.iter().zip(&found) {
            needed
                .entry(operand)
                .or_insert(Demand::Nothing)
                .join(demand);
        }
    }
    needed
}

/// The elements of the integer constants small enough to be followed.
pub(in crate::mlir::opt) fn constants(function: &Function) -> HashMap<&str, Vec<i64>> {
    function
        .operations
        .iter()
        .filter(|op| op.name == runtime::CONSTANT.name)
        .filter_map(|op| {
            let value = op.attributes.iter().find(|a| a.name == "value")?;
            let literal = Literal::read(value.value.as_deref()?)?;
            let integers = literal
                .contents?
                .into_iter()
                .map(|element| match element {
                    Some(Scalar::Int(value)) => Some(value),
                    _ => None,
                })
                .collect::<Option<_>>()?;
            Some((op.results.first()?.as_str(), integers))
        })
        .collect()
}

/// How many elements a tensor of `r#type` has, and how many of them `demand`
/// names, counting a size not known as one.
fn count(r#type: &str, demand: &Demand) -> (u64, u64) {
    let dims = read_type(r#type).1.unwrap_or_default();
    let sizes: Vec<u64> = dims
        .iter()
        .map(|d| d.and_then(|d| u64::try_from(d).ok()).unwrap_or(1))
        .collect();
    let all: u64 = sizes.iter().product();
    let named = match demand {
        Demand::Nothing => 0,
        Demand::All => all,
        Demand::Box(sets) => sets
            .iter()
            .zip(&dims)
            .zip(&sizes)
            .map(|((set, known), &size)| match (set, known) {
                (Along::These(these), Some(_)) => size.min(these.len() as u64),
                _ => size,
            })
            .product(),
    };
    (all, named)
}

/// How many of the `each` terms of a matrix product are needed, given what is
/// read of its left side.
fn terms(left: Option<&Demand>, each: u64) -> u64 {
    let Some(Demand::Box(sets)) = left else {
        return each;
    };
    match sets.last() {
        Some(Along::These(these)) => each.min(these.len() as u64),
        _ => each,
    }
}

/// The multiplications `op` makes for each element of its result, if it is a
/// matrix product.
fn per_element(op: &Operation) -> Option<u64> {
    if op.name == runtime::MATMUL.name {
        // The dimension the two sides share.
        let dims = read_type(op.operand_types.first()?).1?;
        return u64::try_from((*dims.last()?)?).ok();
    }
    if op.name != runtime::MATMUL_NBITS.name {
        return None;
    }
    let inner = op.attributes.iter().find(|a| a.name == "K")?;
    inner.value.as_deref()?.strip_suffix(" : i64")?.parse().ok()
}

/// A set of indices, as the report writes it.
fn written(set: &Along) -> String {
    let Along::These(these) = set else {
        return "all".into();
    };
    let (Some(first), Some(last)) = (these.first(), these.last()) else {
        return "{}".into();
    };
    match these.len() {
        1..=4 => {
            let list: Vec<String> = these.iter().map(i64::to_string).collect();
            format!("{{{}}}", list.join(", "))
        }
        n if i64::try_from(n).is_ok_and(|n| n == last - first + 1) => format!("{first}..={last}"),
        n => format!("{n} from {first} to {last}"),
    }
}

/// What the results of a module's operations come to.
#[derive(Default)]
struct Found {
    results: usize,
    unneeded: usize,
    partial: usize,
    multiplications: u64,
    needed_multiplications: u64,
    /// Of the needed ones of the functions numbered, those making parts made
    /// before; `None` if none are.
    repeated_multiplications: Option<u64>,
    /// For each operation, type and share of it needed, of the results needed
    /// in part or not at all: how many, and the elements nothing needs.
    kinds: BTreeMap<(String, String, u64, u64), (usize, u64)>,
    /// For each operation, type and number of facts kept that are zero, of the
    /// results with elements known to be: how many.
    zeros: BTreeMap<(String, String, usize, usize), usize>,
}

/// Counts the results of `function` that have elements known to be zero,
/// constants aside.
fn zeros(
    function: &Function,
    known: &HashMap<&str, Facts>,
    found: &mut BTreeMap<(String, String, usize, usize), usize>,
) {
    for op in &function.operations {
        if op.name == runtime::CONSTANT.name {
            continue;
        }
        for (result, r#type) in op.results.iter().zip(&op.result_types) {
            let Some(facts) = known.get(result.as_str()) else {
                continue;
            };
            let (zero, kept) = facts.count(Fact::Zero);
            if zero > 0 {
                let kind = (op.name.clone(), r#type.clone(), zero, kept);
                *found.entry(kind).or_default() += 1;
            }
        }
    }
}

/// The pass: it changes nothing.
pub struct Report;

impl Pass for Report {
    fn name(&self) -> &'static str {
        "demand"
    }

    fn run(&self, module: &mut Module, context: &mut OptContext) -> Result<bool> {
        let mut found = Found::default();
        for function in module.functions() {
            if function.attributes.iter().any(|a| a.name == wgpu::TARGET.0) {
                continue;
            }
            let declared = runtime::ASSUME_FINITE;
            let finite = function.attributes.iter().any(|a| a.name == declared);
            if finite {
                context.writeln(format_args!("@{}: values assumed finite", function.name));
            }
            let known = facts::analyze(function);
            zeros(function, &known, &mut found.zeros);
            let needed = analyze(function, &known);
            let constants = constants(function);
            let values = |name: &str| constants.get(name).cloned();
            // Numbering costs too much to be done for a report of every
            // function.
            let numbers = if finite {
                found.repeated_multiplications.get_or_insert(0);
                reuse::analyze(function)
            } else {
                HashMap::new()
            };
            // The numbers of the parts the matrix products have made so far.
            let mut made = HashSet::new();
            for op in &function.operations {
                if !op.regions.is_empty() || op.name == "func.call" {
                    continue;
                }
                for (result, r#type) in op.results.iter().zip(&op.result_types) {
                    let demand = needed.get(result.as_str()).unwrap_or(&Demand::Nothing);
                    let (all, named) = count(r#type, demand);
                    found.results += 1;
                    if let Some(each) = per_element(op) {
                        let read = reads(op, &of_results(op, &needed), &values, &known);
                        found.multiplications += all * each;
                        let needed = named * terms(read.first(), each);
                        found.needed_multiplications += needed;
                        if let Some(value) = numbers.get(result.as_str()) {
                            let (mut parts, mut again) = (0_u64, 0_u64);
                            for (_, number) in value.parts() {
                                parts += 1;
                                again += u64::from(!made.insert(number));
                            }
                            let repeated = (needed * again).checked_div(parts);
                            *found.repeated_multiplications.get_or_insert(0) +=
                                repeated.unwrap_or(0);
                        }
                    }
                    if *demand == Demand::All || (all == named && *demand != Demand::Nothing) {
                        continue;
                    }
                    match demand {
                        Demand::Nothing => found.unneeded += 1,
                        _ => found.partial += 1,
                    }
                    let kind = (op.name.clone(), r#type.clone(), named, all);
                    let entry = found.kinds.entry(kind).or_default();
                    entry.0 += 1;
                    entry.1 += all - named;
                    if context.debug() {
                        let of = match demand {
                            Demand::Box(sets) => {
                                let sets: Vec<String> = sets.iter().map(written).collect();
                                format!("[{}]", sets.join(", "))
                            }
                            _ => "nothing".into(),
                        };
                        context.writeln(format_args!(
                            "@{} {result} = {}: {of} of {type}",
                            function.name, op.name
                        ));
                    }
                }
            }
        }
        context.writeln(format_args!(
            "{} results: {} needed in part, {} not at all",
            found.results, found.partial, found.unneeded
        ));
        context.writeln(format_args!(
            "matrix products: {} of {} multiplications are needed",
            found.needed_multiplications, found.multiplications
        ));
        if let Some(repeated) = found.repeated_multiplications {
            context.writeln(format_args!(
                "of those needed, {repeated} make what was made before"
            ));
        }
        for ((name, r#type, zero, kept), times) in &found.zeros {
            context.writeln(format_args!(
                "{times} x {name} {type}: zero by {zero} of its {kept} facts"
            ));
        }
        // Those saving the most first.
        let mut kinds: Vec<_> = found.kinds.into_iter().collect();
        kinds.sort_by(|a, b| b.1.1.cmp(&a.1.1).then_with(|| a.0.cmp(&b.0)));
        let listed = if context.debug() { kinds.len() } else { LISTED };
        for ((name, r#type, named, all), (times, _)) in kinds.iter().take(listed) {
            context.writeln(format_args!(
                "{times} x {name} {type}: {named} of {all} elements needed"
            ));
        }
        if kinds.len() > listed {
            context.writeln(format_args!("and {} kinds more", kinds.len() - listed));
        }
        Ok(false)
    }
}
