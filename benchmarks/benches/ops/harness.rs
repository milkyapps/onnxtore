//! Prepares every selected scenario in every selected library, checks its
//! results against the runtime's, and hands it to micromeasure.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;

use micromeasure::{BenchContext, BenchmarkRunner, Throughput, benchmark_filter_from_env};

use crate::backends::{Backend, OURS, Prepared, Result};
use crate::data::Data;
use crate::scenario::{Scenario, Work};

/// How far a floating point result may be from the runtime's, relative to the
/// largest value of that result.
const TOLERANCE: f64 = 2e-3;

/// What became of a scenario in one library.
#[derive(Clone)]
pub enum Status {
    /// Measured, with the runtime's results.
    Agrees,
    /// Measured, but its results differ from the runtime's, so its time is not
    /// compared.
    Differs(String),
    /// Not measured.
    Skipped(String),
}

pub struct Entry {
    pub op: &'static str,
    pub scenario: String,
    pub backend: &'static str,
    /// The name micromeasure knows the measurement by.
    pub benchmark: String,
    pub status: Status,
}

/// Runs the operation that many times.
struct Context(Rc<dyn Fn(usize)>);

impl BenchContext for Context {
    fn prepare(_chunk_size: usize) -> Self {
        unreachable!("every case is given a factory")
    }
}

fn drive(context: &mut Context, chunk_size: usize, _chunk_number: usize) {
    (context.0)(chunk_size);
}

fn throughput(work: Work) -> Throughput {
    match work {
        Work::Elements(n) => Throughput::per_operation(n, "elem"),
        Work::Macs(n) => Throughput::per_operation(n, "MAC"),
        Work::Bytes(n) => Throughput::bytes(n),
        Work::Call => Throughput::ops(),
    }
}

/// The libraries named in `BENCH_BACKENDS`, or all of them.
fn wanted(backends: &[Box<dyn Backend>]) -> Vec<&'static str> {
    let all: Vec<&'static str> = backends.iter().map(|b| b.name()).collect();
    let Ok(list) = std::env::var("BENCH_BACKENDS") else {
        return all;
    };
    let list: Vec<&str> = list.split(',').map(str::trim).collect();
    for name in &list {
        assert!(all.contains(name), "no backend {name}; there are {all:?}");
    }
    all.into_iter().filter(|name| list.contains(name)).collect()
}

/// Turns a panic into the reason a library skips a scenario.
fn guarded<T>(run: impl FnOnce() -> Result<T>) -> Result<T> {
    catch_unwind(AssertUnwindSafe(run)).unwrap_or_else(|panic| {
        let message = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap_or("no message");
        Err(format!(
            "panicked: {}",
            message.lines().next().unwrap_or_default()
        ))
    })
}

/// Whether two libraries computed the same.
fn compare(expected: &[Data], found: &[Data]) -> Result<()> {
    if expected.len() != found.len() {
        return Err(format!(
            "{} results instead of {}",
            found.len(),
            expected.len()
        ));
    }
    for (expected, found) in expected.iter().zip(found) {
        // Dimensions of one do not move any element.
        let shape = |d: &Data| {
            d.dims
                .iter()
                .copied()
                .filter(|d| *d != 1)
                .collect::<Vec<_>>()
        };
        if shape(expected) != shape(found) {
            return Err(format!(
                "shape {:?} instead of {:?}",
                found.dims, expected.dims
            ));
        }
        let (a, b) = (expected.numbers()?, found.numbers()?);
        let scale = a
            .iter()
            .filter(|v| v.is_finite())
            .fold(1.0f64, |m, v| m.max(v.abs()));
        // The lowest `f32` fills attention masks, and would hide any error.
        let allowed = TOLERANCE * if scale > 1e30 { 1.0 } else { scale };
        for (i, (a, b)) in a.iter().zip(&b).enumerate() {
            let same = a == b || (a.is_nan() && b.is_nan()) || (a - b).abs() <= allowed;
            if !same {
                return Err(format!("element {i} is {b} instead of {a}"));
            }
        }
    }
    Ok(())
}

/// Registers, and so runs, everything the filter and `BENCH_BACKENDS` select.
pub fn run(
    runner: &BenchmarkRunner,
    scenarios: &[Scenario],
    backends: &[Box<dyn Backend>],
) -> Vec<Entry> {
    let filter = benchmark_filter_from_env();
    let wanted = wanted(backends);
    let mut entries = Vec::new();

    for scenario in scenarios {
        let op = scenario.op.name();
        // As micromeasure matches names, so that nothing else is prepared.
        let selected: Vec<(&Box<dyn Backend>, String)> = backends
            .iter()
            .filter(|b| wanted.contains(&b.name()))
            .map(|b| (b, format!("{} [{}]", scenario.id(), b.name())))
            .filter(|(_, name)| {
                filter
                    .as_deref()
                    .is_none_or(|f| f == "all" || name.contains(f) || op.contains(f))
            })
            .collect();
        if selected.is_empty() {
            continue;
        }

        let inputs = scenario.inputs();
        // The reference, even when the runtime itself is not measured. It is the
        // first backend.
        let reference = &backends[0];
        assert_eq!(reference.name(), OURS);
        let expected = reference
            .prepare(scenario, &inputs, &[])
            .and_then(|prepared| (prepared.output)())
            .unwrap_or_else(|error| panic!("{}: {error}", scenario.id()));

        for (backend, name) in selected {
            let prepared = guarded(|| {
                let prepared: Prepared = backend.prepare(scenario, &inputs, &expected)?;
                let found = (prepared.output)()?;
                Ok((prepared, found))
            });
            let status = match prepared {
                Err(reason) => Status::Skipped(reason),
                Ok((prepared, found)) => {
                    let status = if expected.is_empty() {
                        Status::Agrees
                    } else {
                        compare(&expected, &found).map_or_else(Status::Differs, |()| Status::Agrees)
                    };
                    let factory = || Context(prepared.call.clone());
                    runner.group::<Context>(op, |group| {
                        group
                            .throughput(throughput(scenario.work))
                            .factory(&factory)
                            .bench(&name, drive);
                    });
                    status
                }
            };
            entries.push(Entry {
                op,
                scenario: scenario.name.clone(),
                backend: backend.name(),
                benchmark: name,
                status,
            });
        }
    }
    entries
}
