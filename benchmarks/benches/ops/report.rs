//! The comparison: a table per operation, and a summary of how the runtime fares
//! against each library.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;

use micromeasure::BenchmarkReport;

use crate::backends::OURS;
use crate::harness::{Entry, Status};

fn duration(nanoseconds: f64) -> String {
    match nanoseconds {
        n if n < 1e3 => format!("{n:.1} ns"),
        n if n < 1e6 => format!("{:.2} µs", n / 1e3),
        n if n < 1e9 => format!("{:.2} ms", n / 1e6),
        n => format!("{:.2} s", n / 1e9),
    }
}

/// How the runtime's time compares with another's.
fn verdict(ours: f64, theirs: f64) -> String {
    if ours <= theirs {
        format!("{:.2}x faster", theirs / ours)
    } else {
        format!("{:.2}x slower", ours / theirs)
    }
}

/// The geometric mean of the ratios of others' times to the runtime's.
#[derive(Default, Clone)]
struct Mean {
    logarithms: f64,
    count: usize,
    /// How many of them the runtime won.
    won: usize,
}

impl Mean {
    fn add(&mut self, ratio: f64) {
        self.logarithms += ratio.ln();
        self.count += 1;
        self.won += usize::from(ratio >= 1.0);
    }

    fn show(&self) -> String {
        if self.count == 0 {
            return "—".into();
        }
        let ratio = (self.logarithms / self.count as f64).exp();
        format!("{ratio:.2}x ({}/{})", self.won, self.count)
    }
}

/// The report in Markdown.
pub fn markdown(entries: &[Entry], report: &BenchmarkReport, threads: usize) -> String {
    let times: HashMap<&str, f64> = report
        .results
        .iter()
        .map(|r| (r.name.as_str(), r.stats.median_ns_per_op))
        .collect();

    // In the order they ran.
    let mut backends: Vec<&str> = Vec::new();
    let mut operations: Vec<&str> = Vec::new();
    let mut rows: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut cells: HashMap<(&str, &str, &str), &Entry> = HashMap::new();
    for entry in entries {
        if !backends.contains(&entry.backend) {
            backends.push(entry.backend);
        }
        if !operations.contains(&entry.op) {
            operations.push(entry.op);
        }
        let scenarios = rows.entry(entry.op).or_default();
        if !scenarios.contains(&entry.scenario.as_str()) {
            scenarios.push(&entry.scenario);
        }
        cells.insert((entry.op, &entry.scenario, entry.backend), entry);
    }
    let others: Vec<&str> = backends.iter().copied().filter(|b| *b != OURS).collect();

    let mut summary: Vec<(&str, Vec<Mean>, usize, usize)> = Vec::new();
    let mut totals = vec![Mean::default(); others.len()];
    let mut tables = String::new();
    let mut notes: BTreeMap<(&str, String), Vec<String>> = BTreeMap::new();

    for &op in &operations {
        writeln!(tables, "\n### {op}\n").unwrap();
        write!(tables, "| scenario |").unwrap();
        for backend in &backends {
            write!(tables, " {backend} |").unwrap();
        }
        writeln!(tables, " ours vs best other |").unwrap();
        writeln!(tables, "|---|{}---|", "---:|".repeat(backends.len())).unwrap();

        let mut means = vec![Mean::default(); others.len()];
        let (mut first, mut contested) = (0, 0);
        for &scenario in &rows[op] {
            // The time of a library whose results can be compared.
            let time = |backend| {
                let entry = cells.get(&(op, scenario, backend))?;
                let agrees = matches!(entry.status, Status::Agrees);
                agrees
                    .then(|| times.get(entry.benchmark.as_str()).copied())
                    .flatten()
            };
            write!(tables, "| {scenario} |").unwrap();
            for &backend in &backends {
                let Some(entry) = cells.get(&(op, scenario, backend)) else {
                    write!(tables, "  |").unwrap();
                    continue;
                };
                let measured = times.get(entry.benchmark.as_str()).copied();
                let cell = match &entry.status {
                    Status::Agrees => measured.map_or("—".into(), duration),
                    Status::Differs(_) => {
                        format!("{} ⚠", measured.map_or("—".into(), duration))
                    }
                    Status::Skipped(_) => "n/a".into(),
                };
                write!(tables, " {cell} |").unwrap();
                let note = match &entry.status {
                    Status::Differs(why) => Some(format!("⚠ {why}")),
                    Status::Skipped(why) if why != "no counterpart" => Some(why.clone()),
                    _ => None,
                };
                if let Some(note) = note {
                    notes
                        .entry((backend, note))
                        .or_default()
                        .push(format!("{op}/{scenario}"));
                }
            }

            let ours = time(OURS);
            let mut best: Option<(f64, &str)> = None;
            if let Some(ours) = ours {
                for (i, &other) in others.iter().enumerate() {
                    if let Some(theirs) = time(other) {
                        means[i].add(theirs / ours);
                        totals[i].add(theirs / ours);
                        if best.is_none_or(|(b, _)| theirs < b) {
                            best = Some((theirs, other));
                        }
                    }
                }
            }
            let last = match (ours, best) {
                (Some(ours), Some((theirs, name))) => {
                    contested += 1;
                    first += usize::from(ours <= theirs);
                    format!("{} ({name})", verdict(ours, theirs))
                }
                _ => "—".into(),
            };
            writeln!(tables, " {last} |").unwrap();
        }
        summary.push((op, means, first, contested));
    }

    let mut out = String::new();
    writeln!(out, "# Runtime operations compared\n").unwrap();
    writeln!(
        out,
        "Median time per call; threads: {threads}. In the summary, `1.50x (3/4)` means the \
         runtime is on geometric mean 1.5 times as fast as that library (below 1 it is \
         slower), and wins 3 of the 4 scenarios both ran. ⚠ marks results that differ from \
         the runtime's, which are left out of every comparison; n/a, what a library did not \
         run."
    )
    .unwrap();
    if !others.is_empty() {
        writeln!(out, "\n## Summary by operation\n").unwrap();
        write!(out, "| op | ours fastest |").unwrap();
        for other in &others {
            write!(out, " vs {other} |").unwrap();
        }
        writeln!(out, "\n|---|---:|{}", "---:|".repeat(others.len())).unwrap();
        let (mut first, mut contested) = (0, 0);
        for (op, means, won, of) in &summary {
            if *of == 0 {
                continue;
            }
            first += won;
            contested += of;
            write!(out, "| {op} | {won}/{of} |").unwrap();
            for mean in means {
                write!(out, " {} |", mean.show()).unwrap();
            }
            writeln!(out).unwrap();
        }
        write!(out, "| **all** | {first}/{contested} |").unwrap();
        for mean in &totals {
            write!(out, " {} |", mean.show()).unwrap();
        }
        writeln!(out).unwrap();
    }
    writeln!(out, "\n## Results by operation").unwrap();
    out.push_str(&tables);
    if !notes.is_empty() {
        writeln!(out, "\n## Notes\n").unwrap();
        for ((backend, note), scenarios) in notes {
            let more = match scenarios.len() {
                1 => String::new(),
                n => format!(" and {} more", n - 1),
            };
            writeln!(out, "- **{backend}**, {}{more}: {note}", scenarios[0]).unwrap();
        }
    }
    out
}
