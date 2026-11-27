//! The history of every run, as one CSV file that only grows: a row per
//! measurement and a column per dimension, as pivot tables want it.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use micromeasure::{BenchmarkReport, BenchmarkStats};

use crate::backends::OURS;
use crate::harness::{Entry, Status};

const HEADER: &str = "run_time,commit,dirty,threads,sample_seconds,op,scenario,backend,status,\
                      median_ns,mean_ns,p95_ns,mad_ns,cv_percent,samples,operations,\
                      work_per_call,work_unit,work_per_second,vs_ours,note";

/// What a run measured, taken when it starts, as the code may change under a
/// long one.
pub struct Run {
    /// UTC, in ISO 8601.
    time: String,
    /// The full hash of `HEAD`, or `none` without one.
    commit: String,
    /// Whether files differ from that commit.
    dirty: bool,
    threads: usize,
    seconds: f64,
}

impl Run {
    pub fn start(threads: usize, seconds: f64) -> Self {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let commit = git(&["rev-parse", "--verify", "HEAD"]);
        let changes = git(&["status", "--porcelain"]);
        Self {
            time: utc(now),
            dirty: changes.is_none_or(|changes| !changes.is_empty()),
            commit: commit.unwrap_or_else(|| "none".into()),
            threads,
            seconds,
        }
    }
}

/// What `git` prints, if it succeeds.
fn git(arguments: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .args(arguments)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_string())
}

/// `seconds` since 1970 as `2026-01-31T23:59:59Z`.
fn utc(seconds: u64) -> String {
    let (mut days, time) = (seconds / 86_400, seconds % 86_400);
    let leap = |year: u64| {
        year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400))
    };
    let mut year = 1970;
    while days >= 365 + u64::from(leap(year)) {
        days -= 365 + u64::from(leap(year));
        year += 1;
    }
    let february = 28 + u64::from(leap(year));
    let mut month = 1;
    for length in [31, february, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31] {
        if days < length {
            break;
        }
        days -= length;
        month += 1;
    }
    format!(
        "{year:04}-{month:02}-{:02}T{:02}:{:02}:{:02}Z",
        days + 1,
        time / 3600,
        time % 3600 / 60,
        time % 60
    )
}

/// A field, quoted if it has to be.
fn field(text: &str) -> String {
    if text.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text.to_string()
    }
}

/// One row per entry. A scenario that was not measured has empty numbers.
fn rows(run: &Run, entries: &[Entry], report: &BenchmarkReport) -> String {
    let measured: HashMap<&str, &BenchmarkStats> = report
        .results
        .iter()
        .map(|r| (r.name.as_str(), &r.stats))
        .collect();
    // The runtime's times, to set the others against.
    let ours: HashMap<(&str, &str), f64> = entries
        .iter()
        .filter(|e| e.backend == OURS && matches!(e.status, Status::Agrees))
        .filter_map(|e| {
            let stats = measured.get(e.benchmark.as_str())?;
            Some(((e.op, e.scenario.as_str()), stats.median_ns_per_op))
        })
        .collect();

    let mut out = String::new();
    for entry in entries {
        let stats = measured.get(entry.benchmark.as_str());
        let (status, note) = match &entry.status {
            Status::Agrees => ("agrees", ""),
            Status::Differs(why) => ("differs", why.as_str()),
            Status::Skipped(why) => ("skipped", why.as_str()),
        };
        let numbers = match stats {
            Some(s) => [
                s.median_ns_per_op.to_string(),
                s.ns_per_op.to_string(),
                s.p95_ns_per_op.to_string(),
                s.mad_ns_per_op.to_string(),
                s.cv_percent.to_string(),
                s.samples.to_string(),
                s.operations.to_string(),
                s.throughput.amount_per_operation().to_string(),
                field(s.throughput.unit()),
                s.median_throughput_per_sec.to_string(),
            ],
            None => Default::default(),
        };
        // Above 1, the runtime is that many times as fast. Only results that
        // agree are compared.
        let versus = match (&entry.status, stats) {
            (Status::Agrees, Some(s)) => ours
                .get(&(entry.op, entry.scenario.as_str()))
                .map_or(String::new(), |ours| {
                    (s.median_ns_per_op / ours).to_string()
                }),
            _ => String::new(),
        };
        writeln!(
            out,
            "{},{},{},{},{},{},{},{},{status},{},{versus},{}",
            run.time,
            run.commit,
            run.dirty,
            run.threads,
            run.seconds,
            entry.op,
            field(&entry.scenario),
            entry.backend,
            numbers.join(","),
            field(note),
        )
        .expect("writing to a string");
    }
    out
}

/// Adds the run to the file at `path`, starting it if need be. A file with other
/// columns is left alone.
pub fn append(
    path: &Path,
    run: &Run,
    entries: &[Entry],
    report: &BenchmarkReport,
) -> io::Result<()> {
    if let Some(folder) = path.parent() {
        fs::create_dir_all(folder)?;
    }
    let mut first = String::new();
    match fs::File::open(path) {
        Ok(file) => {
            BufReader::new(file).read_line(&mut first)?;
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    let mut text = String::new();
    if first.is_empty() {
        text = format!("{HEADER}\n");
    } else if first.trim_end() != HEADER {
        return Err(io::Error::other(
            "it has other columns; move it away to start a new one",
        ));
    }
    text.push_str(&rows(run, entries, report));
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?
        .write_all(text.as_bytes())
}
