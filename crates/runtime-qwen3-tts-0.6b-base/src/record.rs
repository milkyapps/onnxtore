//! A record of what the models computed in a run, to compare another build of
//! them with.
//!
//! `--record` writes, in the order of the run, the values at the points the
//! driver passes, among them the scores behind every choice of a code and the
//! code chosen. `--replay` runs again with such a record: at each point it
//! compares what this build computed with what is recorded, and carries on with
//! the recorded values, so that one difference does not lead to others. It ends
//! by reporting where the builds differ, and whether this one would have chosen
//! other codes.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

/// How a record starts.
const MAGIC: &[u8] = b"onnxtore record 1\n";

/// The values at a point of a run.
#[derive(Clone, Debug, PartialEq)]
enum Data {
    Floats(Vec<f32>),
    Integers(Vec<i64>),
}

#[derive(Clone, Debug, PartialEq)]
struct Point {
    name: String,
    data: Data,
}

/// How a replay compares with its record.
#[derive(Debug, Default)]
struct Differences {
    points: usize,
    differing: usize,
    /// The first point that differs, and the largest difference of an element
    /// there.
    first: Option<(String, f64)>,
    /// The largest difference of all, and where.
    largest: Option<(String, f64)>,
    choices: usize,
    /// The choices this build would have made otherwise.
    changed: Vec<String>,
    /// The smallest margin of a choice: how far the best score was from the
    /// next.
    closest: Option<(String, f64)>,
}

/// The record a run keeps, or is compared with, if any.
#[derive(Debug)]
pub struct Record(State);

/// What a run does at each point.
#[derive(Debug)]
enum State {
    Off,
    Writing {
        path: PathBuf,
        settings: String,
        points: Vec<Point>,
    },
    Replaying {
        path: PathBuf,
        /// The points still to come.
        expected: std::vec::IntoIter<Point>,
        differences: Differences,
    },
}

impl Record {
    /// For a run that neither writes a record nor replays one.
    pub fn off() -> Self {
        Self(State::Off)
    }

    /// A record to write to `path` of a run with `settings`: everything chosen
    /// by the user that the values depend on.
    pub fn write(path: &Path, settings: String) -> Self {
        Self(State::Writing {
            path: path.to_path_buf(),
            settings,
            points: Vec::new(),
        })
    }

    /// The record at `path`, to compare a run with `settings` with. They must be
    /// those it was made with.
    pub fn replay(path: &Path, settings: &str) -> Result<Self, String> {
        let name = path.display();
        let bytes = fs::read(path).map_err(|e| format!("{name}: {e}"))?;
        let (recorded, points) =
            decode(&bytes).ok_or_else(|| format!("{name} is not a whole record"))?;
        if recorded != settings {
            return Err(format!(
                "{name} was recorded with other settings\nrecorded:\n{recorded}\nnow:\n{settings}"
            ));
        }
        Ok(Self(State::Replaying {
            path: path.to_path_buf(),
            expected: points.into_iter(),
            differences: Differences::default(),
        }))
    }

    /// Whether the points matter, and are worth gathering.
    pub fn is_on(&self) -> bool {
        !matches!(self.0, State::Off)
    }

    /// A point where the run has `values`. Returns those to carry on with
    /// instead, when replaying.
    pub fn floats(&mut self, name: &str, values: &[f32]) -> Result<Option<Vec<f32>>, String> {
        if !self.is_on() {
            return Ok(None);
        }
        Ok(match self.point(name, Data::Floats(values.to_vec()))? {
            Some(Data::Floats(recorded)) => Some(recorded),
            _ => None,
        })
    }

    /// As [`floats`](Self::floats), for integers.
    pub fn integers(&mut self, name: &str, values: &[i64]) -> Result<Option<Vec<i64>>, String> {
        if !self.is_on() {
            return Ok(None);
        }
        Ok(match self.point(name, Data::Integers(values.to_vec()))? {
            Some(Data::Integers(recorded)) => Some(recorded),
            _ => None,
        })
    }

    /// The choice of a code: from the `logits` of a model, made into `scores`, of
    /// which this run `picked` one. Returns the code to carry on with.
    pub fn choice(
        &mut self,
        name: &str,
        logits: &[f32],
        scores: &[f64],
        picked: usize,
    ) -> Result<usize, String> {
        if !self.is_on() {
            return Ok(picked);
        }
        self.floats(&format!("{name} logits"), logits)?;
        let own = i64::try_from(picked).map_err(|e| e.to_string())?;
        let recorded = self.integers(&format!("{name} code"), &[own])?;
        let State::Replaying { differences, .. } = &mut self.0 else {
            return Ok(picked);
        };
        let margin = margin(scores);
        differences.choices += 1;
        if differences.closest.as_ref().is_none_or(|c| margin < c.1) {
            differences.closest = Some((name.to_string(), margin));
        }
        let code = recorded.and_then(|r| r.first().copied()).unwrap_or(own);
        if code != own {
            differences.changed.push(format!(
                "{name}: recorded {code}, this build {own}, margin {margin:.1e}"
            ));
        }
        usize::try_from(code).map_err(|e| e.to_string())
    }

    fn point(&mut self, name: &str, data: Data) -> Result<Option<Data>, String> {
        match &mut self.0 {
            State::Off => Ok(None),
            State::Writing { points, .. } => {
                points.push(Point {
                    name: name.to_string(),
                    data,
                });
                Ok(None)
            }
            State::Replaying {
                expected,
                differences,
                ..
            } => {
                let recorded = expected
                    .next()
                    .ok_or_else(|| format!("the record ends before \"{name}\""))?;
                if recorded.name != name {
                    return Err(format!(
                        "the run reached \"{name}\" where the record has \"{}\"",
                        recorded.name
                    ));
                }
                let largest = difference(&recorded.data, &data)
                    .ok_or_else(|| format!("\"{name}\" has another size than recorded"))?;
                differences.points += 1;
                if let Some(largest) = largest {
                    differences.differing += 1;
                    let here = (name.to_string(), largest);
                    differences.first.get_or_insert_with(|| here.clone());
                    // Codes are not measured against values.
                    let floats = matches!(data, Data::Floats(_));
                    if floats && differences.largest.as_ref().is_none_or(|l| largest > l.1) {
                        differences.largest = Some(here);
                    }
                }
                Ok(Some(recorded.data))
            }
        }
    }

    /// Ends the run: writes the record, or says how the replay compared with
    /// it. Returns what to tell the user.
    pub fn finish(self) -> Result<Option<String>, String> {
        match self.0 {
            State::Off => Ok(None),
            State::Writing {
                path,
                settings,
                points,
            } => {
                let name = path.display();
                fs::write(&path, encode(&settings, &points)).map_err(|e| format!("{name}: {e}"))?;
                Ok(Some(format!("recorded {} points in {name}", points.len())))
            }
            State::Replaying {
                path,
                expected,
                differences,
            } => {
                if let Some(next) = expected.as_slice().first() {
                    return Err(format!(
                        "the run ended before the record, at \"{}\"",
                        next.name
                    ));
                }
                Ok(Some(report(&path, &differences)))
            }
        }
    }
}

fn report(path: &Path, differences: &Differences) -> String {
    let mut text = format!(
        "replay of {}: {} points, {} choices",
        path.display(),
        differences.points,
        differences.choices
    );
    // Writing to a string does not fail.
    match (&differences.first, &differences.largest) {
        (None, _) => text += "\n  no differences",
        (Some((first, here)), largest) => {
            let _ = write!(
                text,
                "\n  points that differ: {}\n  first: {first}, by {here:.1e}",
                differences.differing
            );
            if let Some((place, largest)) = largest {
                let _ = write!(text, "\n  largest: {largest:.1e}, in {place}");
            }
        }
    }
    let _ = write!(
        text,
        "\n  choices this build would make otherwise: {}",
        differences.changed.len()
    );
    for changed in differences.changed.iter().take(5) {
        let _ = write!(text, "\n    {changed}");
    }
    if let Some((place, margin)) = &differences.closest {
        let _ = write!(text, "\n  closest choice: {place}, margin {margin:.1e}");
    }
    text
}

/// The largest difference between the elements of two values: `None` outside
/// if they are not alike in type and size, and inside if they are equal.
fn difference(recorded: &Data, found: &Data) -> Option<Option<f64>> {
    let largest = match (recorded, found) {
        (Data::Floats(a), Data::Floats(b)) if a.len() == b.len() => a
            .iter()
            .zip(b)
            .filter(|(a, b)| a != b && !(a.is_nan() && b.is_nan()))
            .map(|(a, b)| {
                let apart = (f64::from(*a) - f64::from(*b)).abs();
                // A number against what is not one is as far as can be.
                if apart.is_nan() { f64::INFINITY } else { apart }
            })
            .reduce(f64::max),
        (Data::Integers(a), Data::Integers(b)) if a.len() == b.len() => a
            .iter()
            .zip(b)
            .filter(|(a, b)| a != b)
            .map(|(a, b)| a.abs_diff(*b) as f64)
            .reduce(f64::max),
        _ => return None,
    };
    Some(largest)
}

/// How far the largest score is from the next.
fn margin(scores: &[f64]) -> f64 {
    let mut best = [f64::NEG_INFINITY; 2];
    for &score in scores {
        if score > best[0] {
            best = [score, best[0]];
        } else if score > best[1] {
            best[1] = score;
        }
    }
    best[0] - best[1]
}

/// The settings, then each point: its name, whether it holds integers, how many
/// elements, and these. Lengths are `u64` and everything little-endian.
fn encode(settings: &str, points: &[Point]) -> Vec<u8> {
    let mut bytes = MAGIC.to_vec();
    let text = |bytes: &mut Vec<u8>, text: &str| {
        bytes.extend((text.len() as u64).to_le_bytes());
        bytes.extend(text.as_bytes());
    };
    text(&mut bytes, settings);
    bytes.extend((points.len() as u64).to_le_bytes());
    for point in points {
        text(&mut bytes, &point.name);
        match &point.data {
            Data::Floats(values) => {
                bytes.push(0);
                bytes.extend((values.len() as u64).to_le_bytes());
                bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
            }
            Data::Integers(values) => {
                bytes.push(1);
                bytes.extend((values.len() as u64).to_le_bytes());
                bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
            }
        }
    }
    bytes
}

/// What [`encode`] wrote.
fn decode(bytes: &[u8]) -> Option<(String, Vec<Point>)> {
    let mut rest = bytes.strip_prefix(MAGIC)?;
    let mut take = |count: usize| {
        let (taken, left) = rest.split_at_checked(count)?;
        rest = left;
        Some(taken)
    };
    macro_rules! number {
        () => {
            usize::try_from(u64::from_le_bytes(take(8)?.try_into().ok()?)).ok()?
        };
    }
    macro_rules! text {
        () => {{
            let length = number!();
            String::from_utf8(take(length)?.to_vec()).ok()?
        }};
    }
    let settings = text!();
    let count = number!();
    let mut points = Vec::new();
    for _ in 0..count {
        let name = text!();
        let integers = *take(1)?.first()?;
        let length = number!();
        let data = match integers {
            0 => {
                let (words, _) = take(length.checked_mul(4)?)?.as_chunks();
                Data::Floats(words.iter().map(|w| f32::from_le_bytes(*w)).collect())
            }
            1 => {
                let (words, _) = take(length.checked_mul(8)?)?.as_chunks();
                Data::Integers(words.iter().map(|w| i64::from_le_bytes(*w)).collect())
            }
            _ => return None,
        };
        points.push(Point { name, data });
    }
    rest.is_empty().then_some((settings, points))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file of its own for a test.
    fn file(test: &str) -> PathBuf {
        std::env::temp_dir().join(format!("onnxtore-record-{test}-{}", std::process::id()))
    }

    /// A run of two choices, whose second model gives `last` and picks `code`.
    fn run(record: &mut Record, last: f32, code: usize) -> (Vec<i64>, usize) {
        let codes = record
            .integers("reference codes", &[4, 5])
            .unwrap()
            .unwrap_or_else(|| vec![4, 5]);
        let first = record
            .choice("frame 0 code 0", &[1.0, 3.0], &[1.0, 3.0], 1)
            .unwrap();
        assert_eq!(first, 1);
        let scores = [2.0, f64::from(last)];
        let second = record
            .choice("frame 0 code 1", &[2.0, last], &scores, code)
            .unwrap();
        (codes, second)
    }

    fn recorded(test: &str) -> PathBuf {
        let path = file(test);
        let mut record = Record::write(&path, "greedy".into());
        run(&mut record, 2.5, 1);
        let said = record.finish().unwrap().unwrap();
        assert!(said.starts_with("recorded 5 points in "), "{said}");
        path
    }

    #[test]
    fn a_replay_of_the_same_run_finds_no_differences() {
        let path = recorded("same");
        let mut replay = Record::replay(&path, "greedy").unwrap();
        run(&mut replay, 2.5, 1);
        let said = replay.finish().unwrap().unwrap();
        for part in [
            "5 points, 2 choices",
            "no differences",
            "choices this build would make otherwise: 0",
            "closest choice: frame 0 code 1, margin 5.0e-1",
        ] {
            assert!(said.contains(part), "{part}:\n{said}");
        }
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn a_replay_reports_differences_and_carries_on_with_the_record() {
        let path = recorded("differs");
        let mut replay = Record::replay(&path, "greedy").unwrap();
        // The logits move enough to change what would be chosen.
        let (codes, second) = run(&mut replay, 1.5, 0);
        assert_eq!((codes, second), (vec![4, 5], 1));
        let said = replay.finish().unwrap().unwrap();
        for part in [
            "points that differ: 2",
            "first: frame 0 code 1 logits, by 1.0e0",
            "largest: 1.0e0, in frame 0 code 1 logits",
            "choices this build would make otherwise: 1",
            "frame 0 code 1: recorded 1, this build 0, margin 5.0e-1",
        ] {
            assert!(said.contains(part), "{part}:\n{said}");
        }
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn refuses_other_settings_other_runs_and_other_files() {
        let path = recorded("refuses");
        assert!(Record::replay(&path, "sampled").is_err());
        let start = || Record::replay(&path, "greedy").unwrap();
        // Another point, a point of another size, and a run that stops early or
        // goes on.
        assert!(start().integers("speaker", &[4, 5]).is_err());
        assert!(start().integers("reference codes", &[4]).is_err());
        assert!(start().floats("reference codes", &[4.0, 5.0]).is_err());
        assert!(start().finish().is_err());
        let mut longer = start();
        run(&mut longer, 2.5, 1);
        assert!(longer.floats("audio", &[0.0]).is_err());
        let whole = fs::read(&path).unwrap();
        fs::write(&path, &whole[..whole.len() - 1]).unwrap();
        assert!(Record::replay(&path, "greedy").is_err());
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn measures_differences_and_margins() {
        let floats = |values: &[f32]| Data::Floats(values.to_vec());
        let apart = |a: &[f32], b: &[f32]| difference(&floats(a), &floats(b));
        assert_eq!(apart(&[f32::NAN, 1.0], &[f32::NAN, 1.0]), Some(None));
        assert_eq!(apart(&[1.0], &[f32::NAN]), Some(Some(f64::INFINITY)));
        assert_eq!(apart(&[1.0, 2.0], &[1.5, 4.0]), Some(Some(2.0)));
        assert_eq!(apart(&[1.0], &[1.0, 2.0]), None);
        assert_eq!(margin(&[1.0, 4.0, 3.5, f64::NEG_INFINITY]), 0.5);
        assert_eq!(margin(&[1.0, f64::NEG_INFINITY]), f64::INFINITY);
    }

    #[test]
    fn does_nothing_when_off() {
        let mut off = Record::off();
        assert_eq!(off.floats("a", &[1.0]).unwrap(), None);
        assert_eq!(off.choice("b", &[1.0], &[1.0], 7).unwrap(), 7);
        assert_eq!(off.finish().unwrap(), None);
    }
}
