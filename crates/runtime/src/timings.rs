//! `--timings`: how long every call into the runtime takes, as an HTML report.
//!
//! A driver given the option calls [`record`], and the report is written when
//! what that returns is dropped. Calls are added up by compiled model, function
//! and operand shapes, whichever thread makes them, so those made at once add up
//! to more than the time they took together. Without it nothing is recorded.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde_json::json;

use crate::{Tensor, linked, lock};

/// The report, with `__DATA__` where its data goes.
const PAGE: &str = include_str!("timings.html");

/// What calls made outside any compiled model are filed under.
const HOST: &str = "(driver)";

/// The calls of one kind.
#[derive(Clone, Copy)]
struct Calls {
    count: u64,
    /// All times are in nanoseconds.
    total: u64,
    /// The first one, which may pay for what later ones reuse.
    first: u64,
    longest: u64,
}

impl Calls {
    fn add(calls: &mut Option<Self>, took: u64) {
        match calls {
            Some(calls) => {
                calls.count += 1;
                calls.total += took;
                calls.longest = calls.longest.max(took);
            }
            None => {
                *calls = Some(Self {
                    count: 1,
                    total: took,
                    first: took,
                    longest: took,
                });
            }
        }
    }
}

/// A model, a function, and its operands: the parameter each is, and its shape.
type Kind = (Arc<str>, &'static str, Vec<Operand>);

type Operand = (&'static str, Vec<i64>);

struct Recorder {
    program: String,
    started: Instant,
    /// The names of the compiled models, by their entry points.
    names: HashMap<usize, Arc<str>>,
    /// The model that is running.
    model: Arc<str>,
    operations: HashMap<Kind, Option<Calls>>,
    models: HashMap<Arc<str>, Option<Calls>>,
}

impl Recorder {
    fn new(program: String) -> Self {
        Self {
            program,
            started: Instant::now(),
            names: HashMap::new(),
            model: HOST.into(),
            operations: HashMap::new(),
            models: HashMap::new(),
        }
    }

    fn data(&self) -> serde_json::Value {
        let operations: Vec<_> = self
            .operations
            .iter()
            .filter_map(|((model, name, shapes), calls)| {
                let calls = (*calls)?;
                Some(json!({
                    "model": &**model,
                    "op": name,
                    "shapes": shapes,
                    "calls": calls.count,
                    "total": calls.total,
                    "first": calls.first,
                    "longest": calls.longest,
                }))
            })
            .collect();
        let models: Vec<_> = self
            .models
            .iter()
            .filter_map(|(model, calls)| {
                let calls = (*calls)?;
                Some(json!({
                    "model": &**model,
                    "calls": calls.count,
                    "total": calls.total,
                }))
            })
            .collect();
        json!({
            "program": self.program,
            "wall": nanoseconds(self.started),
            "operations": operations,
            "models": models,
        })
    }

    fn page(&self) -> String {
        // Inside a script element, where `<` could end it.
        let data = self.data().to_string().replace('<', "\\u003c");
        PAGE.replace("__DATA__", &data)
    }
}

fn nanoseconds(since: Instant) -> u64 {
    u64::try_from(since.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// Whether there is a recorder, so that a call costs next to nothing without.
static RECORDING: AtomicBool = AtomicBool::new(false);

static RECORDER: Mutex<Option<Recorder>> = Mutex::new(None);

/// Does `action` on the recorder, if there is one.
fn with<T>(action: impl FnOnce(&mut Recorder) -> T) -> Option<T> {
    if !RECORDING.load(Ordering::Relaxed) {
        return None;
    }
    lock(&RECORDER).as_mut().map(action)
}

fn begin(recorder: Recorder) {
    *lock(&RECORDER) = Some(recorder);
    RECORDING.store(true, Ordering::Relaxed);
}

fn end() -> Option<Recorder> {
    RECORDING.store(false, Ordering::Relaxed);
    lock(&RECORDER).take()
}

/// What a compiled model is called: the name of its weights file, or its place
/// among the program's models.
fn model_name(model: &linked::Model, place: usize) -> String {
    model
        .info
        .lines()
        .find_map(|line| line.strip_prefix("weights\t"))
        .map(|file| file.trim_end_matches(".safetensors").to_string())
        .unwrap_or_else(|| format!("model {}", place + 1))
}

/// A recording in progress. Dropping it writes the report.
pub struct Recording {
    path: PathBuf,
}

/// Starts timing every call into the runtime, for the program running `models`. The report goes to `<program>.timings.html` in the current
/// folder.
pub fn record(models: &[linked::Model]) -> Recording {
    let executable = std::env::current_exe().unwrap_or_default();
    let program = executable.file_name().map_or("model".into(), |name| {
        let name = name.to_string_lossy();
        name.trim_end_matches(std::env::consts::EXE_SUFFIX)
            .to_string()
    });
    let path = PathBuf::from(format!("{program}.timings.html"));
    let mut recorder = Recorder::new(program);
    for (place, model) in models.iter().enumerate() {
        let name = model_name(model, place).into();
        recorder.names.insert(model.run as usize, name);
    }
    begin(recorder);
    Recording { path }
}

impl Drop for Recording {
    fn drop(&mut self) {
        let Some(page) = end().map(|r| r.page()) else {
            return;
        };
        let path = std::path::absolute(&self.path).unwrap_or_else(|_| self.path.clone());
        match std::fs::write(&path, page) {
            Ok(()) => eprintln!("Timings at {}", path.display()),
            Err(error) => eprintln!("could not write {}: {error}", path.display()),
        }
    }
}

/// One call being timed, recorded when dropped.
pub(crate) struct Timer {
    name: &'static str,
    shapes: Vec<Operand>,
    started: Instant,
}

/// Starts timing a call to the function `name` on `operands`, each under the name
/// of its parameter; null ones are omitted. `None`, at almost no cost, unless recording.
///
/// # Safety
///
/// Every operand is null or a live tensor.
pub(crate) unsafe fn start(
    name: &'static str,
    operands: &[(&'static str, *const Tensor)],
) -> Option<Timer> {
    with(|_| ())?;
    let shapes = operands
        .iter()
        .filter_map(|(parameter, t)| {
            let tensor = unsafe { t.as_ref() }?;
            Some((*parameter, tensor.dims.clone()))
        })
        .collect();
    Some(Timer {
        name,
        shapes,
        // Last, so that copying the shapes is not part of the time.
        started: Instant::now(),
    })
}

impl Drop for Timer {
    fn drop(&mut self) {
        let took = nanoseconds(self.started);
        let shapes = std::mem::take(&mut self.shapes);
        with(|recorder| {
            let kind = (recorder.model.clone(), self.name, shapes);
            Calls::add(recorder.operations.entry(kind).or_default(), took);
        });
    }
}

/// One run of a compiled model, recorded when dropped.
pub(crate) struct Running {
    started: Instant,
}

/// Starts timing a run of the model whose entry point is at `entry`.
pub(crate) fn run(entry: usize) -> Option<Running> {
    with(|recorder| {
        let name = recorder.names.get(&entry);
        recorder.model = name.cloned().unwrap_or_else(|| "(unnamed model)".into());
    })?;
    Some(Running {
        started: Instant::now(),
    })
}

impl Drop for Running {
    fn drop(&mut self) {
        let took = nanoseconds(self.started);
        with(|recorder| {
            let model = std::mem::replace(&mut recorder.model, HOST.into());
            Calls::add(recorder.models.entry(model).or_default(), took);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_page_explains_every_timed_call_and_its_operands() {
        let source = include_str!("lib.rs");
        // The entries of the page's table of arguments.
        let (_, table) = PAGE.split_once("const parameters = {").unwrap();
        for call in source.split("timings::start(").skip(1) {
            let call = &call[..call.find("};").or_else(|| call.find(");\n")).unwrap()];
            let mut quoted = call.split('"').skip(1).step_by(2);
            let function = quoted.next().unwrap();
            assert!(table.contains(&format!(" {function}: ")), "{function}");
            for operand in quoted {
                assert!(PAGE.contains(&format!("(\"{operand}\", ")), "{operand}");
            }
        }
    }

    #[test]
    fn records_calls_made_on_any_thread() {
        begin(Recorder::new("p".into()));
        // SAFETY: no operands.
        let call = || drop(unsafe { start("a call of another thread", &[]) });
        std::thread::spawn(call).join().unwrap();
        let recorder = end().unwrap();
        // Other tests may have made calls meanwhile.
        let mut kinds = recorder.operations.keys();
        assert!(kinds.any(|(_, name, _)| *name == "a call of another thread"));
    }

    #[test]
    fn adds_up_calls_by_model_function_and_shapes() {
        let mut recorder = Recorder::new("p</script>".into());
        let kind = (Arc::from("m"), "add", vec![("a", vec![2, 3])]);
        for took in [5, 9, 1] {
            Calls::add(recorder.operations.entry(kind.clone()).or_default(), took);
        }
        let data = recorder.data();
        let found = &data["operations"][0];
        assert_eq!(found["model"], "m");
        assert_eq!(found["shapes"], json!([["a", [2, 3]]]));
        let numbers = ["calls", "total", "first", "longest"].map(|key| found[key].as_u64());
        assert_eq!(numbers, [3, 15, 5, 9].map(Some));
        // The data goes into the page, and cannot end its script.
        let page = recorder.page();
        assert!(!page.contains("__DATA__") && !page.contains("p</script>"));
        assert!(page.contains(r"p</script>"));
    }
}
