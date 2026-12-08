//! `--timings`: how long every call into the runtime takes, as an HTML report.
//!
//! A driver given the option calls [`record`], and the report is written when
//! what that returns is dropped. Calls are added up by compiled model, function
//! and operand shapes, whichever thread makes them, so those made at once add up
//! to more than the time they took together. Without it nothing is recorded.
//!
//! The report also draws a timeline. For it each call of `SMALL` or more is kept
//! with when it began and on which thread, as are the parts of an operation that
//! threads share and the work for the GPU, which is shown on lanes of its own:
//! the host preparing and waiting, the GPU working, and data moving. Shorter calls
//! are only counted, in bins of time.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::json;

use crate::{Tensor, linked, lock};

/// The report, with `__DATA__` where its data goes and `__TIMELINE__` where the
/// script of its timeline does.
const PAGE: &str = include_str!("timings.html");

/// The script drawing the timeline.
const TIMELINE: &str = include_str!("timeline.js");

/// What calls made outside any compiled model are filed under.
const HOST: &str = "(driver)";

/// The shortest call kept as an event of its own, in nanoseconds.
const SMALL: u64 = 1_000;

/// How long the bins are that count the calls shorter than that, in nanoseconds.
const BIN: u64 = 100_000;

/// The most events kept: a run of minutes would otherwise give a page of
/// hundreds of megabytes. Later ones are counted only.
const MOST: usize = 600_000;

/// The time unit of the timeline's columns, in nanoseconds.
const UNIT: u64 = 100;

/// The lanes of the timeline that are not threads: the compiled models running,
/// the thread that calls the runtime, the host working for the GPU, the GPU, and
/// data moving between them. A thread of the pool gets a lane of its own, after
/// these.
mod lane {
    pub const MODELS: u16 = 0;
    pub const CPU: u16 = 1;
    pub const HOST: u16 = 2;
    pub const DEVICE: u16 = 3;
    pub const MOVEMENT: u16 = 4;
    pub const NAMES: [&str; 5] = ["Models", "CPU", "GPU host", "GPU device", "Data movement"];
}

/// Where a span is shown on the timeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lane {
    /// The host, preparing the work for the GPU and waiting for it.
    Host,
    /// The GPU, from the submission of its work to the arrival of its results.
    Device,
    /// Data going to the GPU or coming back.
    Movement,
}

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

/// What is known of a kind: its number, and its calls if any were timed as such
/// rather than shown as spans.
struct Entry {
    id: u32,
    calls: Option<Calls>,
}

/// One call or span, kept for the timeline.
#[derive(Clone, Copy)]
struct Event {
    /// Nanoseconds from the start of the recording.
    start: u64,
    duration: u64,
    /// Bytes moved, if it moved any.
    bytes: u64,
    lane: u16,
    kind: u32,
    /// What more is said of it, a number among the recorder's notes, 0 for none.
    note: u32,
}

struct Recorder {
    program: String,
    started: Instant,
    /// The names of the compiled models, by their entry points.
    names: HashMap<usize, Arc<str>>,
    /// The model that is running.
    model: Arc<str>,
    operations: HashMap<Kind, Entry>,
    models: HashMap<Arc<str>, Option<Calls>>,
    lanes: Vec<String>,
    /// The lane of each thread of the pool, by its number.
    workers: Vec<Option<u16>>,
    events: Vec<Event>,
    /// The texts events have besides, the first being none.
    notes: Vec<String>,
    noted: HashMap<String, u32>,
    /// The calls too short to be events: how many began in each bin of time, and
    /// how long they took in all.
    small: Vec<(u32, u64)>,
    /// How many events went unkept for there being too many.
    dropped: u64,
    /// The shaders the GPU ran, each once, and what they are by where the text of
    /// each of the program's copies is, and by the text.
    shaders: Vec<String>,
    shader_places: HashMap<usize, u32>,
    shader_texts: HashMap<String, u32>,
    /// The compiled functions run on the GPU, by where their programs are.
    programs: HashMap<usize, u32>,
    /// What made each tensor, by the address of its handle, so that the timeline
    /// can say where what is moved to the GPU came from.
    produced: HashMap<usize, String>,
    /// How many calls ran on the GPU.
    gpu_calls: u32,
}

thread_local! {
    /// What the call being timed on this thread says of itself when it ends.
    static PENDING: RefCell<Option<String>> = const { RefCell::new(None) };
    /// What the steps of the GPU call being made say of themselves, by name.
    static DETAILS: RefCell<Vec<(&'static str, String)>> = const { RefCell::new(Vec::new()) };
    /// What made each operand of the GPU call being made.
    static SOURCES: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    /// The number of the GPU call being made.
    static CALL: Cell<u32> = const { Cell::new(0) };
    /// What the call being timed on this thread is, so that the parts of it that
    /// threads share can say whose they are.
    static CURRENT: Cell<&'static str> = const { Cell::new("") };
    /// Which lane this thread is on: 0 if not known yet, 1 for the CPU, and 100 and
    /// the number of the thread for one of the pool.
    static HINT: Cell<u16> = const { Cell::new(0) };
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
            lanes: lane::NAMES.map(String::from).to_vec(),
            workers: Vec::new(),
            events: Vec::new(),
            notes: vec![String::new()],
            noted: HashMap::new(),
            small: Vec::new(),
            dropped: 0,
            shaders: Vec::new(),
            shader_places: HashMap::new(),
            shader_texts: HashMap::new(),
            programs: HashMap::new(),
            produced: HashMap::new(),
            gpu_calls: 0,
        }
    }

    /// The number of a shader, which is told of if it is new. The text of a
    /// shader that a function has is static data, so that where it is says which
    /// it is without reading it.
    fn shader(&mut self, text: &str) -> u32 {
        let place = text.as_ptr() as usize;
        if let Some(&number) = self.shader_places.get(&place) {
            return number;
        }
        let next = u32::try_from(self.shaders.len()).unwrap_or(u32::MAX);
        let number = *self.shader_texts.entry(text.to_string()).or_insert(next);
        if number == next {
            self.shaders.push(text.to_string());
        }
        self.shader_places.insert(place, number);
        number
    }

    /// What is known of `kind`, which it is told of if it is new.
    fn kind(&mut self, kind: Kind) -> &mut Entry {
        let next = u32::try_from(self.operations.len()).unwrap_or(u32::MAX);
        self.operations.entry(kind).or_insert(Entry {
            id: next,
            calls: None,
        })
    }

    /// The number of a text events say besides.
    fn note(&mut self, text: String) -> u32 {
        if let Some(&number) = self.noted.get(&text) {
            return number;
        }
        let number = u32::try_from(self.notes.len()).unwrap_or(u32::MAX);
        self.notes.push(text.clone());
        self.noted.insert(text, number);
        number
    }

    /// The lane of the thread calling: the CPU's, or one of the pool's.
    fn thread_lane(&mut self) -> u16 {
        let mut hint = HINT.get();
        if hint == 0 {
            let thread = std::thread::current();
            let worker = thread
                .name()
                .and_then(|name| name.strip_prefix("onnxtore-"));
            hint = worker
                .and_then(|number| number.parse::<u16>().ok())
                .map_or(1, |number| 100 + number);
            HINT.set(hint);
        }
        if hint < 100 {
            return lane::CPU;
        }
        let worker = usize::from(hint - 100);
        if self.workers.len() <= worker {
            self.workers.resize(worker + 1, None);
        }
        if let Some(lane) = self.workers[worker] {
            return lane;
        }
        let lane = u16::try_from(self.lanes.len()).unwrap_or(u16::MAX);
        self.lanes.push(format!("worker {worker}"));
        self.workers[worker] = Some(lane);
        lane
    }

    /// Keeps a call or span that began at `started`, or counts it if it is a
    /// short call of the CPU.
    fn event(&mut self, lane: u16, kind: u32, started: Instant, took: u64, note: u32, bytes: u64) {
        let start = u64::try_from(started.saturating_duration_since(self.started).as_nanos())
            .unwrap_or(u64::MAX);
        if took < SMALL && lane == lane::CPU {
            let bin = usize::try_from(start / BIN).unwrap_or(usize::MAX);
            if bin < MOST {
                if self.small.len() <= bin {
                    self.small.resize(bin + 1, (0, 0));
                }
                self.small[bin].0 += 1;
                self.small[bin].1 += took;
            }
            return;
        }
        if self.events.len() >= MOST {
            self.dropped += 1;
            return;
        }
        self.events.push(Event {
            start,
            duration: took,
            bytes,
            lane,
            kind,
            note,
        });
    }

    fn data(&self) -> serde_json::Value {
        let operations: Vec<_> = self
            .operations
            .iter()
            .filter_map(|((model, name, shapes), entry)| {
                let calls = entry.calls?;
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
            "timeline": self.timeline(),
        })
    }

    /// The events as columns of numbers, which is what a page of several hundred
    /// thousand of them takes the least space as: in order of their start, each
    /// given as the time since the one before, in units of [`UNIT`].
    fn timeline(&self) -> serde_json::Value {
        let mut order: Vec<&Event> = self.events.iter().collect();
        order.sort_by_key(|event| event.start);
        let (mut start, mut duration) = (Vec::new(), Vec::new());
        let (mut lanes, mut kinds) = (Vec::new(), Vec::new());
        // Pairs of an event's place and its note, or its bytes: most have none.
        let (mut notes, mut bytes) = (Vec::new(), Vec::new());
        let mut before = 0;
        for (place, event) in order.iter().enumerate() {
            let now = event.start / UNIT;
            start.push(now - before);
            before = now;
            duration.push(event.duration.div_ceil(UNIT));
            lanes.push(event.lane);
            kinds.push(event.kind);
            if event.note != 0 {
                notes.extend([place as u64, u64::from(event.note)]);
            }
            if event.bytes != 0 {
                bytes.extend([place as u64, event.bytes]);
            }
        }
        let mut described = vec![json!(null); self.operations.len()];
        for ((model, name, shapes), entry) in &self.operations {
            described[entry.id as usize] = json!([&**model, name, shapes]);
        }
        let small: Vec<u64> = self
            .small
            .iter()
            .enumerate()
            .filter(|(_, (count, _))| *count > 0)
            .flat_map(|(bin, (count, total))| [bin as u64, u64::from(*count), *total])
            .collect();
        json!({
            "unit": UNIT,
            "lanes": self.lanes,
            "kinds": described,
            "start": start,
            "duration": duration,
            "lane": lanes,
            "kind": kinds,
            "notes": notes,
            "texts": self.notes,
            "bytes": bytes,
            "small": { "bin": BIN, "bins": small },
            "dropped": self.dropped,
            "shaders": self.shaders,
        })
    }

    fn page(&self) -> String {
        // Inside a script element, where `<` could end it.
        let data = self.data().to_string().replace('<', "\\u003c");
        PAGE.replace("__TIMELINE__", TIMELINE)
            .replace("__DATA__", &data)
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

/// Whether calls are being recorded.
pub(crate) fn recording() -> bool {
    RECORDING.load(Ordering::Relaxed)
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

/// Starts timing every call into the runtime, for the program running
/// `models`. The report goes to `<program>.timings.html` in the current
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
    /// What the call being timed before this one was.
    outer: &'static str,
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
        outer: CURRENT.replace(name),
        // Last, so that copying the shapes is not part of the time.
        started: Instant::now(),
    })
}

impl Drop for Timer {
    fn drop(&mut self) {
        let took = nanoseconds(self.started);
        CURRENT.set(self.outer);
        let shapes = std::mem::take(&mut self.shapes);
        let pending = PENDING.with_borrow_mut(Option::take);
        with(|recorder| {
            let kind = (recorder.model.clone(), self.name, shapes);
            let entry = recorder.kind(kind);
            Calls::add(&mut entry.calls, took);
            let id = entry.id;
            let lane = recorder.thread_lane();
            let note = pending.map_or(0, |text| recorder.note(text));
            recorder.event(lane, id, self.started, took, note, 0);
        });
    }
}

/// Says what the call being timed on this thread did, which the timeline shows
/// when the call is selected: a first line, and then lines of fields separated
/// by tabs, each beginning with what it is.
pub(crate) fn describe(text: String) {
    PENDING.with_borrow_mut(|pending| *pending = Some(text));
}

/// Says what the step `name` of the GPU call being made will have done, for the
/// span it is shown as.
pub(crate) fn describe_step(name: &'static str, text: String) {
    DETAILS.with_borrow_mut(|details| details.push((name, text)));
}

/// What [`describe_step`] said of `name`.
pub(crate) fn step(name: &str) -> Option<String> {
    DETAILS.with_borrow(|details| {
        details
            .iter()
            .find(|(known, _)| *known == name)
            .map(|(_, text)| text.clone())
    })
}

/// Forgets what [`describe_step`] said.
pub(crate) fn forget_steps() {
    DETAILS.with_borrow_mut(Vec::clear);
}

/// Says what made each operand of the GPU call about to be made.
pub(crate) fn set_sources(sources: Vec<String>) {
    SOURCES.with_borrow_mut(|known| *known = sources);
}

/// What [`set_sources`] said.
pub(crate) fn sources() -> Vec<String> {
    SOURCES.with_borrow(Clone::clone)
}

/// Starts a GPU call, giving it a number.
pub(crate) fn next_call() -> u32 {
    let number = with(|recorder| {
        recorder.gpu_calls += 1;
        recorder.gpu_calls
    });
    CALL.set(number.unwrap_or(0));
    CALL.get()
}

/// The number of the GPU call being made.
pub(crate) fn call() -> u32 {
    CALL.get()
}

/// Says that the tensor handled at `handle` was made by `label`.
pub(crate) fn produced(handle: usize, label: String) {
    with(|recorder| recorder.produced.insert(handle, label));
}

/// Says that a tensor was made at `handle` of which nothing is said.
pub(crate) fn unlabelled(handle: usize) {
    with(|recorder| recorder.produced.remove(&handle));
}

/// What made the tensor at `handle`.
pub(crate) fn producer(handle: usize) -> String {
    let known = with(|recorder| recorder.produced.get(&handle).cloned());
    known.flatten().unwrap_or_else(|| "unknown".into())
}

/// The number of a shader, to say which one a dispatch runs.
pub(crate) fn shader(text: &str) -> u32 {
    with(|recorder| recorder.shader(text)).unwrap_or(0)
}

/// The number of a compiled function that runs on the GPU, by its program.
pub(crate) fn program(words: &[i64]) -> u32 {
    with(|recorder| {
        let next = u32::try_from(recorder.programs.len() + 1).unwrap_or(u32::MAX);
        *recorder
            .programs
            .entry(words.as_ptr() as usize)
            .or_insert(next)
    })
    .unwrap_or(0)
}

/// What the call being timed on this thread is, or nothing.
pub(crate) fn current() -> &'static str {
    CURRENT.get()
}

/// Shows on the timeline the time from `started` for `took` as the work `name` of
/// a model, which moved `bytes`, and which `note` says more of.
pub(crate) fn span(
    lane: Lane,
    name: &'static str,
    started: Instant,
    took: Duration,
    note: Option<String>,
    bytes: u64,
) {
    with(|recorder| {
        let kind = (recorder.model.clone(), name, Vec::new());
        let id = recorder.kind(kind).id;
        let note = note.map_or(0, |text| recorder.note(text));
        let lane = match lane {
            Lane::Host => lane::HOST,
            Lane::Device => lane::DEVICE,
            Lane::Movement => lane::MOVEMENT,
        };
        let took = u64::try_from(took.as_nanos()).unwrap_or(u64::MAX);
        recorder.event(lane, id, started, took, note, bytes);
    });
}

/// Shows on the timeline, on the lane of the thread calling, that `started` began
/// the part `at` of `of` of the call `name`, which threads share.
pub(crate) fn part(name: &'static str, at: usize, of: usize, started: Instant) {
    let took = nanoseconds(started);
    with(|recorder| {
        let kind = (recorder.model.clone(), name, Vec::new());
        let id = recorder.kind(kind).id;
        let note = recorder.note(format!("part {} of {of}", at + 1));
        let lane = recorder.thread_lane();
        recorder.event(lane, id, started, took, note, 0);
    });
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
            let id = recorder.kind((model.clone(), "run", Vec::new())).id;
            recorder.event(lane::MODELS, id, self.started, took, 0, 0);
            Calls::add(recorder.models.entry(model).or_default(), took);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tests that record share the one recorder, so they take turns.
    static TURNS: Mutex<()> = Mutex::new(());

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
        let _turn = lock(&TURNS);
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
            Calls::add(&mut recorder.kind(kind.clone()).calls, took);
        }
        let data = recorder.data();
        let found = &data["operations"][0];
        assert_eq!(found["model"], "m");
        assert_eq!(found["shapes"], json!([["a", [2, 3]]]));
        let numbers = ["calls", "total", "first", "longest"].map(|key| found[key].as_u64());
        assert_eq!(numbers, [3, 15, 5, 9].map(Some));
        // The data goes into the page, and cannot end its script.
        let page = recorder.page();
        let escaped = format!("p{}u003c/script>", '\\');
        assert!(!page.contains("__DATA__") && !page.contains("p</script>"));
        assert!(page.contains(&escaped));
        // The script of the timeline is in it too.
        assert!(!page.contains("__TIMELINE__") && page.contains("const timeline"));
    }

    /// The events a recorder holds, as the page reads its columns: each as its
    /// lane, kind, start and duration in nanoseconds, and note and bytes.
    fn decoded(data: &serde_json::Value) -> Vec<(u64, u64, u64, u64, u64, u64)> {
        let timeline = &data["timeline"];
        let column = |name: &str| -> Vec<u64> {
            let values = timeline[name].as_array().unwrap();
            values.iter().map(|v| v.as_u64().unwrap()).collect()
        };
        let (start, duration) = (column("start"), column("duration"));
        let (lane, kind) = (column("lane"), column("kind"));
        let sparse = |name: &str| {
            let pairs = column(name);
            let mut found = HashMap::new();
            for pair in pairs.chunks(2) {
                found.insert(pair[0] as usize, pair[1]);
            }
            found
        };
        let (notes, bytes) = (sparse("notes"), sparse("bytes"));
        let unit = timeline["unit"].as_u64().unwrap();
        let mut at = 0;
        (0..start.len())
            .map(|i| {
                at += start[i];
                let note = notes.get(&i).copied().unwrap_or(0);
                let moved = bytes.get(&i).copied().unwrap_or(0);
                (lane[i], kind[i], at * unit, duration[i] * unit, note, moved)
            })
            .collect()
    }

    #[test]
    fn keeps_what_the_timeline_shows_and_counts_the_short_calls() {
        let mut recorder = Recorder::new("p".into());
        let begun = recorder.started;
        let later = |nanoseconds| begun + Duration::from_nanos(nanoseconds);
        let kind = |name| (Arc::from("m"), name, Vec::new());
        let (add, wait) = (
            recorder.kind(kind("add")).id,
            recorder.kind(kind("wait")).id,
        );
        let note = recorder.note("56 dispatches".into());
        // Out of order, as threads finishing give them; a short call of the CPU,
        // which is counted; and a short span of the GPU, which is not.
        recorder.event(lane::HOST, wait, later(500_000), 3_000_000, note, 0);
        recorder.event(lane::CPU, add, later(250_000), 12_300, 0, 0);
        recorder.event(lane::CPU, add, later(260_000), 400, 0, 0);
        recorder.event(lane::CPU, add, later(270_000), 999, 0, 0);
        recorder.event(lane::MOVEMENT, wait, later(900_000), 500, 0, 4096);
        recorder.event(lane::CPU, add, later(310_000), 1_000, 0, 0);
        let data = recorder.data();
        let timeline = &data["timeline"];
        assert_eq!(
            decoded(&data),
            [
                (u64::from(lane::CPU), u64::from(add), 250_000, 12_300, 0, 0),
                (u64::from(lane::CPU), u64::from(add), 310_000, 1_000, 0, 0),
                (
                    u64::from(lane::HOST),
                    u64::from(wait),
                    500_000,
                    3_000_000,
                    1,
                    0
                ),
                (
                    u64::from(lane::MOVEMENT),
                    u64::from(wait),
                    900_000,
                    500,
                    0,
                    4096
                ),
            ]
        );
        assert_eq!(timeline["texts"], json!(["", "56 dispatches"]));
        // Two calls of the CPU were too short: 1,399 ns in all, in the same bin.
        assert_eq!(
            timeline["small"],
            json!({ "bin": BIN, "bins": [2, 2, 1399] })
        );
        assert_eq!(timeline["lanes"][0], "Models");
        assert_eq!(timeline["kinds"][add as usize], json!(["m", "add", []]));
    }

    /// A report of two GPU calls and a product shared by two threads, made up, with
    /// what a real one says of itself. Set `TIMINGS_SAMPLE` to a path to have the page
    /// written there, to look at.
    #[test]
    fn the_page_carries_what_a_gpu_call_says_of_itself() {
        const MATMUL: &str =
            "// runtime.matmul_nbits\n@compute @workgroup_size(8, 8)\nfn main() {}\n";
        const ADD: &str = "// runtime.add\n@compute @workgroup_size(64)\nfn main() {}\n";
        let mut recorder = Recorder::new("sample".into());
        recorder.model = "talker".into();
        recorder.workers = vec![Some(5), Some(6)];
        recorder
            .lanes
            .extend(["worker 0".to_string(), "worker 1".to_string()]);
        let (matmul, add) = (recorder.shader(MATMUL), recorder.shader(ADD));
        // The same shader again, from another place, is the same one.
        let copy = String::from(MATMUL);
        assert_eq!(recorder.shader(&copy), matmul);
        let began = recorder.started;
        let at = |microseconds: u64| began + Duration::from_micros(microseconds);
        let kind =
            |recorder: &mut Recorder, name| recorder.kind(("talker".into(), name, Vec::new())).id;
        let ids = [
            "run", "matmul", "wgpu_run", "plan", "upload", "allocate", "record", "submit", "wait",
            "read", "gpu",
        ]
        .map(|name| kind(&mut recorder, name));
        let [
            run,
            product,
            call,
            plan,
            upload,
            allocate,
            record,
            submit,
            wait,
            read,
            gpu,
        ] = ids;
        recorder.event(lane::MODELS, run, at(0), 30_000_000, 0, 0);
        // A product shared by the CPU thread and two workers.
        recorder.event(lane::CPU, product, at(200), 900_000, 0, 0);
        let part = recorder.note("part 1 of 2".into());
        recorder.event(5, product, at(250), 800_000, part, 0);
        let part = recorder.note("part 2 of 2".into());
        recorder.event(6, product, at(260), 780_000, part, 0);
        for (number, first) in [(1u32, 2_000u64), (2, 9_000)] {
            let note = |recorder: &mut Recorder, text: String| recorder.note(text);
            let summary = "GPU call, program 3: 3 dispatches (1 views)";
            let text = note(
                &mut recorder,
                format!("GPU call #{number}, {summary}\np\t3\t{number}\t3\t1"),
            );
            recorder.event(lane::CPU, call, at(first), 5_000_000, text, 0);
            let text = note(&mut recorder, format!("{summary}\np\t3\t{number}\t3\t1"));
            recorder.event(lane::HOST, plan, at(first), 50_000, text, 0);
            let text = note(
                &mut recorder,
                String::from(
                    "2 buffers, 1 weights already there\nu\t0\tf32\t1x1x1024\t4096\tactivation\tcat\n\
                 u\t1\tu8\t3072x32x16\t1572864\tweight, already on the GPU\tweight layers.0.q",
                ),
            );
            recorder.event(lane::HOST, upload, at(first + 50), 300_000, text, 0);
            recorder.event(lane::MOVEMENT, upload, at(first + 50), 300_000, text, 4096);
            let text = note(
                &mut recorder,
                "12 KB for results\na\t0\t1x1x3072\t12288\na\t2\t1x1x3072\t12288".into(),
            );
            recorder.event(lane::HOST, allocate, at(first + 350), 100_000, text, 0);
            let rows = format!(
                "\nd\t0\t{matmul}\tmatmul_nbits\t96,1,1\ta0,a1\t1x1x3072\nd\t1\t-\treshape\t0,0,0\td0\t1x3072\n\
                 d\t2\t{add}\telement-wise\t48,1,1\td1,d1\t1x3072"
            );
            let text = note(&mut recorder, format!("3 dispatches{rows}"));
            recorder.event(lane::HOST, record, at(first + 450), 500_000, text, 0);
            recorder.event(lane::HOST, submit, at(first + 950), 100_000, 0, 0);
            let text = note(&mut recorder, "3 dispatches".into());
            recorder.event(lane::HOST, wait, at(first + 1_050), 3_000_000, text, 0);
            let busy = note(
                &mut recorder,
                format!("3 dispatches; the shaders ran 410 \u{b5}s{rows}"),
            );
            recorder.event(lane::DEVICE, gpu, at(first + 950), 3_100_000, busy, 0);
            let back = note(
                &mut recorder,
                "12 KB read back\nr\t2\t1x1x3072\t12288".into(),
            );
            recorder.event(lane::HOST, read, at(first + 4_050), 300_000, back, 0);
            recorder.event(
                lane::MOVEMENT,
                read,
                at(first + 4_050),
                300_000,
                back,
                12288,
            );
        }
        let page = recorder.page();
        assert!(page.contains("runtime.matmul_nbits") && page.contains("p\\t3\\t1\\t3\\t1"));
        let data = recorder.data();
        assert_eq!(
            data["timeline"]["shaders"].as_array().map(Vec::len),
            Some(2)
        );
        if let Some(path) = std::env::var_os("TIMINGS_SAMPLE") {
            std::fs::write(path, page).unwrap();
        }
    }

    #[test]
    fn keeps_no_more_than_it_can() {
        let mut recorder = Recorder::new("p".into());
        let id = recorder.kind((Arc::from("m"), "add", Vec::new())).id;
        let began = recorder.started;
        for _ in 0..MOST + 5 {
            recorder.event(lane::CPU, id, began, 2_000, 0, 0);
        }
        assert_eq!((recorder.events.len(), recorder.dropped), (MOST, 5));
        assert_eq!(recorder.data()["timeline"]["dropped"], 5);
    }

    #[test]
    fn gives_each_thread_of_the_pool_a_lane_and_shows_what_it_did() {
        let _turn = lock(&TURNS);
        begin(Recorder::new("p".into()));
        let on_thread = |number: usize| {
            std::thread::Builder::new()
                .name(format!("onnxtore-{number}"))
                .spawn(move || part("matmul", number, 4, Instant::now()))
                .unwrap()
                .join()
                .unwrap();
        };
        // The same one twice, and another.
        for number in [3, 3, 1] {
            on_thread(number);
        }
        // SAFETY: no operands.
        drop(unsafe { start("matmul", &[]) });
        let recorder = end().unwrap();
        let lanes = &recorder.lanes;
        // Other tests' recordings may have added more, and in another order.
        assert!(lanes[lane::NAMES.len()..].contains(&"worker 3".to_string()));
        assert!(lanes[lane::NAMES.len()..].contains(&"worker 1".to_string()));
        let on = |lane: &str| {
            let lane = lanes.iter().position(|name| name == lane).unwrap();
            recorder
                .events
                .iter()
                .filter(|e| usize::from(e.lane) == lane)
                .count()
        };
        // Parts of another test's recording may be there too.
        assert!(on("worker 3") >= 2 && on("worker 1") >= 1);
        // A call that is not on the pool is the CPU's, however short it is.
        let kind = recorder
            .operations
            .iter()
            .find(|((_, name, _), _)| *name == "matmul");
        assert!(kind.is_some_and(|(_, entry)| entry.calls.is_some()));
    }
}
