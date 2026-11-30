//! The terminal display of the speech driver: one bar for the whole generation.
//!
//! ```text
//!   qwen3-tts:0.6b:base  “Hello from ONNX.”
//!   voice  the demo voice
//!
//!   ⠹ ━━━━━ ━━━━━ ━━━━━━━╸────────────── ────────  00:00:34
//!     speaking · frame 18 · 1.4 s of audio · 6.0 s/frame · ETA ~1–3 min
//! ```
//!
//! The bar has a segment per stage: listening, reading the prompt, speaking and
//! decoding. Nothing ever moves backwards. How many frames speaking takes is
//! only known when the model ends it, so that stage counts them and gives a
//! range for the time left (see [`time_left`]), and its segment slows down rather
//! than overshoot (see [`estimated_fraction`]).
//!
//! Without a terminal it prints a line per stage instead.

use std::cell::RefCell;
use std::rc::Rc;
use std::time::{Duration, Instant};

use console::style;
use indicatif::{ProgressBar, ProgressStyle};
use runtime::progress::{self, estimated_fraction, filled_cells, time_left};

/// Frames of speech per second.
const FRAME_RATE: f64 = 12.5;

/// The stages of a generation, in order.
#[derive(Clone, Copy, PartialEq, PartialOrd)]
pub enum Stage {
    Listen,
    Prompt,
    Speak,
    Decode,
    Done,
}

impl Stage {
    /// The segments of the bar: each stage, its name and its width.
    const SEGMENTS: [(Stage, &'static str, usize); 4] = [
        (Stage::Listen, "listening to the reference", 5),
        (Stage::Prompt, "reading the prompt", 5),
        (Stage::Speak, "speaking", 28),
        (Stage::Decode, "decoding the audio", 8),
    ];
}

struct State {
    bar: ProgressBar,
    stage: Stage,
    /// Operations done in this stage, and how many it needs where that is known.
    done: u64,
    size: u64,
    /// Frames expected and finished, and the operations since the last one.
    expected: u64,
    frames: u64,
    frame_operations: u64,
    frame_size: u64,
    speaking_since: Instant,
    /// Cells filled in each segment, which only grow.
    cells: [usize; 4],
    started: Instant,
}

/// A handle to the display; clones show the same one.
#[derive(Clone)]
pub struct Display(Rc<RefCell<State>>);

impl Display {
    pub fn new(title: &str, text: &str, voice: &str) -> Self {
        let shortened: String = text.chars().take(52).collect();
        let ellipsis = if shortened.len() < text.len() {
            "…"
        } else {
            ""
        };
        eprintln!(
            "\n  {}  “{}{ellipsis}”",
            style(title).bold().cyan(),
            shortened.replace(['\n', '\r', '\t'], " ")
        );
        eprintln!("  {}  {voice}\n", style("voice").dim());

        let bar = ProgressBar::new_spinner();
        bar.set_style(
            ProgressStyle::with_template(
                "  {spinner:.cyan} {prefix}  {elapsed_precise:.dim}\n    {msg}",
            )
            .expect("a valid template")
            .tick_strings(&["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏", "✓"]),
        );
        bar.enable_steady_tick(Duration::from_millis(90));
        let display = Self(Rc::new(RefCell::new(State {
            bar,
            stage: Stage::Listen,
            done: 0,
            size: 0,
            expected: 1,
            frames: 0,
            frame_operations: 0,
            frame_size: 0,
            speaking_since: Instant::now(),
            cells: [0; 4],
            started: Instant::now(),
        })));
        display.0.borrow_mut().draw();
        display
    }

    /// Enters a stage. `size` is the number of operations it performs, where
    /// known; speaking is entered with [`speaking`](Self::speaking) instead.
    pub fn stage(&self, stage: Stage, size: u64) {
        let mut state = self.0.borrow_mut();
        state.stage = stage;
        state.done = 0;
        state.size = size;
        if state.bar.is_hidden()
            && let Some((_, name, _)) = Stage::SEGMENTS.iter().find(|s| s.0 == stage)
        {
            eprintln!("  {name}…");
        }
        state.draw();
    }

    /// Enters the speaking stage, of unknown length: `expected` frames is a
    /// guess.
    pub fn speaking(&self, expected: u64, operations_per_frame: u64) {
        {
            let mut state = self.0.borrow_mut();
            state.expected = expected.max(1);
            state.frame_size = operations_per_frame;
            state.speaking_since = Instant::now();
        }
        self.stage(Stage::Speak, 0);
    }

    /// Runs `work`, following the operations of the models it calls, and
    /// printing above the bar what the runtime says meanwhile.
    pub fn follow<T>(&self, work: impl FnOnce() -> T) -> T {
        let watched = self.clone();
        progress::on_operation(Some(Box::new(move || watched.operation())));
        let told = self.clone();
        progress::on_message(Some(Box::new(move |message| told.note(message))));
        let result = work();
        progress::on_operation(None);
        progress::on_message(None);
        result
    }

    fn operation(&self) {
        let mut state = self.0.borrow_mut();
        state.done += 1;
        state.frame_operations += 1;
        // Often enough to look smooth without formatting thousands of times.
        if state.done.is_multiple_of(32) {
            state.draw();
        }
    }

    pub fn frame_done(&self) {
        let mut state = self.0.borrow_mut();
        state.frames += 1;
        state.frame_operations = 0;
        if state.bar.is_hidden() && state.frames.is_multiple_of(10) {
            eprintln!("  frame {}", state.frames);
        }
        state.draw();
    }

    /// Prints a warning above the bar.
    pub fn warn(&self, message: &str) {
        self.above_the_bar(format!("  {} {message}", style("!").yellow().bold()));
    }

    /// Prints a line of information above the bar.
    pub fn note(&self, message: &str) {
        self.above_the_bar(format!("  {}", style(message).dim()));
    }

    /// Prints a line without breaking the bar, which is redrawn below it.
    fn above_the_bar(&self, line: String) {
        let state = self.0.borrow();
        if state.bar.is_hidden() {
            eprintln!("{line}");
        } else {
            state.bar.println(line);
        }
    }

    /// Fills the bar and leaves it on screen.
    pub fn finish(&self) {
        let mut state = self.0.borrow_mut();
        state.stage = Stage::Done;
        state.draw();
        state.bar.finish();
    }

    /// Time since the display appeared.
    pub fn elapsed(&self) -> Duration {
        self.0.borrow().started.elapsed()
    }
}

impl State {
    /// How far the current stage is.
    fn fraction(&self) -> f64 {
        match self.stage {
            Stage::Speak => {
                let part = self.frame_operations as f64 / self.frame_size.max(1) as f64;
                let frames = self.frames as f64 + part.min(1.0);
                estimated_fraction(frames, self.expected as f64)
            }
            _ => self.done as f64 / self.size.max(1) as f64,
        }
    }

    /// The line under the bar.
    fn detail(&self) -> String {
        let seconds = self.frames as f64 / FRAME_RATE;
        match self.stage {
            Stage::Speak => {
                // The frame being generated, counted from one.
                let mut text = format!(
                    "frame {} · {seconds:.1} s of audio",
                    self.frames.saturating_add(1)
                );
                if self.frames == 0 {
                    return text + " · ETA after this frame";
                }
                let each = self.speaking_since.elapsed().as_secs_f64() / self.frames as f64;
                text += &format!(" · {each:.1} s/frame");
                match time_left(self.frames as f64, self.expected as f64, each) {
                    Some(left) => text + &format!(" · ETA {left}"),
                    None => text + " · longer than expected",
                }
            }
            Stage::Done => format!("{seconds:.1} s of audio"),
            _ => format!("{:.0}%", 100.0 * self.fraction().min(1.0)),
        }
    }

    fn draw(&mut self) {
        let fraction = self.fraction();
        let mut segments = Vec::with_capacity(Stage::SEGMENTS.len());
        for (i, (stage, _, width)) in Stage::SEGMENTS.into_iter().enumerate() {
            let cells = if stage < self.stage {
                width
            } else if stage == self.stage {
                filled_cells(fraction, width)
            } else {
                0
            };
            self.cells[i] = self.cells[i].max(cells);
            let filled = self.cells[i];
            // The stage under way ends in a half cell, until it is full.
            let tip = usize::from(stage == self.stage && filled < width);
            let done = format!("{}{}", "━".repeat(filled), "╸".repeat(tip));
            let rest = "─".repeat(width - filled - tip);
            let done = if stage < self.stage {
                style(done).green()
            } else {
                style(done).cyan()
            };
            segments.push(format!("{done}{}", style(rest).color256(238)));
        }
        self.bar.set_prefix(segments.join(" "));
        let name = Stage::SEGMENTS
            .iter()
            .find(|s| s.0 == self.stage)
            .map_or("done", |s| s.1);
        self.bar.set_message(format!(
            "{} {}",
            style(name).bold(),
            style(format!("· {}", self.detail())).dim()
        ));
    }
}
