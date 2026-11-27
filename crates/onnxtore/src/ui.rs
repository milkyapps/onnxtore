//! What `pull` shows, in the manner of `docker pull`: a line for each thing, all
//! visible from the start, each updated in place as it goes through its phases.
//!
//! ```text
//! cpu_int4/text_embed.onnx   [2/2] Compiling         [=====>        ]  41%  3s
//! cpu_int4/talker_cache.onnx [1/2] Download complete
//! ```
//!
//! Without a terminal to redraw, a line is printed whenever a phase ends.

use std::io::{self, IsTerminal};
use std::time::Duration;

use indicatif::{MultiProgress, ProgressBar, ProgressDrawTarget, ProgressStyle};

/// What a bar that does not count bytes is divided into.
const STEPS: u64 = 1000;

/// Room for the longest phase and status.
const STATUS: usize = 26;

/// The lines of one `pull`.
pub struct Board {
    bars: MultiProgress,
    interactive: bool,
    /// Of the longest name.
    width: usize,
}

/// What the numbers after a bar count.
#[derive(Clone, Copy)]
pub enum Unit {
    Bytes,
    /// The time spent so far, for work counted in steps.
    Time,
}

/// One thing, such as a model being downloaded and then compiled.
pub struct Line {
    bar: ProgressBar,
    name: String,
    /// Its phases: downloading, and for a model compiling.
    phases: u8,
    interactive: bool,
}

fn style(template: &str) -> ProgressStyle {
    ProgressStyle::with_template(template)
        .expect("a valid template")
        .progress_chars("=> ")
}

impl Board {
    /// `names` are those of the lines to come, to line them up.
    pub fn new<'a>(names: impl IntoIterator<Item = &'a str>) -> Self {
        let interactive = io::stderr().is_terminal();
        let bars = MultiProgress::new();
        if !interactive {
            bars.set_draw_target(ProgressDrawTarget::hidden());
        }
        let width = names.into_iter().map(str::len).max().unwrap_or(0);
        Self {
            bars,
            interactive,
            width,
        }
    }

    /// A new line below the others, waiting for its first phase.
    pub fn line(&self, name: &str, phases: u8) -> Line {
        let bar = self.bars.add(ProgressBar::new(STEPS));
        bar.set_style(style("{prefix} {msg}"));
        bar.set_prefix(format!("{name:width$}", width = self.width));
        let line = Line {
            bar,
            name: name.to_string(),
            phases,
            interactive: self.interactive,
        };
        line.bar.set_message(line.text(1, "Waiting"));
        line.bar.tick();
        line
    }
}

impl Line {
    fn text(&self, phase: u8, status: &str) -> String {
        format!("[{phase}/{}] {status}", self.phases)
    }

    /// Begins a phase at 0%. A bar of bytes needs their number, `total`.
    pub fn start(&self, phase: u8, status: &str, unit: Unit, total: u64) {
        let (total, counted) = match unit {
            Unit::Bytes => (total, "{bytes}/{total_bytes}"),
            Unit::Time => (STEPS, "{elapsed}"),
        };
        self.bar.set_length(total);
        self.bar.set_position(0);
        self.bar.reset_elapsed();
        self.bar.set_style(style(&format!(
            "{{prefix}} {{msg:<{STATUS}}} [{{bar:25}}] {{percent:>3}}%  {counted}"
        )));
        self.status(phase, status);
        // Keeps the time moving through long calls that report nothing.
        self.bar.enable_steady_tick(Duration::from_millis(100));
    }

    /// Changes what the phase says it is doing.
    pub fn status(&self, phase: u8, status: &str) {
        self.bar.set_message(self.text(phase, status));
    }

    /// Moves the bar of bytes to `position`.
    pub fn set(&self, position: u64) {
        self.bar.set_position(position);
    }

    /// Moves the bar of bytes forward to `position`, never back.
    pub fn reach(&self, position: u64) {
        self.bar.set_position(self.bar.position().max(position));
    }

    /// Moves a bar of steps forward to the `fraction` of the phase.
    pub fn fraction(&self, fraction: f64) {
        self.reach((fraction.clamp(0.0, 1.0) * STEPS as f64) as u64);
    }

    fn rest(&self, phase: u8, status: &str) {
        self.bar.disable_steady_tick();
        self.bar.set_style(style("{prefix} {msg}"));
        self.status(phase, status);
        self.bar.tick();
        if !self.interactive {
            println!("{}: {}", self.name, self.text(phase, status));
        }
    }

    /// Ends a phase. The line is finished with its last.
    pub fn complete(&self, phase: u8, status: &str) {
        self.rest(phase, status);
        if phase == self.phases {
            self.bar.finish();
        }
    }

    /// Ends the line where it failed.
    pub fn fail(&self, phase: u8) {
        self.rest(phase, "Failed");
        self.bar.abandon();
    }
}

impl Drop for Line {
    /// A line left unfinished by an error stays on the screen.
    fn drop(&mut self) {
        if !self.bar.is_finished() {
            self.bar.abandon();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_only_moves_forward_within_a_phase() {
        let board = Board::new(["m"]);
        let line = board.line("m", 2);
        line.start(2, "Compiling", Unit::Time, 0);
        line.fraction(0.5);
        line.fraction(0.2);
        assert_eq!(line.bar.position(), STEPS / 2);
        line.start(2, "Again", Unit::Bytes, 10);
        assert_eq!((line.bar.position(), line.bar.length()), (0, Some(10)));
        line.complete(2, "Done");
        assert!(line.bar.is_finished());
    }
}
