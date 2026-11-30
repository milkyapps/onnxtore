//! Where the time of the submissions goes. With the environment variable
//! [`VARIABLE`] set to anything but empty or `0`, the GPU adds up the host time
//! of each phase, and the time its own timestamps say the shaders ran, and
//! writes the totals to the standard error when it is dropped.
//!
//! Reading the timestamps takes a second submission after each, which no phase
//! counts: a program runs slower while profiled.

use std::cell::Cell;
use std::fmt::Write as _;
use std::time::{Duration, Instant};

pub const VARIABLE: &str = "ONNXTORE_GPU_PROFILE";

/// A part of the work of computing a function, on the host.
#[derive(Clone, Copy)]
pub(super) enum Phase {
    /// Compiling shaders.
    Compile,
    /// Copying arguments to the GPU.
    Upload,
    /// Making the buffers the shaders write.
    Allocate,
    /// Making bind groups, uniforms and the command buffer.
    Record,
    /// Handing the command buffer to the queue.
    Submit,
    /// Blocking until the results can be mapped, the GPU running meanwhile.
    Wait,
    /// Copying the results to the host.
    Read,
}

const PHASES: [(Phase, &str); 7] = [
    (Phase::Compile, "compile"),
    (Phase::Upload, "upload"),
    (Phase::Allocate, "allocate"),
    (Phase::Record, "record"),
    (Phase::Submit, "submit"),
    (Phase::Wait, "wait"),
    (Phase::Read, "read"),
];

#[derive(Default)]
pub(super) struct Profile {
    /// The time of each phase, in the order of [`PHASES`].
    phases: [Cell<Duration>; PHASES.len()],
    submissions: Cell<u64>,
    dispatches: Cell<u64>,
    uploaded: Cell<u64>,
    read: Cell<u64>,
    /// How long the shaders ran, by the GPU's clock, in the submissions timed.
    shaders: Cell<Duration>,
    timed: Cell<u64>,
}

fn add<T: Copy + std::ops::Add<Output = T>>(cell: &Cell<T>, more: T) {
    cell.set(cell.get() + more);
}

impl Profile {
    /// A profile if the environment asks for one.
    pub fn requested() -> Option<Self> {
        std::env::var_os(VARIABLE)
            .is_some_and(|v| !v.is_empty() && v != "0")
            .then(Self::default)
    }

    /// Does `action`, adding its time to `phase`.
    pub fn time<T>(&self, phase: Phase, action: impl FnOnce() -> T) -> T {
        let started = Instant::now();
        let made = action();
        add(&self.phases[phase as usize], started.elapsed());
        made
    }

    pub fn submitted(&self, dispatches: usize) {
        add(&self.submissions, 1);
        add(&self.dispatches, dispatches as u64);
    }

    pub fn uploaded(&self, bytes: usize) {
        add(&self.uploaded, bytes as u64);
    }

    pub fn read(&self, bytes: usize) {
        add(&self.read, bytes as u64);
    }

    /// The shaders of one submission ran for `time`.
    pub fn ran(&self, time: Duration) {
        add(&self.shaders, time);
        add(&self.timed, 1);
    }

    /// The totals, a line each, with the share of one submission.
    fn report(&self) -> String {
        let submissions = self.submissions.get();
        let each = |total: Duration| total.as_secs_f64() * 1e3 / submissions.max(1) as f64;
        let megabytes = |bytes: u64| bytes as f64 / 1e6;
        let mut text = format!(
            "gpu profile: {submissions} submissions, {} dispatches, {:.1} MB uploaded, {:.1} MB read\n",
            self.dispatches.get(),
            megabytes(self.uploaded.get()),
            megabytes(self.read.get()),
        );
        let mut line = |name: &str, total: Duration| {
            // Writing to a string cannot fail.
            let _ = writeln!(
                text,
                "gpu profile: {name:<16}{:>9.3} s {:>8.3} ms each",
                total.as_secs_f64(),
                each(total)
            );
        };
        let mut all = Duration::ZERO;
        for ((_, name), total) in PHASES.iter().zip(&self.phases) {
            line(name, total.get());
            all += total.get();
        }
        line("all phases", all);
        if self.timed.get() > 0 {
            line("shaders running", self.shaders.get());
        } else {
            text += "gpu profile: this GPU does not time its shaders\n";
        }
        text
    }
}

impl Drop for Profile {
    fn drop(&mut self) {
        eprint!("{}", self.report());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adds_up_the_phases_and_shares_them_between_submissions() {
        let profile = Profile::default();
        for _ in 0..2 {
            assert_eq!(profile.time(Phase::Wait, || 7), 7);
            profile.submitted(3);
        }
        profile.uploaded(2_000_000);
        profile.phases[Phase::Upload as usize].set(Duration::from_millis(10));
        let report = profile.report();
        for part in [
            "2 submissions, 6 dispatches, 2.0 MB uploaded, 0.0 MB read",
            "upload              0.010 s    5.000 ms each",
            "does not time its shaders",
        ] {
            assert!(report.contains(part), "{part}:\n{report}");
        }
        profile.ran(Duration::from_millis(4));
        assert!(profile.report().contains("shaders running"));
        // Written once more when dropped.
    }

    #[test]
    fn names_every_phase_in_order() {
        for (index, (phase, _)) in PHASES.iter().enumerate() {
            assert_eq!(*phase as usize, index);
        }
    }
}
