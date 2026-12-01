//! The threads work is split between.
//!
//! They are started when first used, as many as the machine runs at once or as
//! the environment variable [`THREADS`] says. A thread that has done its parts
//! takes over those another has not begun, so that threads of different speeds
//! stay busy.

use std::sync::OnceLock;

use rayon::prelude::*;

/// The environment variable setting the number of threads.
pub const THREADS: &str = "ONNXTORE_THREADS";

/// How many threads there are for `setting`, the value of [`THREADS`], on a
/// machine running `machine` at once.
fn count(setting: Option<&str>, machine: usize) -> Result<usize, String> {
    match setting {
        None | Some("") => Ok(machine),
        Some(setting) => match setting.parse() {
            Ok(count @ 1..) => Ok(count),
            _ => Err(format!(
                "{THREADS} must be a number of threads, not {setting:?}"
            )),
        },
    }
}

/// How many threads share the work. Decided when first asked.
///
/// # Panics
///
/// If [`THREADS`] is set to what is not a positive number.
pub fn threads() -> usize {
    static COUNT: OnceLock<usize> = OnceLock::new();
    *COUNT.get_or_init(|| {
        let setting = std::env::var_os(THREADS);
        let setting = setting.as_ref().map(|s| s.to_string_lossy());
        let machine = std::thread::available_parallelism().map_or(1, usize::from);
        count(setting.as_deref(), machine).unwrap_or_else(|error| panic!("{error}"))
    })
}

/// Calls `part` with each of `0..parts`, several at once on the threads, and
/// returns when all calls have. The calling thread waits; with a single part, or
/// a single thread, it makes the calls itself and no thread is started.
///
/// A part may call this again. A part that panics makes this panic.
pub fn parallel(parts: usize, part: impl Fn(usize) + Sync) {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    if parts <= 1 || threads() == 1 {
        return (0..parts).for_each(part);
    }
    let pool = POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads())
            .thread_name(|i| format!("onnxtore-{i}"))
            .build()
            .unwrap_or_else(|error| panic!("could not start threads: {error}"))
    });
    // Each part may go to a thread of its own.
    pool.install(|| (0..parts).into_par_iter().with_max_len(1).for_each(&part));
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    #[test]
    fn calls_each_part_once() {
        for parts in [0, 1, 2, 7, 1000] {
            let calls: Vec<AtomicUsize> = (0..parts).map(|_| AtomicUsize::new(0)).collect();
            // Some split again.
            parallel(parts, |at| {
                parallel(at % 3, |_| {});
                calls[at].fetch_add(1, Ordering::Relaxed);
            });
            assert!(calls.iter().all(|c| c.load(Ordering::Relaxed) == 1));
        }
    }

    #[test]
    fn a_single_part_stays_on_the_calling_thread() {
        let caller = std::thread::current().id();
        parallel(1, |_| assert_eq!(std::thread::current().id(), caller));
    }

    #[test]
    fn takes_the_number_of_threads_from_the_setting() {
        assert_eq!(count(None, 15), Ok(15));
        assert_eq!(count(Some(""), 15), Ok(15));
        assert_eq!(count(Some("5"), 15), Ok(5));
        assert_eq!(count(Some("32"), 15), Ok(32));
        for wrong in ["0", "-1", "all", " 2"] {
            assert!(count(Some(wrong), 15).is_err(), "{wrong}");
        }
    }

    /// How long handing parts to threads takes: what splitting must gain.
    #[test]
    #[ignore = "a measurement"]
    fn measures_handing_parts_out() {
        use std::time::{Duration, Instant};
        parallel(threads(), |_| {});
        println!("{} threads", threads());
        // After work of the calling thread, long enough for the others to sleep.
        for pause in [
            Duration::ZERO,
            Duration::from_micros(20),
            Duration::from_millis(2),
        ] {
            for parts in [2, 4, 8] {
                let mut took: Vec<Duration> = (0..500)
                    .map(|_| {
                        let idle = Instant::now();
                        while idle.elapsed() < pause {
                            std::hint::spin_loop();
                        }
                        let started = Instant::now();
                        parallel(parts, |part| {
                            std::hint::black_box(part);
                        });
                        started.elapsed()
                    })
                    .collect();
                took.sort_unstable();
                println!(
                    "{parts} empty parts after {pause:?}: median {:?}, 90% within {:?}",
                    took[took.len() / 2],
                    took[took.len() * 9 / 10]
                );
            }
        }
    }
}
