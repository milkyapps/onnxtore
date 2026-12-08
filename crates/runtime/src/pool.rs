//! The threads work is split between.
//!
//! They are started when first used, as many as the environment variable
//! [`THREADS`] says. Without it, there are as many as the machine has cores of
//! its fastest kind, where it tells kinds apart, and otherwise as many as it runs
//! at once: waiting for slower cores to take parts and finish them costs more
//! than they add. A thread that has done its parts takes over those another has
//! not begun.

use std::cell::Cell;
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use rayon::prelude::*;

use crate::timings;

/// The environment variable setting the number of threads.
pub const THREADS: &str = "ONNXTORE_THREADS";

/// The cores of the fastest kind, if the machine tells.
#[cfg(target_os = "macos")]
fn fastest() -> Option<usize> {
    use std::ffi::{c_char, c_int, c_void};

    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            old: *mut c_void,
            old_size: *mut usize,
            new: *mut c_void,
            new_size: usize,
        ) -> c_int;
    }
    let mut count: c_int = 0;
    let mut size = size_of::<c_int>();
    // Not there on a machine of one kind of core, as those with an Intel
    // processor are.
    let name = c"hw.perflevel0.physicalcpu";
    // SAFETY: the name ends in NUL, `count` has room for `size` bytes, and
    // nothing is set.
    let status = unsafe {
        sysctlbyname(
            name.as_ptr(),
            (&raw mut count).cast(),
            &raw mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    let count = usize::try_from(count).ok().filter(|&count| count > 0);
    count.filter(|_| status == 0)
}

#[cfg(not(target_os = "macos"))]
fn fastest() -> Option<usize> {
    None
}

/// How many threads there are for `setting`, the value of [`THREADS`], when
/// `machine` is the number without it.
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

/// How many threads share the work, once decided.
static COUNT: OnceLock<usize> = OnceLock::new();

/// Sets how many threads share the work, whatever [`THREADS`] says: before any
/// work is shared, which decides it.
pub fn set_threads(count: NonZeroUsize) -> Result<(), String> {
    COUNT
        .set(count.get())
        .map_err(|_| "the number of threads is already decided".into())
}

/// How many threads share the work. Decided when first asked, if
/// [`set_threads`] has not.
///
/// # Panics
///
/// If [`THREADS`] is set to what is not a positive number.
pub fn threads() -> usize {
    *COUNT.get_or_init(|| {
        let setting = std::env::var_os(THREADS);
        let setting = setting.as_ref().map(|s| s.to_string_lossy());
        let available = std::thread::available_parallelism().map_or(1, usize::from);
        // No more than the process may use.
        let machine = fastest().map_or(available, |cores| cores.min(available));
        count(setting.as_deref(), machine).unwrap_or_else(|error| panic!("{error}"))
    })
}

/// Calls `part` with each of `0..parts`, several at once on the threads, and
/// returns when all calls have. The calling thread waits; with a single part, or
/// a single thread, it makes the calls itself and no thread is started.
///
/// A part may call this again. A part that panics makes this panic.
pub fn parallel(parts: usize, part: impl Fn(usize) + Sync) {
    if parts <= 1 || threads() == 1 {
        return (0..parts).for_each(part);
    }
    let shown = shown();
    let part = |at| match shown {
        Some(name) => {
            let started = Instant::now();
            part(at);
            timings::part(name, at, parts, started);
        }
        None => part(at),
    };
    // Each part may go to a thread of its own.
    pool().install(|| (0..parts).into_par_iter().with_max_len(1).for_each(part));
}

/// The call being timed, if its parts are to be shown on the timeline of the
/// threads they run on.
fn shown() -> Option<&'static str> {
    Some(timings::current()).filter(|name| timings::recording() && !name.is_empty())
}

/// As [`parallel`], with a part for each run of `size` elements of `out`, the
/// last maybe shorter: `part` is called with the place of the run among them,
/// and the run.
///
/// # Panics
///
/// If `size` is 0.
pub fn chunks<T: Send>(out: &mut [T], size: usize, part: impl Fn(usize, &mut [T]) + Sync) {
    if out.len() <= size || threads() == 1 {
        let runs = out.chunks_mut(size).enumerate();
        return runs.for_each(|(at, run)| part(at, run));
    }
    let (shown, parts) = (shown(), out.len().div_ceil(size));
    pool().install(|| {
        let runs = out.par_chunks_mut(size).with_max_len(1).enumerate();
        runs.for_each(|(at, run)| match shown {
            Some(name) => {
                let started = Instant::now();
                part(at, run);
                timings::part(name, at, parts, started);
            }
            None => part(at, run),
        });
    });
}

/// The threads, started when first asked for.
fn pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads())
            .thread_name(|i| format!("onnxtore-{i}"))
            .build()
            .unwrap_or_else(|error| panic!("could not start threads: {error}"))
    })
}

thread_local! {
    /// What [`split_next`] last said on this thread.
    static GRAIN: Cell<u64> = const { Cell::new(0) };
}

/// Lets the next operation of this thread run in parts, each of at least `grain`
/// of its work, such as multiplications. 0 takes that back.
pub(crate) fn split_next(grain: u64) {
    GRAIN.set(chosen(grain, INSTEAD.load(Ordering::Relaxed)));
}

/// What [`set_grain`] said, or 0.
static INSTEAD: AtomicU64 = AtomicU64::new(0);

/// Splits what compiled code lets be split into parts of at least `grain` of
/// their work, instead of the grain it says. Concerns every thread.
pub fn set_grain(grain: NonZeroU64) {
    INSTEAD.store(grain.get(), Ordering::Relaxed);
}

/// The grain to split by when `asked` for one, `instead` being what
/// [`set_grain`] said: 0 stays what takes it back.
fn chosen(asked: u64, instead: u64) -> u64 {
    if asked == 0 || instead == 0 {
        asked
    } else {
        instead
    }
}

/// How many parts the operation this thread is calling may run in, for `work` in
/// all: 1 unless [`split_next`] said otherwise, and no more than the threads.
pub(crate) fn parts(work: u64) -> usize {
    match GRAIN.get() {
        0 => 1,
        grain => usize::try_from(work / grain)
            .unwrap_or(usize::MAX)
            .clamp(1, threads()),
    }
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
    fn gives_each_run_its_place() {
        for (length, size) in [(0, 3), (2, 3), (3, 3), (10, 3), (1000, 1)] {
            let mut out = vec![usize::MAX; length];
            chunks(&mut out, size, |at, run| {
                for (place, value) in run.iter_mut().enumerate() {
                    *value = at * size + place;
                }
            });
            assert!(out.iter().enumerate().all(|(at, &value)| at == value));
        }
    }

    #[test]
    fn takes_the_grain_set_instead_of_that_asked() {
        assert_eq!(chosen(128, 0), 128);
        assert_eq!(chosen(128, 7), 7);
        // Nothing is split that was not let be.
        assert_eq!(chosen(0, 7), 0);
    }

    #[test]
    fn splits_only_what_was_let_split() {
        assert_eq!(parts(u64::MAX), 1);
        split_next(100);
        // Fewer than two parts of 100 each, then as many as there are.
        assert_eq!(parts(199), 1);
        assert_eq!(parts(200), 2.min(threads()));
        assert_eq!(parts(u64::MAX), threads());
        // Another thread is not concerned.
        std::thread::spawn(|| assert_eq!(parts(u64::MAX), 1))
            .join()
            .unwrap();
        split_next(0);
        assert_eq!(parts(u64::MAX), 1);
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
