//! What drivers need to show progress: a way to watch a compiled model run one
//! operation at a time, to hear what the runtime has to say meanwhile, and an
//! estimate for work of unknown length.

use std::cell::RefCell;

type Hook = Box<dyn FnMut()>;
type Listener = Box<dyn FnMut(&str)>;

thread_local! {
    static HOOK: RefCell<Option<Hook>> = const { RefCell::new(None) };
    static LISTENER: RefCell<Option<Listener>> = const { RefCell::new(None) };
}

/// Sets what to call each time an operation completes on this thread, or `None`
/// to stop. Constants and weights are not operations, so a model reports exactly
/// as many as its description counts.
pub fn on_operation(hook: Option<Hook>) {
    HOOK.with(|slot| *slot.borrow_mut() = hook);
}

/// Sets what receives the lines the runtime has to say while a model runs on
/// this thread, such as which GPU it uses, or `None` to have them written to the
/// standard error. A display that redraws the terminal must take them, or they
/// would break what it draws.
pub fn on_message(listener: Option<Listener>) {
    LISTENER.with(|slot| *slot.borrow_mut() = listener);
}

/// How far to show a task as being, after `done` steps of an `expected` number
/// that may turn out wrong.
///
/// It never decreases as `done` grows and never reaches 1: it is proportional up
/// to 80% of the expectation, then approaches the end ever more slowly.
pub fn estimated_fraction(done: f64, expected: f64) -> f64 {
    const LINEAR: f64 = 0.8;
    const REST: f64 = 1.0 - LINEAR;
    let at = done.max(0.0) / expected.max(1.0);
    if at <= LINEAR {
        at
    } else {
        // Continues with the same slope, and stays clear of 1 after rounding.
        (1.0 - REST * (-(at - LINEAR) / REST).exp()).min(0.995)
    }
}

/// How many of `width` cells of a bar a `fraction` fills.
pub fn filled_cells(fraction: f64, width: usize) -> usize {
    (fraction.clamp(0.0, 1.0) * width as f64) as usize
}

/// How far below and above the expected number of steps the real one is taken to
/// be, for [`time_left`]. Guesses have fallen short more than they overshot.
const SHORTEST: f64 = 0.7;
const LONGEST: f64 = 2.0;

/// The time left for a task, as a range such as `~1–2 min`, after `done` steps of
/// an `expected` number that may be wrong, each taking `seconds`. `None` once the
/// task has outrun even the longest guess.
pub fn time_left(done: f64, expected: f64, seconds: f64) -> Option<String> {
    let left = |total: f64| (total - done).max(0.0) * seconds;
    let (low, high) = (left(expected * SHORTEST), left(expected * LONGEST));
    if high <= 0.0 {
        return None;
    }
    // Whole seconds, rounded outward.
    let (low, high) = (low.floor() as u64, high.ceil() as u64);
    Some(if low == 0 {
        match high {
            ..90 => format!("up to ~{high} s"),
            _ => format!("up to ~{} min", high.div_ceil(60)),
        }
    } else if high < 90 {
        format!("~{low}–{high} s")
    } else if low < 60 {
        format!("~{low} s – {} min", high.div_ceil(60))
    } else {
        format!("~{}–{} min", low / 60, high.div_ceil(60))
    })
}

/// Tells the user a line, by way of the listener if there is one.
pub(crate) fn say(message: &str) {
    LISTENER.with(|slot| match slot.borrow_mut().as_mut() {
        Some(listener) => listener(message),
        None => eprintln!("{message}"),
    });
}

/// Does `work` without telling its operations to what [`on_operation`] set.
pub(crate) fn quietly<T>(work: impl FnOnce() -> T) -> T {
    let hook = HOOK.with(|slot| slot.borrow_mut().take());
    let done = work();
    HOOK.with(|slot| *slot.borrow_mut() = hook);
    done
}

pub(crate) fn operation_done() {
    HOOK.with(|slot| {
        if let Some(hook) = slot.borrow_mut().as_mut() {
            hook();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_left_is_a_range() {
        let after = |done, seconds| time_left(done, 20.0, seconds);
        assert_eq!(after(2.0, 1.0).as_deref(), Some("~12–38 s"));
        assert_eq!(after(2.0, 4.0).as_deref(), Some("~48 s – 3 min"));
        assert_eq!(after(2.0, 10.0).as_deref(), Some("~2–7 min"));
        // Past the shortest guess only the longest remains.
        assert_eq!(after(20.0, 1.0).as_deref(), Some("up to ~20 s"));
        assert_eq!(after(20.0, 7.0).as_deref(), Some("up to ~3 min"));
        assert_eq!(after(40.0, 7.0), None);
    }

    #[test]
    fn hands_messages_to_whoever_listens() {
        let heard = std::rc::Rc::new(RefCell::new(Vec::new()));
        let kept = heard.clone();
        on_message(Some(Box::new(move |message| {
            kept.borrow_mut().push(message.to_string());
        })));
        say("one");
        say("two");
        on_message(None);
        // Written to the standard error.
        say("three");
        assert_eq!(*heard.borrow(), ["one", "two"]);
    }

    #[test]
    fn bars_stay_within_their_width() {
        assert_eq!(filled_cells(-1.0, 8), 0);
        assert_eq!(filled_cells(0.5, 8), 4);
        assert_eq!(filled_cells(2.0, 8), 8);
        // An estimate never fills the last cell.
        assert!(filled_cells(estimated_fraction(1e9, 1.0), 28) < 28);
    }

    #[test]
    fn estimates_only_move_forward_and_never_finish() {
        let mut previous = 0.0;
        for step in 0..10_000 {
            let now = estimated_fraction(f64::from(step) / 10.0, 40.0);
            assert!(now >= previous && now < 1.0, "{step}: {now}");
            // No jumps where the two parts meet.
            assert!(now - previous < 0.003, "{step}");
            previous = now;
        }
        assert_eq!(estimated_fraction(20.0, 40.0), 0.5);
    }
}
