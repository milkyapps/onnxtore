//! The libraries that run the scenarios.

mod burn;
mod candle;
mod onnx;
mod ort;
mod ours;
mod tract;

use std::hint::black_box;
use std::rc::Rc;

use crate::data::Data;
use crate::scenario::Scenario;

/// Why a library does not run a scenario.
pub type Result<T> = std::result::Result<T, String>;

/// A scenario made ready for one library.
pub struct Prepared {
    /// Runs the operation that many times, disposing of each result inside the
    /// loop, as a compiled model releases a tensor right after its last use.
    pub call: Rc<dyn Fn(usize)>,
    /// Runs it once and reads its results, to compare them. Empty for the
    /// scenarios that have nothing to compare.
    pub output: Box<dyn Fn() -> Result<Vec<Data>>>,
}

impl Prepared {
    /// `run` performs the operation; `read` copies its results out.
    pub fn new<O: 'static>(
        run: impl Fn() -> Result<O> + 'static,
        read: impl Fn(O) -> Result<Vec<Data>> + 'static,
    ) -> Self {
        let run = Rc::new(run);
        let again = run.clone();
        Self {
            call: Rc::new(move |times| {
                for _ in 0..times {
                    // It ran once while being checked, so it does not fail here.
                    drop(black_box(run().expect("an operation that ran before")));
                }
            }),
            output: Box::new(move || read(again()?)),
        }
    }
}

pub trait Backend {
    fn name(&self) -> &'static str;

    /// `expected` holds the runtime's results, for the libraries that have to be
    /// told the types and shapes of the outputs. It is empty while the runtime
    /// itself is prepared.
    fn prepare(&self, scenario: &Scenario, inputs: &[Data], expected: &[Data]) -> Result<Prepared>;
}

/// The runtime under test, which is also the reference for the others.
pub const OURS: &str = "ours";

/// Every backend, `ours` first.
pub fn all(threads: usize) -> Vec<Box<dyn Backend>> {
    vec![
        Box::new(ours::Ours),
        Box::new(burn::Burn),
        Box::new(candle::Candle),
        Box::new(ort::Ort::new(threads)),
        Box::new(tract::Tract),
    ]
}

/// What a backend says of an operation it has no counterpart for.
pub fn unsupported<T>() -> Result<T> {
    Err("no counterpart".into())
}
