//! Every function the runtime exports, measured, and compared with the same
//! operation in other libraries:
//!
//! | backend  | what runs                                                    |
//! |----------|--------------------------------------------------------------|
//! | `ours`   | `runtime`, through the C ABI compiled models call       |
//! | `burn`   | Burn's tensor API, on its CPU backend                     |
//! | `candle` | Candle                                                       |
//! | `ort`    | ONNX Runtime, on a model of one node                         |
//! | `tract`  | tract, on the same model                                     |
//!
//! The shapes are those of `qwen3-tts:0.6b:base`, taken from its `.burn.mlir`
//! files and its driver. Where the model leaves a size open:
//!
//! - "decode" is one step of the talker: 1 new token after 256 cached ones;
//! - "prefill" is the talker reading a prompt of 128 tokens;
//! - "decoder" is the audio decoder's fixed chunk of 25 frames (2 s of audio);
//! - "speaker" is the speaker encoder on 3 s of audio (281 spectrogram frames).
//!
//! The data is synthetic and the same in every run. Every library computes each
//! scenario once before it is measured, and its results are compared with the
//! runtime's.
//!
//! ```sh
//! just bench                                # everything
//! just bench matmul                         # names containing "matmul"
//! BENCH_BACKENDS=ours,ort just bench        # some libraries only
//! ```
//!
//! - `BENCH_SECONDS` sets how long each measurement is sampled (default 1).
//! - `BENCH_THREADS` sets the threads of ONNX Runtime and Candle (default 1, as
//!   the runtime and tract use one).
//!
//! The comparison is printed and written to `target/ops-comparison.md`. Every
//! run is also added to `target/results/ops.csv`, one row per measurement, with
//! the commit it measured. micromeasure saves every run as well and compares it
//! with the last one.

mod backends;
mod data;
mod harness;
mod history;
/// The ONNX schema, as the compiler declares it.
#[path = "../../../crates/onnxtore/src/onnx.rs"]
#[allow(dead_code)]
mod proto;
mod report;
mod scenario;
mod scenarios;

use std::path::Path;
use std::time::Duration;

use micromeasure::{
    BenchmarkMainOptions, BenchmarkRuntimeOptions, benchmark_options_with_default_suite,
    run_benchmark_main,
};

/// The number in the environment variable `name`, or `default`.
fn setting<T: std::str::FromStr>(name: &str, default: T) -> T {
    match std::env::var(name) {
        Ok(value) => value
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a number")),
        Err(_) => default,
    }
}

fn main() {
    let seconds: f64 = setting("BENCH_SECONDS", 1.0);
    let threads: usize = setting("BENCH_THREADS", 1).max(1);
    // Candle sizes its thread pool from this.
    // SAFETY: no other thread exists yet.
    unsafe { std::env::set_var("RAYON_NUM_THREADS", threads.to_string()) };

    let options = BenchmarkMainOptions {
        runtime: BenchmarkRuntimeOptions {
            warm_up_duration: Duration::from_secs_f64(seconds / 5.0),
            benchmark_duration: Duration::from_secs_f64(seconds),
            min_samples: 10,
            max_samples: 50,
        },
        ..BenchmarkMainOptions::default()
    };
    let options = benchmark_options_with_default_suite(options, env!("CARGO_CRATE_NAME"));

    let run = history::Run::start(threads, seconds);
    let scenarios = scenarios::all();
    let backends = backends::all(threads);
    let mut entries = Vec::new();
    let report = run_benchmark_main(options, |runner| {
        entries = harness::run(runner, &scenarios.0, &backends);
    });
    if entries.is_empty() {
        println!("Nothing matches the filter.");
        return;
    }

    let comparison = report::markdown(&entries, &report, threads);
    println!("\n{comparison}");
    let target = Path::new(env!("CARGO_MANIFEST_DIR")).join("target");
    let path = target.join("ops-comparison.md");
    match std::fs::create_dir_all(&target).and_then(|()| std::fs::write(&path, comparison)) {
        Ok(()) => println!("Comparison written to {}", path.display()),
        Err(error) => println!("Could not write {}: {error}", path.display()),
    }
    let path = target.join("results").join("ops.csv");
    match history::append(&path, &run, &entries, &report) {
        Ok(()) => println!("{} rows added to {}", entries.len(), path.display()),
        Err(error) => println!("Could not add to {}: {error}", path.display()),
    }
}
