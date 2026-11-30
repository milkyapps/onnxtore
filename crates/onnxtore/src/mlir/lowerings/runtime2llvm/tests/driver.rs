//! The modules of drivers, linked and run with stand-ins for their models and
//! for the program.

use super::*;
use crate::mlir::ast::Module;
use crate::mlir::link::link;
use crate::mlir::opt::OptManager;
use crate::weights::{self, Weight};
use ::runtime::Runtime;
use std::{env, process};

/// A code predictor whose scores are its weight, whatever it is given.
const PREDICTOR: &str = r#"module attributes {runtime.weights = "predictor.safetensors"} {
  func.func @main_graph(%arg0: tensor<?x1024xf32>, %arg1: tensor<?x16xi64>) -> (tensor<?x15x2048xf32>) {
    %0 = "runtime.weight"() {name = "scores"} : () -> tensor<?x15x2048xf32>
    "func.return"(%0) : (tensor<?x15x2048xf32>) -> ()
  }
}
"#;

#[test]
fn qwen_picks_each_code_from_its_own_head() {
    let directory = env::temp_dir().join(format!("onnxtore-driver-{}", process::id()));
    fs::create_dir_all(&directory).unwrap();
    // Each score of head `h` is `h`.
    let path = directory.join("predictor.safetensors");
    let scores = Weight {
        name: "scores".into(),
        element: "f32",
        shape: vec![1, 15, 2048],
        bytes: (0..15)
            .flat_map(|head| std::iter::repeat_n((head as f32).to_le_bytes(), 2048))
            .flatten()
            .collect(),
    };
    weights::write(&path, vec![scores]).unwrap();
    let mut runtime = Runtime::default();
    runtime.load_weights(&path).unwrap();

    let source = crate::catalog::module("qwen3-tts-0.6b-base", "qwen").unwrap();
    let predictor = ("code_predictor".into(), Module::parse(PREDICTOR).unwrap());
    let linked = link(Module::parse(source).unwrap(), vec![predictor]).unwrap();
    let apart = linked.to_string();
    let input = directory.join("qwen.runtime.mlir");
    fs::write(&input, &apart).unwrap();
    let output = OptManager::default()
        .run(&input, &directory.join("dump"), &|_| ())
        .unwrap();
    let optimized = fs::read_to_string(output).unwrap();
    fs::remove_dir_all(directory).unwrap();

    // The first code, then for each other position its head, as the stand-in
    // for the program tells them: a hundred times the score, and the position.
    let mut frame = [0; 16];
    frame[0] = 7;
    for (position, code) in frame.iter_mut().enumerate().skip(1) {
        *code = 100 * (position as i64 - 1) + position as i64;
    }
    for module in [apart, optimized] {
        let text = lower_text(&module).unwrap();
        verify(&text);
        // A take and a write for each of the fifteen.
        assert_eq!(operations(&text), 15 * 2);
        let hidden = Tensor::from_f32(&[1, 1024], &[0.0; 1024]);
        let mut begun = [0; 16];
        begun[0] = 7;
        let begun = Tensor::from_i64(&[1, 16], &begun);
        let results = run_with(&mut runtime, &module, &[&hidden, &begun], 1);
        assert_eq!(results[0].dims(), [1, 16]);
        assert_eq!(results[0].to_i64().unwrap(), frame);
        nothing_leaked(&[&hidden, &begun], &results);
    }
}
