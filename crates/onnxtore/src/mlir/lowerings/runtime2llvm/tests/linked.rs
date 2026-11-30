//! Linked modules give what their parts give, each with its own weights.

use super::*;
use crate::mlir::ast::Module;
use crate::mlir::link::link;
use crate::weights::{self, Weight};
use ::runtime::Runtime;
use std::{env, process};

/// A model adding its weight `w` to its input, through a private function which
/// both models of the test call `sum`.
fn model(file: &str) -> String {
    format!(
        r#"module attributes {{runtime.weights = "{file}"}} {{
  func.func private @sum(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> (tensor<2xf32>) {{
    %0 = "runtime.add"(%arg0, %arg1) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%0) : (tensor<2xf32>) -> ()
  }}
  func.func @main_graph(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {{
    %0 = "runtime.weight"() {{name = "w"}} : () -> tensor<2xf32>
    %1 = "func.call"(%arg0, %0) {{callee = @sum}} : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%1) : (tensor<2xf32>) -> ()
  }}
}}
"#
    )
}

/// Three times the first model, then the second.
const MAIN: &str = r#"module {
  func.func private @first(tensor<2xf32>) -> (tensor<2xf32>)
  func.func private @second(tensor<2xf32>) -> (tensor<2xf32>)
  func.func @main_graph(%arg0: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
    %0 = "arith.constant"() {value = 0 : index} : () -> index
    %1 = "arith.constant"() {value = 3 : index} : () -> index
    %2 = "arith.constant"() {value = 1 : index} : () -> index
    %3 = "scf.for"(%0, %1, %2, %arg0) ({
    ^bb0(%i: index, %x: tensor<2xf32>):
      %4 = "func.call"(%x) {callee = @first} : (tensor<2xf32>) -> tensor<2xf32>
      "scf.yield"(%4) : (tensor<2xf32>) -> ()
    }) : (index, index, index, tensor<2xf32>) -> (tensor<2xf32>)
    %5 = "func.call"(%3) {callee = @second} : (tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%3, %5) : (tensor<2xf32>, tensor<2xf32>) -> ()
  }
}
"#;

/// A runtime holding a file for each model, both with a tensor `w`.
fn runtime() -> Runtime {
    let directory = env::temp_dir().join(format!("onnxtore-linked-{}", process::id()));
    fs::create_dir_all(&directory).unwrap();
    let mut runtime = Runtime::default();
    for (file, values) in [
        ("first.safetensors", [1.0f32, 2.0]),
        ("second.safetensors", [100.0, 200.0]),
    ] {
        let path = directory.join(file);
        let weight = Weight {
            name: "w".into(),
            element: "f32",
            shape: vec![2],
            bytes: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        weights::write(&path, vec![weight]).unwrap();
        runtime.load_weights(&path).unwrap();
    }
    fs::remove_dir_all(directory).unwrap();
    runtime
}

#[test]
fn linked_models_give_what_they_gave_apart() {
    let (first, second) = (model("first.safetensors"), model("second.safetensors"));
    let models = [("first", &first), ("second", &second)]
        .map(|(name, text)| (name.to_string(), Module::parse(text).unwrap()));
    let linked = link(Module::parse(MAIN).unwrap(), models.into()).unwrap();
    let linked = linked.to_string();

    let text = lower_text(&linked).unwrap();
    verify(&text);
    // One line for each weights file, and the additions of four calls.
    for file in ["first", "second"] {
        let line = format!("weights\\09{file}.safetensors\\0A");
        assert_eq!(text.matches(&line).count(), 1, "{text}");
    }
    assert_eq!(operations(&text), 4);

    let mut runtime = runtime();
    let input = Tensor::from_f32(&[2], &[0.5, 0.25]);
    let mut apart = input.clone();
    for _ in 0..3 {
        apart = run_with(&mut runtime, &first, &[&apart], 1).remove(0);
    }
    let then = run_with(&mut runtime, &second, &[&apart], 1).remove(0);
    let together = run_with(&mut runtime, &linked, &[&input], 2);
    assert_eq!(together[0].to_f32().unwrap(), apart.to_f32().unwrap());
    assert_eq!(together[1].to_f32().unwrap(), then.to_f32().unwrap());
    assert_eq!(together[1].to_f32().unwrap(), [103.5, 206.25]);
}
