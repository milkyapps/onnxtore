use super::*;
use std::collections::HashSet;
use std::fs;

use crate::mlir::opt::OptManager;

/// A module around `body`, as the `onnx` writer lays it out (after the header).
fn module(opset: i64, body: &str) -> String {
    format!(
        r#"module attributes {{
  onnx.ir_version = 9 : si64,
  onnx.opset_import = [{{domain = "", version = {opset} : si64}}]
}} {{
  func.func @main_graph(%arg0: tensor<?x1x8xf32> {{onnx.name = "x", onnx.dim_params = ["b", "", ""]}}) -> (tensor<*x!onnx.unknown> {{onnx.name = "y"}}) {{
{body}
  }}
}}
"#
    )
}

fn lower_text(text: &str) -> Result<String> {
    let mut out = Vec::new();
    lower_module(text.as_bytes(), &mut out)?;
    Ok(String::from_utf8(out)?)
}

const BODY: &str = r#"    %0 = "onnx.Constant"() {onnx.output_names = ["w"], value = dense<"0x0000803F"> : tensor<1x1x1xf32>} : () -> tensor<1x1x1xf32>
    %1 = "onnx.Conv"(%arg0, %0) {onnx.output_names = ["c"], onnx_node_name = "/c", group = 1 : si64, kernel_shape = [1], auto_pad = "NOTSET"} : (tensor<?x1x8xf32>, tensor<1x1x1xf32>) -> tensor<*x!onnx.unknown>
    %2 = "onnx.Cast"(%1) {onnx.output_names = ["d"], to = 10 : si64} : (tensor<*x!onnx.unknown>) -> tensor<*x!onnx.unknown>
    %3 = "onnx.Clip"(%2) {onnx.output_names = ["y"]} : (tensor<*x!onnx.unknown>) -> tensor<*x!onnx.unknown>
    "onnx.Return"(%3) : (tensor<*x!onnx.unknown>) -> ()"#;

#[test]
fn lowers_and_fills_defaults() {
    let text = lower_text(&module(20, BODY)).unwrap();
    let expected = r#"module {
  func.func @main_graph(%arg0: tensor<?x1x8xf32> {runtime.name = "x", runtime.dim_params = ["b", "", ""]}) -> (tensor<*x!runtime.unknown> {runtime.name = "y"}) {
    %0 = "runtime.constant"() {value = dense<"0x0000803F"> : tensor<1x1x1xf32>} : () -> tensor<1x1x1xf32>
    %none = "runtime.none"() : () -> none
    %1 = "runtime.conv"(%arg0, %0, %none) {strides = [1], pads = [0, 0], dilations = [1], group = 1 : i64} : (tensor<?x1x8xf32>, tensor<1x1x1xf32>, none) -> tensor<*x!runtime.unknown>
    %2 = "runtime.cast"(%1) {dtype = f16} : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
    %3 = "runtime.clamp"(%2, %none, %none) : (tensor<*x!runtime.unknown>, none, none) -> tensor<*x!runtime.unknown>
    "func.return"(%3) : (tensor<*x!runtime.unknown>) -> ()
  }
}
"#;
    assert_eq!(text, expected);
}

#[test]
fn keeps_references_to_weights() {
    let body = BODY.replace(
        r#"value = dense<"0x0000803F"> : tensor<1x1x1xf32>"#,
        r#"weight = "w""#,
    );
    let text = module(20, &body).replace(
        "  onnx.opset_import",
        "  onnx.weights = \"m.safetensors\",\n  onnx.opset_import",
    );
    let text = lower_text(&text).unwrap();
    assert!(text.starts_with("module attributes {runtime.weights = \"m.safetensors\"} {\n"));
    assert!(text.contains(r#"%0 = "runtime.weight"() {name = "w"} : () -> tensor<1x1x1xf32>"#));
}

#[test]
fn skips_the_group_index_of_quantized_matmul() {
    let lower = |index_type: &str| {
        let body = format!(
            r#"    %0 = "onnx.NoValue"() {{value}} : () -> none
    %1 = "onnx.Custom"(%arg0, %arg0, %arg0, %0, %0, %arg0) {{domain_name = "com.microsoft", function_name = "MatMulNBits", K = 8 : si64, N = 1 : si64, block_size = 16 : si64}} : (tensor<8xf32>, tensor<8xf32>, tensor<8xf32>, none, {index_type}, tensor<1xf32>) -> tensor<1xf32>
    "onnx.Return"(%1) : (tensor<1xf32>) -> ()"#
        );
        lower_text(&module(20, &body))
    };
    let text = lower("none").unwrap();
    assert!(text.contains(r#""runtime.matmul_nbits"(%arg0, %arg0, %arg0, %0, %arg0)"#));
    assert!(lower("tensor<1xi32>").is_err());
}

#[test]
fn rejects_what_it_does_not_understand() {
    let cases = [
        BODY.replace("onnx.Clip", "onnx.Mystery"),
        BODY.replace("to = 10 : si64", "to = 10 : si64, extra = 1 : si64"),
        BODY.replace(r#""NOTSET""#, r#""SAME_UPPER""#),
        BODY.replace(", to = 10 : si64", ""),
        BODY.lines().take(4).collect::<Vec<_>>().join("\n"),
    ];
    for body in cases {
        assert!(lower_text(&module(20, &body)).is_err(), "{body}");
    }
    assert!(lower_text(&module(11, BODY)).is_err());
    // A carried attribute is still checked: a `dim_params` that is not a list.
    let bad_dims = module(20, BODY).replace(
        r#"onnx.dim_params = ["b", "", ""]"#,
        r#"onnx.dim_params = 1 : si64"#,
    );
    assert!(lower_text(&bad_dims).is_err(), "{bad_dims}");
}

#[test]
fn every_operation_has_a_source() {
    // And each default is a valid value for the attribute it fills.
    let operators = "NoValue Constant Weight ConstantOfShape Add Sub Mul Div Pow Max Neg Reciprocal Sqrt \
        Log Sin Cos Equal Less LessOrEqual And Where Clip Cast Relu Sigmoid Tanh Elu Gelu Softmax \
        ReduceMean ReduceSum ArgMin Shape Reshape Transpose Squeeze Unsqueeze Expand Tile Concat \
        Split Slice Pad Gather GatherND ScatterND Range MatMul Conv ConvTranspose \
        LayerNormalization STFT com.microsoft.MatMulNBits com.microsoft.GatherBlockQuantized";
    let mut reached = HashSet::new();
    for operator in operators.split_whitespace() {
        let def = target(operator).unwrap_or_else(|| panic!("{operator}"));
        reached.insert(def.name);
        for attribute in def.attributes {
            if let Some(value) = default(operator, attribute.name) {
                assert!(!value.ends_with("si64"), "{operator} {value}");
            }
        }
    }
    // The rest are the dialect's own, which no ONNX operator lowers to.
    let own = [&runtime::UPDATE_SLICE];
    for def in own {
        assert!(!reached.contains(def.name), "{}", def.name);
    }
    assert_eq!(reached.len() + own.len(), runtime::all().count());
}

#[test]
fn writes_beside_the_input() {
    let directory = std::env::temp_dir().join(format!("onnxtore-runtime-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let input = directory.join("m.onnx.mlir");
    fs::write(&input, module(20, BODY)).unwrap();
    lower(&input, &|_| ()).unwrap();
    let text = fs::read_to_string(directory.join("m.runtime.mlir")).unwrap();
    assert!(text.starts_with("module"), "{text}");
    fs::write(&input, "module {}").unwrap();
    assert!(lower(&input, &|_| ()).is_err());
    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn carries_dim_params_to_results_too() {
    let text = module(20, BODY).replace(
        r#"tensor<*x!onnx.unknown> {onnx.name = "y"}"#,
        r#"tensor<*x!onnx.unknown> {onnx.name = "y", onnx.dim_params = ["c"]}"#,
    );
    let text = lower_text(&text).unwrap();
    assert!(
        text.contains(
            r#"(tensor<*x!runtime.unknown> {runtime.name = "y", runtime.dim_params = ["c"]})"#
        ),
        "{text}"
    );
}

/// The model's dimension names reach the passes under their ONNX names: `b`,
/// the `dim_param` the fixture gives the unknown dimension of `%arg0`, is the
/// symbol the `infer` pass reports for it; only dimensions the model left
/// unnamed fall back to synthesized names.
#[test]
fn dim_param_names_reach_the_passes() {
    let directory = std::env::temp_dir().join(format!("onnxtore-names-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let input = directory.join("m.onnx.mlir");
    fs::write(&input, module(20, BODY)).unwrap();
    lower(&input, &|_| ()).unwrap();
    let runtime = directory.join("m.runtime.mlir");
    let lowered = fs::read_to_string(&runtime).unwrap();
    assert!(
        lowered.contains(
            r#"%arg0: tensor<?x1x8xf32> {runtime.name = "x", runtime.dim_params = ["b", "", ""]}"#
        ),
        "{lowered}"
    );
    let dump = directory.join("dump");
    OptManager::default()
        .debug(true)
        .run(&runtime, &dump, &|_| ())
        .unwrap();
    // `infer`, the fourth pass.
    let diff = fs::read_to_string(dump.join("00004.diff")).unwrap();
    assert!(diff.contains("shape(%arg0) = [b, 1, 8]"), "{diff}");
    fs::remove_dir_all(&directory).unwrap();
}
