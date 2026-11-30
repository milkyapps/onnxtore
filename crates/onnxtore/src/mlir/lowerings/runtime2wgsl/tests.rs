use naga::valid::{Capabilities, ValidationFlags, Validator};

use super::*;
use crate::mlir::parse;

#[test]
fn the_shaders_are_valid() {
    let module = naga::front::wgsl::parse_str(MATMUL.shader)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(MATMUL.shader)));
    // Nothing beyond what every GPU has.
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(MATMUL.shader)));
    let [entry] = module.entry_points.as_slice() else {
        panic!("expected one entry point");
    };
    assert_eq!(entry.name, "main");
    // The tile follows from the workgroup, each invocation doing four columns.
    let [columns, rows, 1] = entry.workgroup_size else {
        panic!("expected a flat workgroup");
    };
    assert_eq!(MATMUL.tile, [i64::from(rows), 4 * i64::from(columns)]);
}

/// The kernel for a matrix product of `%arg0` and `%arg1` of these types.
fn product(a: &str, b: &str) -> Option<Kernel> {
    let line = format!("%0 = \"runtime.matmul\"(%arg0, %arg1) : ({a}, {b}) -> tensor<?x?xf32>");
    let arguments = ["%arg0", "%arg1"].map(String::from);
    kernel(&parse::op(&line).unwrap(), &arguments)
}

#[test]
fn covers_products_with_a_matrix_on_the_right() {
    for a in [
        "tensor<2x3xf32>",
        "tensor<?x?x512xf32>",
        "tensor<1x25x512xf32>",
    ] {
        assert_eq!(product(a, "tensor<512x1024xf32>"), Some(MATMUL), "{a}");
    }
    let matrix = "tensor<?x?xf32>";
    for (a, b) in [
        // A vector on either side, and a batch of matrices on the right.
        ("tensor<3xf32>", matrix),
        (matrix, "tensor<3xf32>"),
        (matrix, "tensor<2x?x?xf32>"),
        // Not `f32`, or of unknown rank.
        ("tensor<2x3xf16>", matrix),
        (matrix, "tensor<*xf32>"),
    ] {
        assert_eq!(product(a, b), None, "{a} {b}");
    }
}

#[test]
fn covers_only_the_arguments_in_order() {
    let kernel_of = |operands: &str, arguments: &[&str]| {
        let line = format!(
            "%0 = \"runtime.matmul\"({operands}) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>"
        );
        let arguments: Vec<String> = arguments.iter().map(|a| a.to_string()).collect();
        kernel(&parse::op(&line).unwrap(), &arguments)
    };
    assert!(kernel_of("%arg0, %arg1", &["%arg0", "%arg1"]).is_some());
    assert!(kernel_of("%arg1, %arg0", &["%arg0", "%arg1"]).is_none());
    // One argument read twice.
    assert!(kernel_of("%arg0, %arg0", &["%arg0"]).is_none());
    let add = parse::op(
        "%0 = \"runtime.add\"(%arg0, %arg1) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>",
    )
    .unwrap();
    assert!(kernel(&add, &["%arg0".into(), "%arg1".into()]).is_none());
}
