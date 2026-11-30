//! What of the `runtime` dialect is meant for the GPU.
//!
//! A function carrying [`TARGET`] holds only operations [`supports`] accepts:
//! the `outline` pass makes such functions, and the lowering to WGSL
//! ([`runtime2wgsl`](crate::mlir::lowerings::runtime2wgsl)) has a shader for
//! each of those, and fails on anything else.

use crate::mlir::dialects::runtime::{self, OpDef};

/// The function attribute marking a function for the GPU: its name and value.
pub const TARGET: (&str, &str) = ("runtime.target", "\"wgpu\"");

/// Operations computing each element from those at the same position of the
/// operands, broadcast together.
const ELEMENTWISE: &[&OpDef] = &[
    &runtime::ADD,
    &runtime::SUB,
    &runtime::MUL,
    &runtime::DIV,
    &runtime::NEG,
    &runtime::RECIP,
    &runtime::SQRT,
    &runtime::RELU,
    &runtime::SIGMOID,
    &runtime::TANH,
    &runtime::ELU,
    &runtime::GELU,
];

/// Whether the operation `name` is a matrix product, which functions for the
/// GPU are formed around.
pub fn is_matrix_product(name: &str) -> bool {
    name == runtime::MATMUL.name
}

/// Whether the GPU is to run the operation `name`, on operands and results of
/// `types`: an element-wise operation on `f32` tensors of known rank, or such a
/// matrix product of matrices, possibly in batches.
pub fn supports<'a>(name: &str, mut types: impl Iterator<Item = &'a str>) -> bool {
    // The fewest dimensions a tensor may have.
    let rank = if is_matrix_product(name) {
        2
    } else if ELEMENTWISE.iter().any(|def| def.name == name) {
        0
    } else {
        return false;
    };
    types.all(|t| rank_of_f32(t).is_some_and(|n| n >= rank))
}

/// The number of dimensions of `tensor<f32>`, `tensor<?x4xf32>` and the like.
fn rank_of_f32(r#type: &str) -> Option<usize> {
    let inside = r#type.strip_prefix("tensor<")?.strip_suffix('>')?;
    let mut parts = inside.rsplit('x');
    (parts.next() == Some("f32") && !inside.starts_with('*')).then(|| parts.count())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supports_products_and_elementwise_operations_on_f32() {
        let supported = |name, types: &[&str]| supports(name, types.iter().copied());
        let matrix = "tensor<?x4xf32>";
        assert!(supported("runtime.matmul", &[matrix, matrix, matrix]));
        assert!(supported("runtime.add", &["tensor<f32>", matrix, matrix]));
        let vector = "tensor<4xf32>";
        assert!(supported("runtime.add", &[vector, vector, vector]));
        // A product with a vector is left to the CPU.
        assert!(!supported("runtime.matmul", &[vector, matrix, vector]));
        for name in ["runtime.softmax", "runtime.matmul_nbits", "func.call"] {
            assert!(!supported(name, &[matrix]), "{name}");
        }
        for other in [
            "tensor<2xf16>",
            "tensor<2xbf16>",
            "tensor<2xi64>",
            "tensor<*xf32>",
            "tensor<2x!runtime.unknown>",
            "none",
        ] {
            assert!(!supported("runtime.add", &[matrix, other]), "{other}");
        }
    }
}
