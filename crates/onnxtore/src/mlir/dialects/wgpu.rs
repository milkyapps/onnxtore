//! What of the `runtime` dialect is meant for the GPU.
//!
//! A function carrying [`TARGET`] holds only operations [`supports`] accepts:
//! the `outline` pass makes such functions, and the lowering to WGSL
//! ([`runtime2wgsl`](crate::mlir::lowerings::runtime2wgsl)) is to accept all of
//! it. So far it covers some matrix products; the other functions are compiled
//! for the CPU only.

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
/// `types`: a matrix product or an element-wise operation, on `f32` tensors of
/// known rank.
pub fn supports<'a>(name: &str, mut types: impl Iterator<Item = &'a str>) -> bool {
    (is_matrix_product(name) || ELEMENTWISE.iter().any(|def| def.name == name))
        && types.all(is_ranked_f32)
}

/// `tensor<f32>`, `tensor<?x4xf32>` and the like.
fn is_ranked_f32(r#type: &str) -> bool {
    r#type
        .strip_prefix("tensor<")
        .and_then(|t| t.strip_suffix('>'))
        .is_some_and(|t| !t.starts_with('*') && t.rsplit('x').next() == Some("f32"))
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
