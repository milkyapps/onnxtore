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
    name == runtime::MATMUL.name || name == runtime::MATMUL_NBITS.name
}

/// Whether the GPU is to run the operation `name`, on operands and results of
/// these types, `attribute` giving the values of its attributes:
///
/// - an element-wise operation on `f32` tensors of known rank;
/// - a matrix product of such tensors that are matrices, possibly in batches;
/// - a product by 4 bit quantized weights, without a bias;
/// - the softmax of an `f32` tensor along one of its axes.
pub fn supports<'a>(
    name: &str,
    operands: &[&str],
    results: &[&str],
    attribute: impl Fn(&str) -> Option<&'a str>,
) -> bool {
    // An `f32` tensor of at least this many dimensions.
    let float = |t: &str, rank: usize| rank_of(t, "f32").is_some_and(|n| n >= rank);
    let all = |rank| operands.iter().chain(results).all(|t| float(t, rank));
    if name == runtime::MATMUL_NBITS.name {
        let &[a, weights, scales, zeros, bias] = operands else {
            return false;
        };
        let bytes = |t| rank_of(t, "ui8").is_some();
        return attribute("bits") == Some("4 : i64")
            && float(a, 1)
            && bytes(weights)
            && float(scales, 0)
            && (zeros == "none" || bytes(zeros))
            && bias == "none"
            && results.iter().all(|t| float(t, 1));
    }
    if name == runtime::MATMUL.name {
        all(2)
    } else if name == runtime::SOFTMAX.name {
        let rank = operands.first().and_then(|t| rank_of(t, "f32"));
        all(1)
            && rank
                .zip(attribute("axis"))
                .is_some_and(|(rank, axis)| axis_from_start(axis, rank).is_some())
    } else {
        ELEMENTWISE.iter().any(|def| def.name == name) && all(0)
    }
}

/// An axis attribute such as `-1 : i64`, which counts from the end if negative,
/// as one counted from the start of `rank` dimensions.
pub fn axis_from_start(attribute: &str, rank: usize) -> Option<usize> {
    let axis: i64 = attribute.strip_suffix(" : i64")?.parse().ok()?;
    let rank = i64::try_from(rank).ok()?;
    let axis = if axis < 0 {
        axis.checked_add(rank)?
    } else {
        axis
    };
    usize::try_from(axis).ok().filter(|_| axis < rank)
}

/// The number of dimensions of `tensor<f32>`, `tensor<?x4xf32>` and the like,
/// if their element type is `element`.
fn rank_of(r#type: &str, element: &str) -> Option<usize> {
    let inside = r#type.strip_prefix("tensor<")?.strip_suffix('>')?;
    let mut parts = inside.rsplit('x');
    (parts.next() == Some(element) && !inside.starts_with('*')).then(|| parts.count())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supports_products_and_elementwise_operations_on_f32() {
        // The last type is that of the result.
        let supported = |name, types: &[&str]| {
            let (result, operands) = types.split_last().unwrap();
            supports(name, operands, &[result], |_| None)
        };
        let matrix = "tensor<?x4xf32>";
        assert!(supported("runtime.matmul", &[matrix, matrix, matrix]));
        assert!(supported("runtime.add", &["tensor<f32>", matrix, matrix]));
        let vector = "tensor<4xf32>";
        assert!(supported("runtime.add", &[vector, vector, vector]));
        // A product with a vector is left to the CPU.
        assert!(!supported("runtime.matmul", &[vector, matrix, vector]));
        for name in ["runtime.layer_norm", "func.call"] {
            assert!(!supported(name, &[matrix, matrix]), "{name}");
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

    #[test]
    fn supports_softmax_along_an_axis_there_is() {
        let cube = "tensor<2x?x4xf32>";
        let supported = |axis: &str, operand: &str| {
            let attribute = |name: &str| (name == "axis").then_some(axis);
            supports("runtime.softmax", &[operand], &[operand], attribute)
        };
        for axis in ["0 : i64", "2 : i64", "-1 : i64", "-3 : i64"] {
            assert!(supported(axis, cube), "{axis}");
        }
        for axis in ["3 : i64", "-4 : i64", "1"] {
            assert!(!supported(axis, cube), "{axis}");
        }
        for operand in ["tensor<f32>", "tensor<2xf16>", "tensor<*xf32>"] {
            assert!(!supported("0 : i64", operand), "{operand}");
        }
        assert!(!supports("runtime.softmax", &[cube], &[cube], |_| None));
        assert_eq!(axis_from_start("-2 : i64", 3), Some(1));
    }

    #[test]
    fn supports_products_by_four_bit_weights() {
        let a = "tensor<1x?x32xf32>";
        let bytes = "tensor<8x1x16xui8>";
        let scales = "tensor<8xf32>";
        let result = "tensor<1x?x8xf32>";
        let supported = |operands: [&str; 5], bits: &str| {
            let attribute = |name: &str| (name == "bits").then_some(bits);
            supports("runtime.matmul_nbits", &operands, &[result], attribute)
        };
        let four = "4 : i64";
        assert!(supported([a, bytes, scales, bytes, "none"], four));
        assert!(supported([a, bytes, scales, "none", "none"], four));
        // Other widths, zero points as `f32`, a bias and other element types.
        assert!(!supported([a, bytes, scales, bytes, "none"], "8 : i64"));
        assert!(!supported([a, bytes, scales, scales, "none"], four));
        assert!(!supported([a, bytes, scales, bytes, scales], four));
        assert!(!supported([bytes, bytes, scales, bytes, "none"], four));
        assert!(!supported([a, scales, scales, bytes, "none"], four));
    }
}
