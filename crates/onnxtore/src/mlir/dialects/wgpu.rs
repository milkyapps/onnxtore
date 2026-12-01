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
/// - the softmax of an `f32` tensor along one of its axes;
/// - a `permute` of an `f32` tensor, and a `reshape` of one;
/// - the mean of an `f32` tensor along one axis;
/// - a `slice`, an `expand`, a `squeeze_dims` of given axes or an
///   `unsqueeze_dims` of an `f32` tensor, and a `take` from one at indices of
///   one dimension at most;
/// - the `cat` of two `f32` tensors along an axis along which both have a size
///   known not to be zero: an empty one has no buffer.
///
/// The runtime also declines a `take` of indices not following one another,
/// and copies of no elements, which it learns of only when running.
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
    // Shapes, axes and indices, which the runtime reads when running.
    let vector = |t: &str| rank_of(t, "i64") == Some(1);
    let floats = |rank| results.iter().all(|t| float(t, rank));
    // No result of a copy is to be empty.
    let empty = |t: &&str| t.contains("<0x") || t.contains("x0x");
    let copies = |a: &str| float(a, 1) && floats(0) && !results.iter().any(empty);
    if name == runtime::SLICE.name {
        let &[a, starts, ends, axes, steps] = operands else {
            return false;
        };
        let optional = |t| t == "none" || vector(t);
        copies(a) && vector(starts) && vector(ends) && optional(axes) && optional(steps)
    } else if name == runtime::TAKE.name {
        let &[a, indices] = operands else {
            return false;
        };
        let rank = rank_of(a, "f32");
        copies(a)
            && rank_of(indices, "i64").is_some_and(|n| n <= 1)
            && rank
                .zip(attribute("axis"))
                .is_some_and(|(rank, axis)| axis_from_start(axis, rank).is_some())
    } else if name == runtime::EXPAND.name {
        matches!(operands, &[a, shape] if copies(a) && vector(shape))
    } else if name == runtime::UNSQUEEZE.name || name == runtime::SQUEEZE.name {
        matches!(operands, &[a, axes] if float(a, 0) && vector(axes) && floats(0))
    } else if name == runtime::CAT.name {
        let &[a, b] = operands else {
            return false;
        };
        let along = || {
            let rank = rank_of(a, "f32")?;
            (rank_of(b, "f32")? == rank).then_some(())?;
            let axis = axis_from_start(attribute("axis")?, rank)?;
            [a, b]
                .iter()
                .all(|t| size(t, axis).is_some_and(|n| n > 0))
                .then_some(())
        };
        floats(1) && along().is_some()
    } else if name == runtime::MATMUL.name {
        all(2)
    } else if name == runtime::SOFTMAX.name {
        let rank = operands.first().and_then(|t| rank_of(t, "f32"));
        all(1)
            && rank
                .zip(attribute("axis"))
                .is_some_and(|(rank, axis)| axis_from_start(axis, rank).is_some())
    } else if name == runtime::PERMUTE.name {
        let rank = operands.first().and_then(|t| rank_of(t, "f32"));
        all(0)
            && rank
                .zip(attribute("perm"))
                .is_some_and(|(rank, perm)| permutation(perm, rank).is_some())
    } else if name == runtime::RESHAPE.name {
        let &[a, shape] = operands else {
            return false;
        };
        float(a, 0)
            && rank_of(shape, "i64") == Some(1)
            && matches!(attribute("allowzero"), Some("0 : i64" | "1 : i64"))
            && results.iter().all(|t| float(t, 0))
    } else if name == runtime::MEAN_DIM.name {
        // One axis: the runtime reads which when running.
        let &[a, axes] = operands else {
            return false;
        };
        float(a, 1)
            && axes == "tensor<1xi64>"
            && matches!(attribute("keepdims"), Some("0 : i64" | "1 : i64"))
            && results.iter().all(|t| float(t, 0))
    } else {
        ELEMENTWISE.iter().any(|def| def.name == name) && all(0)
    }
}

/// The dimensions a `perm` attribute such as `[0, 2, 1]` takes, in order, of
/// `rank` of them. Empty, for all of them reversed, is kept so.
pub fn permutation(attribute: &str, rank: usize) -> Option<Vec<usize>> {
    let list = attribute.strip_prefix('[')?.strip_suffix(']')?;
    if list.is_empty() {
        return Some(Vec::new());
    }
    let order = list
        .split(',')
        .map(|d| d.trim().parse().ok())
        .collect::<Option<Vec<usize>>>()?;
    let mut sorted = order.clone();
    sorted.sort_unstable();
    sorted.into_iter().eq(0..rank).then_some(order)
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

/// The size of dimension `d` of a `tensor<...>` type, if it says it.
fn size(r#type: &str, d: usize) -> Option<i64> {
    let inside = r#type.strip_prefix("tensor<")?;
    inside.split('x').nth(d)?.parse().ok()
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
    fn supports_permutes_and_reshapes_of_f32() {
        let cube = "tensor<2x?x4xf32>";
        let permutes = |perm: &str, operand: &str| {
            let attribute = |name: &str| (name == "perm").then_some(perm);
            supports("runtime.permute", &[operand], &[operand], attribute)
        };
        assert!(permutes("[0, 2, 1]", cube));
        assert!(permutes("[]", cube));
        for perm in ["[0, 1]", "[0, 1, 1]", "[0, 1, 3]", "[0, -1, 1]", "0"] {
            assert!(!permutes(perm, cube), "{perm}");
        }
        assert!(!permutes("[0, 2, 1]", "tensor<2x3x4xi64>"));
        assert_eq!(permutation("[1, 0]", 2), Some(vec![1, 0]));

        let reshapes = |operands: [&str; 2]| {
            let attribute = |name: &str| (name == "allowzero").then_some("0 : i64");
            supports("runtime.reshape", &operands, &[cube], attribute)
        };
        assert!(reshapes(["tensor<24xf32>", "tensor<3xi64>"]));
        assert!(!reshapes(["tensor<24xi64>", "tensor<3xi64>"]));
        assert!(!reshapes(["tensor<24xf32>", "tensor<3xf32>"]));
        assert!(!reshapes(["tensor<24xf32>", "tensor<1x3xi64>"]));
    }

    #[test]
    fn supports_means_along_one_axis() {
        let a = "tensor<2x?x4xf32>";
        let one = "tensor<1xi64>";
        let means = |operands: [&str; 2], keepdims: &str| {
            let attribute = |name: &str| (name == "keepdims").then_some(keepdims);
            supports("runtime.mean_dim", &operands, &[a], attribute)
        };
        assert!(means([a, one], "1 : i64"));
        assert!(means([a, one], "0 : i64"));
        // More axes than one, or a count not known.
        assert!(!means([a, "tensor<2xi64>"], "1 : i64"));
        assert!(!means([a, "tensor<?xi64>"], "1 : i64"));
        assert!(!means(["tensor<f32>", one], "1 : i64"));
        assert!(!means(["tensor<4xf16>", one], "1 : i64"));
    }

    #[test]
    fn supports_copies_of_f32() {
        let (a, one) = ("tensor<?x4x2xf32>", "tensor<1xi64>");
        let on = |name: &str, operands: &[&str], result: &str| {
            let attribute = |name: &str| (name == "axis").then_some("1 : i64");
            supports(&format!("runtime.{name}"), operands, &[result], attribute)
        };
        assert!(on("slice", &[a, one, one, "none", one], a));
        assert!(on("take", &[a, one], a));
        assert!(on("take", &[a, "tensor<i64>"], "tensor<?x2xf32>"));
        assert!(on("expand", &[a, one], a));
        assert!(on("unsqueeze_dims", &[a, one], a));
        assert!(on("squeeze_dims", &[a, one], a));
        assert!(on("cat", &[a, a], a));
        // Of other elements, to nothing, or at indices of two dimensions.
        let integers = "tensor<4x4xi64>";
        assert!(!on(
            "slice",
            &[integers, one, one, "none", "none"],
            integers
        ));
        assert!(!on("slice", &[a, one, one, one, one], "tensor<?x0x2xf32>"));
        assert!(!on("take", &[a, "tensor<2x2xi64>"], a));
        // All the dimensions of size one, which are not known while compiling.
        assert!(!on("squeeze_dims", &[a, "none"], a));
        // More than two, or along a size that may be zero.
        assert!(!on("cat", &[a, a, a], a));
        assert!(!on("cat", &[a, "tensor<?x?x2xf32>"], a));
        assert!(!on("cat", &[a, "tensor<?x0x2xf32>"], a));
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
