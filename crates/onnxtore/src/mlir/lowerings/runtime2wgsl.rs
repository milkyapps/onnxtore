//! The compute shaders of the functions meant for the GPU (see
//! [`wgpu`]). So far there is one, for a function that is a single matrix
//! product with a matrix on the right; the others run on the CPU only.
//!
//! A shader binds, in group 0, the function's arguments as read-only storage
//! buffers, then the result, then a uniform buffer describing the shapes, as
//! the runtime's `runtime_wgpu_dispatch` sets them up. The runtime decides at
//! each call whether the actual shapes are ones the shader handles.

use crate::mlir::dialects::wgpu;
use crate::mlir::parse::Op;

/// How to run a function on the GPU.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Kernel {
    /// WGSL with the entry point `main`.
    pub shader: &'static str,
    /// The runtime's rule for the shape of the result and the shader's uniforms.
    pub rule: i32,
    /// The rows and columns of the result that one workgroup computes.
    pub tile: [i64; 2],
}

/// The shape rule of a matrix product: `runtime::gpu::shape_rule::MATRIX_PRODUCT`.
const MATRIX_PRODUCT: i32 = 0;

/// `matmul` of any number of rows by a matrix.
pub const MATMUL: Kernel = Kernel {
    shader: include_str!("runtime2wgsl/matmul.wgsl"),
    rule: MATRIX_PRODUCT,
    // 8x8 invocations, each computing four columns of a row.
    tile: [8, 32],
};

/// The kernel computing `op` from the function arguments `arguments`, if there
/// is one yet. A function made of this operation alone, returning its result,
/// can then run on the GPU.
pub fn kernel(op: &Op, arguments: &[String]) -> Option<Kernel> {
    let types = op.operand_types.iter().chain(&op.result_types);
    if !wgpu::is_matrix_product(op.name) || !wgpu::supports(op.name, types.copied()) {
        return None;
    }
    // The shader binds the arguments in order.
    if op.operands != arguments || op.results.len() != 1 {
        return None;
    }
    let [a, b] = op.operand_types.as_slice() else {
        return None;
    };
    (rank(a) >= 2 && rank(b) == 2).then_some(MATMUL)
}

/// The number of dimensions of a ranked `tensor<...>` type.
fn rank(r#type: &str) -> usize {
    r#type.matches('x').count()
}

#[cfg(test)]
mod tests;
