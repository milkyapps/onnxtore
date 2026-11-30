//! Computing the result of a compiled function with the shader the compiler made
//! for it, on behalf of `runtime_wgpu_dispatch`.
//!
//! Inputs are uploaded and the result is read back in every dispatch, except
//! for weights, which stay on the GPU once there.

use std::collections::HashMap;
use std::rc::Rc;

use super::{Gpu, shape_rule};
use crate::{Tensor, address, dtype};

/// What a runtime keeps from one dispatch to the next.
#[derive(Default)]
pub(crate) struct Accelerator {
    /// The GPU, looked for when first needed; `Some(None)` if there is none to
    /// use.
    gpu: Option<Option<Gpu>>,
    /// Compiled shaders, by their text.
    pipelines: HashMap<String, wgpu::ComputePipeline>,
    /// The weights uploaded so far, by where their data is on the host.
    weights: HashMap<usize, wgpu::Buffer>,
}

/// How a shader is to be run on particular inputs.
#[derive(Debug, PartialEq)]
struct Plan {
    /// The dimensions of the result.
    dims: Vec<i64>,
    /// The words of the uniform buffer.
    uniform: [u32; 4],
    /// The rows and columns that the workgroups cover between them.
    extent: [u32; 2],
}

/// The plan of `rule` for `inputs`; `None` if the rule does not cover them,
/// which leaves them, valid or not, to the CPU.
fn plan(rule: i32, inputs: &[&Tensor]) -> Result<Option<Plan>, String> {
    match rule {
        shape_rule::MATRIX_PRODUCT => Ok(matrix_product(inputs)),
        other => Err(format!("unknown shape rule {other}")),
    }
}

/// [`shape_rule::MATRIX_PRODUCT`]
fn matrix_product(inputs: &[&Tensor]) -> Option<Plan> {
    let [a, b] = inputs else {
        return None;
    };
    if a.dtype != dtype::F32 || b.dtype != dtype::F32 {
        return None;
    }
    let [inner, columns] = b.dims[..] else {
        return None;
    };
    let (&summed, leading) = a.dims.split_last()?;
    if leading.is_empty() || summed != inner {
        return None;
    }
    let rows = leading.iter().try_fold(1i64, |n, d| n.checked_mul(*d))?;
    let size = |n: i64| u32::try_from(n).ok().filter(|n| *n > 0);
    // The shader indexes with 32 bits.
    size(rows.checked_mul(columns)?)?;
    Some(Plan {
        dims: [leading, &[columns]].concat(),
        uniform: [size(rows)?, size(inner)?, size(columns)?, 0],
        extent: [size(rows)?, size(columns)?],
    })
}

/// The GPU, saying on the standard error which, or why there is none.
fn open() -> Option<Gpu> {
    match Gpu::new() {
        Ok(gpu) => {
            eprintln!("gpu: {}", gpu.name());
            Some(gpu)
        }
        Err(error) => {
            eprintln!("gpu: {error}; running on the CPU");
            None
        }
    }
}

impl Accelerator {
    /// Drops the uploaded weights, whose copies on the host may be replaced.
    pub fn forget_weights(&mut self) {
        self.weights.clear();
    }

    /// Computes with `shader` on `inputs`, a workgroup covering `tile` rows and
    /// columns of the result. `None` if it was not run, because there is no GPU
    /// or the inputs are beyond the rule or the GPU. `is_weight` says which
    /// inputs never change, so that their upload can be kept.
    pub fn run(
        &mut self,
        shader: &str,
        rule: i32,
        tile: [i64; 2],
        inputs: &[&Tensor],
        is_weight: impl Fn(&Tensor) -> bool,
    ) -> Result<Option<Tensor>, String> {
        let [Some(tile_rows), Some(tile_columns)] =
            tile.map(|t| u32::try_from(t).ok().filter(|t| *t > 0))
        else {
            return Err(format!("bad tile {tile:?}"));
        };
        let Some(plan) = plan(rule, inputs)? else {
            return Ok(None);
        };
        let Some(gpu) = self.gpu.get_or_insert_with(open) else {
            return Ok(None);
        };
        let [rows, columns] = plan.extent;
        let output = u64::from(rows) * u64::from(columns) * 4;
        let mut sizes = inputs.iter().map(|t| t.data.len() as u64).chain([output]);
        let workgroups = [columns.div_ceil(tile_columns), rows.div_ceil(tile_rows), 1];
        if sizes.any(|size| size > gpu.largest_buffer())
            || workgroups.iter().any(|n| *n > gpu.most_workgroups())
        {
            return Ok(None);
        }

        if !self.pipelines.contains_key(shader) {
            let compiled = gpu.compile(shader)?;
            self.pipelines.insert(shader.to_string(), compiled);
        }
        let mut buffers = Vec::with_capacity(inputs.len());
        for input in inputs {
            let buffer = if is_weight(input) {
                match self.weights.get(&address(input)) {
                    Some(kept) => kept.clone(),
                    None => {
                        let uploaded = gpu.upload(&input.data)?;
                        self.weights.insert(address(input), uploaded.clone());
                        uploaded
                    }
                }
            } else {
                gpu.upload(&input.data)?
            };
            buffers.push(buffer);
        }
        let buffers: Vec<&wgpu::Buffer> = buffers.iter().collect();
        let uniform: Vec<u8> = plan.uniform.iter().flat_map(|w| w.to_le_bytes()).collect();
        let output = usize::try_from(output).map_err(|e| e.to_string())?;
        let data = gpu.compute(
            &self.pipelines[shader],
            &buffers,
            output,
            Some(&uniform),
            workgroups,
        )?;
        Ok(Some(Tensor {
            dtype: dtype::F32,
            dims: plan.dims,
            data: Rc::new(data),
        }))
    }
}

#[cfg(test)]
mod tests;
