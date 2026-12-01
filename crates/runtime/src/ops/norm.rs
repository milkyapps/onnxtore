//! ONNX `LayerNormalization` and `Gelu`.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_PI};
use std::sync::Arc;

use super::reshape::broadcast_to;
use super::{Result, axis, broadcast_dims, cast, floats, length};
use crate::{Tensor, dtype, gelu as approximation};

/// ONNX `LayerNormalization` for `f32`: every group of the dimensions from
/// `along` on is shifted and scaled to zero mean and unit variance, then
/// multiplied by `scale` and offset by `bias`. The statistics are computed in
/// double precision.
pub fn layer_norm(
    input: &Tensor,
    scale: &Tensor,
    bias: Option<&Tensor>,
    along: i64,
    epsilon: f32,
) -> Result<Tensor> {
    if [Some(input), Some(scale), bias]
        .into_iter()
        .flatten()
        .any(|t| t.dtype != dtype::F32)
    {
        return Err("only f32 normalization is implemented".into());
    }
    let along = axis(along, input.dims.len())?;
    // `scale` and `bias` repeated over the whole input.
    let spread = |t: &Tensor| {
        if broadcast_dims(&input.dims, &t.dims).ok().as_ref() != Some(&input.dims) {
            return Err(format!(
                "{:?} does not broadcast to {:?}",
                t.dims, input.dims
            ));
        }
        Ok(floats(&broadcast_to(t, 4, &input.dims)))
    };
    let scale = spread(scale)?;
    let bias = bias.map(spread).transpose()?;

    let mut values = floats(&input.data);
    let group = length(&input.dims[along..]);
    if !values.is_empty() {
        for (number, block) in values.chunks_exact_mut(group).enumerate() {
            let count = group as f64;
            let mean = block.iter().map(|v| f64::from(*v)).sum::<f64>() / count;
            let variance = block
                .iter()
                .map(|v| (f64::from(*v) - mean).powi(2))
                .sum::<f64>()
                / count;
            let factor = (variance + f64::from(epsilon)).sqrt().recip();
            for (i, value) in block.iter_mut().enumerate() {
                let at = number * group + i;
                let normalized = ((f64::from(*value) - mean) * factor) as f32;
                *value = normalized * scale[at] + bias.as_ref().map_or(0.0, |b| b[at]);
            }
        }
    }
    Ok(Tensor {
        dtype: dtype::F32,
        dims: input.dims.clone(),
        data: Arc::new(values.iter().flat_map(|v| v.to_le_bytes()).collect()),
    })
}

/// ONNX `Gelu`, exact or with the `tanh` approximation. Computed in double
/// precision.
pub fn gelu(input: &Tensor, mode: i32) -> Result<Tensor> {
    let apply: fn(f64) -> f64 = match mode {
        // `erfc(-y)` is `1 + erf(y)` without cancellation for negative values.
        approximation::NONE => |x| 0.5 * x * libm::erfc(-x * FRAC_1_SQRT_2),
        approximation::TANH => |x| {
            let inner = FRAC_2_PI.sqrt() * (x + 0.044715 * x * x * x);
            0.5 * x * (1.0 + inner.tanh())
        },
        other => return Err(format!("unknown approximation {other}")),
    };
    if !matches!(
        input.dtype,
        dtype::F32 | dtype::F64 | dtype::F16 | dtype::BF16
    ) {
        return Err(format!("no gelu of element type {}", input.dtype));
    }
    let wide = cast(input, dtype::F64)?;
    let (values, _) = wide.data.as_chunks();
    let data = values
        .iter()
        .flat_map(|v| apply(f64::from_le_bytes(*v)).to_le_bytes())
        .collect();
    cast(
        &Tensor {
            data: Arc::new(data),
            ..wide
        },
        input.dtype,
    )
}
