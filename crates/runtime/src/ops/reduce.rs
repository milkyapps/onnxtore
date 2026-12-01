//! ONNX `Softmax`, `ReduceMean`, `ReduceSum`, `ArgMin` and
//! `ConstantOfShape`.

use std::sync::Arc;

use half::{bf16, f16};

use super::{Result, axis, broadcast_strides, integers, length};
use crate::{Tensor, dtype, element_size};

/// The most elements a filled tensor may have, to turn a nonsensical request
/// into an error rather than an exhausted machine.
const LIMIT: i64 = 1 << 29;

/// ONNX `Softmax` along one axis. Half precision is computed in `f32`.
pub fn softmax(input: &Tensor, along: i64) -> Result<Tensor> {
    let along = axis(along, input.dims.len())?;
    let count = input.dims[along] as usize;
    // Elements between neighbours along the axis.
    let step = length(&input.dims[along + 1..]);
    macro_rules! with {
        ($type:ty, $compute:ty, $widen:expr, $narrow:expr) => {{
            let (chunks, _) = input.data.as_chunks();
            let mut values: Vec<$compute> = chunks
                .iter()
                .map(|v| $widen(<$type>::from_le_bytes(*v)))
                .collect();
            if !values.is_empty() {
                for block in values.chunks_exact_mut(count * step) {
                    for first in 0..step {
                        // Relative to the largest value, so no exponential
                        // overflows.
                        let largest = (0..count)
                            .map(|i| block[first + i * step])
                            .fold(<$compute>::NEG_INFINITY, <$compute>::max);
                        let mut total = 0.0;
                        for i in 0..count {
                            let value = &mut block[first + i * step];
                            *value = (*value - largest).exp();
                            total += *value;
                        }
                        for i in 0..count {
                            block[first + i * step] /= total;
                        }
                    }
                }
            }
            values
                .into_iter()
                .flat_map(|v| $narrow(v).to_le_bytes())
                .collect::<Vec<u8>>()
        }};
    }
    let data = match input.dtype {
        dtype::F32 => with!(f32, f32, std::convert::identity, std::convert::identity),
        dtype::F64 => with!(f64, f64, std::convert::identity, std::convert::identity),
        dtype::F16 => with!(f16, f32, f16::to_f32, f16::from_f32),
        dtype::BF16 => with!(bf16, f32, bf16::to_f32, bf16::from_f32),
        other => return Err(format!("no softmax of element type {other}")),
    };
    Ok(Tensor {
        dtype: input.dtype,
        dims: input.dims.clone(),
        data: Arc::new(data),
    })
}

/// ONNX `ReduceMean`. Without axes it reduces all of them, or with
/// `noop_with_empty_axes` none. Floats are summed in double precision; integer
/// means are truncated toward zero. The mean of nothing is `NaN` for floats and
/// an error for integers.
pub fn mean_dim(
    input: &Tensor,
    axes: Option<&Tensor>,
    keepdims: bool,
    noop_with_empty_axes: bool,
) -> Result<Tensor> {
    reduce(input, axes, keepdims, noop_with_empty_axes, true)
}

/// ONNX `ReduceSum`, with axes as for [`mean_dim`]. Floats are summed in double
/// precision and integers wrap on overflow. The sum of nothing is zero.
pub fn sum_dim(
    input: &Tensor,
    axes: Option<&Tensor>,
    keepdims: bool,
    noop_with_empty_axes: bool,
) -> Result<Tensor> {
    reduce(input, axes, keepdims, noop_with_empty_axes, false)
}

/// The sum over some axes, divided by the number of terms for a mean.
fn reduce(
    input: &Tensor,
    axes: Option<&Tensor>,
    keepdims: bool,
    noop_with_empty_axes: bool,
    mean: bool,
) -> Result<Tensor> {
    let rank = input.dims.len();
    let axes = axes.map_or_else(|| Ok(Vec::new()), integers)?;
    if axes.is_empty() && noop_with_empty_axes {
        return Ok(Tensor {
            dtype: input.dtype,
            dims: input.dims.clone(),
            data: input.data.clone(),
        });
    }
    let mut reduced = vec![axes.is_empty(); rank];
    for value in axes {
        let index = axis(value, rank)?;
        if std::mem::replace(&mut reduced[index], true) {
            return Err(format!("axis {value} is repeated"));
        }
    }
    // The result with every reduced dimension kept as 1.
    let kept: Vec<i64> = input
        .dims
        .iter()
        .zip(&reduced)
        .map(|(d, reduced)| if *reduced { 1 } else { *d })
        .collect();
    let terms: usize = input
        .dims
        .iter()
        .zip(&reduced)
        .filter(|(_, reduced)| **reduced)
        .map(|(d, _)| *d as usize)
        .product();

    // For every input element in order, the output element it belongs to.
    let strides = broadcast_strides(&kept, &input.dims);
    let mut index = vec![0; rank];
    let mut at = 0;
    let targets = std::iter::from_fn(move || {
        let current = at;
        for d in (0..rank).rev() {
            index[d] += 1;
            at += strides[d];
            if index[d] < input.dims[d] {
                break;
            }
            index[d] = 0;
            at -= strides[d] * input.dims[d] as usize;
        }
        Some(current)
    });

    macro_rules! with {
        ($type:ty, $sum:ty, $widen:expr, $mean:expr) => {{
            let mut sums: Vec<$sum> = vec![Default::default(); length(&kept)];
            let (chunks, _) = input.data.as_chunks();
            for (value, target) in chunks.iter().zip(targets) {
                sums[target] += $widen(<$type>::from_le_bytes(*value));
            }
            sums.into_iter()
                .flat_map(|sum| $mean(sum).to_le_bytes())
                .collect::<Vec<u8>>()
        }};
    }
    // What each sum is divided by.
    let count = if mean { terms as f64 } else { 1.0 };
    let integer = matches!(input.dtype, dtype::I32 | dtype::I64);
    if mean && integer && terms == 0 && length(&kept) > 0 {
        return Err("the integer mean of nothing".into());
    }
    let whole = if mean { terms.max(1) as i128 } else { 1 };
    let data = match input.dtype {
        dtype::F32 => with!(f32, f64, f64::from, |s: f64| (s / count) as f32),
        dtype::F64 => with!(f64, f64, f64::from, |s: f64| s / count),
        dtype::F16 => with!(f16, f64, f64::from, |s: f64| f16::from_f64(s / count)),
        dtype::BF16 => with!(bf16, f64, f64::from, |s: f64| bf16::from_f64(s / count)),
        dtype::I32 => with!(i32, i128, i128::from, |s: i128| (s / whole) as i32),
        dtype::I64 => with!(i64, i128, i128::from, |s: i128| (s / whole) as i64),
        other => return Err(format!("cannot reduce element type {other}")),
    };
    let dims = match keepdims {
        true => kept,
        false => kept
            .into_iter()
            .zip(reduced)
            .filter_map(|(d, reduced)| (!reduced).then_some(d))
            .collect(),
    };
    Ok(Tensor {
        dtype: input.dtype,
        dims,
        data: Arc::new(data),
    })
}

/// ONNX `ArgMin`: the index of the smallest element along an axis, the first of
/// equal ones unless `select_last`. A `NaN` is never smaller than what came
/// before it, and nothing is smaller than a leading one.
pub fn argmin(input: &Tensor, along: i64, keepdims: bool, select_last: bool) -> Result<Tensor> {
    let along = axis(along, input.dims.len())?;
    let count = input.dims[along] as usize;
    if count == 0 {
        return Err("the smallest of no elements".into());
    }
    let outer = length(&input.dims[..along]);
    // Elements between neighbours along the axis.
    let step = length(&input.dims[along + 1..]);
    macro_rules! with {
        ($type:ty) => {{
            let (chunks, _) = input.data.as_chunks();
            let value = |at: usize| <$type>::from_le_bytes(chunks[at]);
            let mut found = Vec::with_capacity(outer * step * 8);
            for o in 0..outer {
                for first in 0..step {
                    let start = o * count * step + first;
                    let (mut best, mut smallest) = (0, value(start));
                    for i in 1..count {
                        let next = value(start + i * step);
                        if next < smallest || (select_last && next == smallest) {
                            (best, smallest) = (i, next);
                        }
                    }
                    found.extend_from_slice(&(best as i64).to_le_bytes());
                }
            }
            found
        }};
    }
    let data = match input.dtype {
        dtype::F32 => with!(f32),
        dtype::F64 => with!(f64),
        dtype::F16 => with!(f16),
        dtype::BF16 => with!(bf16),
        dtype::I8 => with!(i8),
        dtype::I32 => with!(i32),
        dtype::I64 => with!(i64),
        dtype::U8 => with!(u8),
        dtype::U32 => with!(u32),
        dtype::U64 => with!(u64),
        dtype::I16 => with!(i16),
        dtype::U16 => with!(u16),
        other => return Err(format!("cannot order element type {other}")),
    };
    let mut dims = input.dims.clone();
    if keepdims {
        dims[along] = 1;
    } else {
        dims.remove(along);
    }
    Ok(Tensor {
        dtype: dtype::I64,
        dims,
        data: Arc::new(data),
    })
}

/// ONNX `ConstantOfShape`: a tensor of the given shape, every element `value`.
pub fn full(shape: &Tensor, kind: i32, value: &[u8]) -> Result<Tensor> {
    if element_size(kind) != Some(value.len()) {
        return Err("the value must be one element".into());
    }
    let dims = integers(shape)?;
    let count = dims
        .iter()
        .try_fold(1i64, |n, d| n.checked_mul(*d).filter(|_| *d >= 0))
        .filter(|n| *n <= LIMIT)
        .ok_or_else(|| format!("cannot fill the shape {dims:?}"))?;
    Ok(Tensor {
        dtype: kind,
        dims,
        data: Arc::new(value.repeat(count as usize)),
    })
}
