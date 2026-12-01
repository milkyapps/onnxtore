//! ONNX `Tile` and `Split`.

use std::sync::Arc;

use super::{Result, axis, integers, length};
use crate::{Tensor, element_size};

/// The most elements a tiled tensor may have, to turn a nonsensical request into
/// an error rather than an exhausted machine.
const LIMIT: i64 = 1 << 29;

/// ONNX `Tile`: the input repeated `repeats[d]` times along each dimension `d`.
pub fn repeat(input: &Tensor, repeats: &Tensor) -> Result<Tensor> {
    let size = element_size(input.dtype).ok_or("unknown element type")?;
    let repeats = integers(repeats)?;
    if repeats.len() != input.dims.len() || repeats.iter().any(|r| *r < 0) {
        return Err(format!("cannot repeat {:?} by {repeats:?}", input.dims));
    }
    let dims: Vec<i64> = input
        .dims
        .iter()
        .zip(&repeats)
        .map(|(d, r)| d.checked_mul(*r).filter(|n| *n <= LIMIT))
        .collect::<Option<_>>()
        .ok_or("the repeated tensor is too large")?;
    dims.iter()
        .try_fold(1i64, |n, d| {
            n.checked_mul((*d).max(1)).filter(|n| *n <= LIMIT)
        })
        .ok_or("the repeated tensor is too large")?;

    let mut data = input.data.to_vec();
    if dims.contains(&0) {
        data.clear();
    } else {
        // Innermost first: by then everything inside a dimension is repeated.
        for d in (0..dims.len()).rev() {
            let times = repeats[d] as usize;
            if times == 1 {
                continue;
            }
            let block = length(&input.dims[d..d + 1]) * length(&dims[d + 1..]) * size;
            let mut next = Vec::with_capacity(data.len() * times);
            for part in data.chunks_exact(block) {
                for _ in 0..times {
                    next.extend_from_slice(part);
                }
            }
            data = next;
        }
    }
    Ok(Tensor {
        dtype: input.dtype,
        dims,
        data: Arc::new(data),
    })
}

/// ONNX `Split` into `count` parts along an axis. Without `sizes` the parts are
/// equal, except that the last may be smaller.
pub fn split(
    input: &Tensor,
    sizes: Option<&Tensor>,
    along: i64,
    count: usize,
) -> Result<Vec<Tensor>> {
    let size = element_size(input.dtype).ok_or("unknown element type")?;
    let along = axis(along, input.dims.len())?;
    let total = input.dims[along];
    if count == 0 {
        return Err("cannot split into no parts".into());
    }
    let sizes = match sizes {
        Some(sizes) => integers(sizes)?,
        None => {
            let parts = count as i64;
            let each = total / parts + i64::from(total % parts != 0);
            let last = total - each.saturating_mul(parts - 1);
            let mut sizes = vec![each; count];
            sizes[count - 1] = last;
            sizes
        }
    };
    let sum = sizes
        .iter()
        .try_fold(0i64, |n, s| n.checked_add(*s).filter(|_| *s >= 0));
    if sizes.len() != count || sum != Some(total) {
        return Err(format!(
            "cannot split {total} into {count} parts of {sizes:?}"
        ));
    }

    let outer = length(&input.dims[..along]);
    // Bytes of one step along the axis, and of the whole axis.
    let step = length(&input.dims[along + 1..]) * size;
    let stride = total as usize * step;
    let mut start = 0;
    Ok(sizes
        .into_iter()
        .map(|part| {
            let bytes = part as usize * step;
            let mut data = Vec::with_capacity(outer * bytes);
            for o in 0..outer {
                let from = o * stride + start;
                data.extend_from_slice(&input.data[from..from + bytes]);
            }
            start += bytes;
            let mut dims = input.dims.clone();
            dims[along] = part;
            Tensor {
                dtype: input.dtype,
                dims,
                data: Arc::new(data),
            }
        })
        .collect())
}
