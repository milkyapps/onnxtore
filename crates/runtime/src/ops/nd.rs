//! ONNX `GatherND` and `ScatterND`.

use std::sync::Arc;

use super::{Result, integers, length};
use crate::{Tensor, element_size, reduction};

/// For every tuple of `k` indices, the position it selects among the slices that
/// remain after indexing `dims`. Negative indices count from the back.
fn positions(indices: &[i64], k: usize, dims: &[i64]) -> Result<Vec<usize>> {
    indices
        .chunks_exact(k)
        .map(|tuple| {
            tuple.iter().zip(dims).try_fold(0, |at, (index, size)| {
                let i = if *index < 0 { index + size } else { *index };
                if !(0..*size).contains(&i) {
                    return Err(format!("index {index} is out of range for size {size}"));
                }
                Ok(at * *size as usize + i as usize)
            })
        })
        .collect()
}

/// The length of the index tuples: the last dimension of `indices`, which must
/// be between 1 and `limit`.
fn tuple_length(indices: &Tensor, limit: usize) -> Result<usize> {
    match indices.dims.last() {
        Some(k) if (1..=limit as i64).contains(k) => Ok(*k as usize),
        _ => Err(format!(
            "indices {:?} do not end in 1 to {limit}",
            indices.dims
        )),
    }
}

/// ONNX `GatherND`. The first `batch_dims` dimensions are shared by both inputs.
pub fn gather_nd(input: &Tensor, indices: &Tensor, batch_dims: i64) -> Result<Tensor> {
    let size = element_size(input.dtype).ok_or("unknown element type")?;
    let (rank, index_rank) = (input.dims.len(), indices.dims.len());
    let batch = usize::try_from(batch_dims)
        .ok()
        .filter(|b| *b < rank && *b < index_rank && input.dims[..*b] == indices.dims[..*b])
        .ok_or_else(|| {
            format!(
                "{batch_dims} batch dimensions do not fit {:?} and {:?}",
                input.dims, indices.dims
            )
        })?;
    let k = tuple_length(indices, rank - batch)?;
    let indexed = &input.dims[batch..batch + k];
    let rest = &input.dims[batch + k..];

    // Bytes of one selected slice, and of one batch of the input.
    let slice = length(rest) * size;
    let stride = length(indexed) * slice;
    let batches = length(&input.dims[..batch]);
    let values = integers(indices)?;
    // Tuples in each batch.
    let tuples = length(&indices.dims[batch..index_rank - 1]);
    let positions = positions(&values, k, indexed)?;
    let mut data = Vec::with_capacity(batches * tuples * slice);
    for (i, position) in positions.into_iter().enumerate() {
        let start = i / tuples * stride + position * slice;
        data.extend_from_slice(&input.data[start..start + slice]);
    }
    Ok(Tensor {
        dtype: input.dtype,
        dims: [&indices.dims[..index_rank - 1], rest].concat(),
        data: Arc::new(data),
    })
}

/// ONNX `ScatterND` without a reduction: `input` with the slices selected by
/// `indices` replaced by those of `updates`. Later updates win.
pub fn scatter_nd(input: &Tensor, indices: &Tensor, updates: &Tensor, mode: i32) -> Result<Tensor> {
    if mode != reduction::NONE {
        return Err("reductions are not implemented".into());
    }
    if updates.dtype != input.dtype {
        return Err("updates must have the type of the input".into());
    }
    let size = element_size(input.dtype).ok_or("unknown element type")?;
    let k = tuple_length(indices, input.dims.len())?;
    let (indexed, rest) = input.dims.split_at(k);
    let expected = [&indices.dims[..indices.dims.len() - 1], rest].concat();
    if updates.dims != expected {
        return Err(format!(
            "updates are {:?}, expected {expected:?}",
            updates.dims
        ));
    }
    let slice = length(rest) * size;
    let positions = positions(&integers(indices)?, k, indexed)?;
    let mut data = input.data.to_vec();
    for (i, position) in positions.into_iter().enumerate() {
        data[position * slice..(position + 1) * slice]
            .copy_from_slice(&updates.data[i * slice..(i + 1) * slice]);
    }
    Ok(Tensor {
        dtype: input.dtype,
        dims: input.dims.clone(),
        data: Arc::new(data),
    })
}
