//! ONNX `Reshape`, `Expand` and `Transpose`.

use std::sync::Arc;

use super::{Result, broadcast_dims, broadcast_strides, integers, length};
use crate::{Tensor, element_size};

/// The most elements an expanded tensor may have, to turn a nonsensical request
/// into an error rather than an exhausted machine.
const LIMIT: i64 = 1 << 31;

/// ONNX `Reshape`. A `0` in `shape` keeps the input's dimension (unless
/// `allowzero`), and one `-1` is whatever makes the sizes agree. The data is
/// shared, not copied.
pub fn reshape(input: &Tensor, shape: &Tensor, allowzero: bool) -> Result<Tensor> {
    Ok(Tensor {
        dtype: input.dtype,
        dims: reshaped(&input.dims, shape, allowzero)?,
        data: input.data.clone(),
    })
}

/// The dimensions a tensor of dimensions `input` has once reshaped to `shape`.
pub fn reshaped(input: &[i64], shape: &Tensor, allowzero: bool) -> Result<Vec<i64>> {
    let mut dims = integers(shape)?;
    let fail = |dims: &[i64]| format!("cannot reshape {input:?} to {dims:?}");
    let mut inferred = None;
    for i in 0..dims.len() {
        match dims[i] {
            -1 if inferred.is_none() => inferred = Some(i),
            0 if !allowzero => dims[i] = *input.get(i).ok_or_else(|| fail(&dims))?,
            0.. => {}
            _ => return Err(fail(&dims)),
        }
    }
    let elements = length(input) as i64;
    let known = dims
        .iter()
        .enumerate()
        .filter(|(i, _)| Some(*i) != inferred)
        .try_fold(1i64, |n, (_, d)| n.checked_mul(*d))
        .ok_or_else(|| fail(&dims))?;
    match inferred {
        // With a zero among the others, any size would do.
        Some(i) if known != 0 && elements % known == 0 => dims[i] = elements / known,
        None if known == elements => {}
        _ => return Err(fail(&dims)),
    }
    Ok(dims)
}

/// Reads elements of `size` bytes in the order of a tensor of shape `dims`,
/// where one step along dimension `d` moves `strides[d]` elements in `data`.
fn strided(data: &[u8], size: usize, dims: &[i64], strides: &[usize]) -> Vec<u8> {
    // Trailing dimensions that are contiguous in `data` are copied in one piece.
    let mut outer = dims.len();
    let mut run = 1;
    while outer > 0 && strides[outer - 1] == run {
        outer -= 1;
        run *= dims[outer] as usize;
    }
    let total = length(dims);
    // No run, but the dimension before the last is the one that is contiguous:
    // a transposition, which is cut into tiles.
    let rank = dims.len();
    if outer == rank && rank >= 2 && strides[rank - 2] == 1 && total > 0 {
        return transposed(data, size, dims, strides);
    }
    let mut out = Vec::with_capacity(total * size);
    let mut index = vec![0; outer];
    let mut at = 0;
    for _ in 0..total.checked_div(run).unwrap_or(0) {
        out.extend_from_slice(&data[at * size..(at + run) * size]);
        for d in (0..outer).rev() {
            index[d] += 1;
            at += strides[d];
            if index[d] < dims[d] {
                break;
            }
            index[d] = 0;
            at -= strides[d] * dims[d] as usize;
        }
    }
    out
}

/// The side of the tiles a transposition is done in, which fit the first level
/// cache with room to spare.
const TILE: usize = 16;

/// [`strided`], when the next to last dimension moves by one element and the
/// last by `strides[rank - 1]`: each matrix of the last two dimensions is the
/// transpose of one in `data`, whatever the dimensions before them are.
fn transposed(data: &[u8], size: usize, dims: &[i64], strides: &[usize]) -> Vec<u8> {
    let rank = dims.len();
    let (rows, columns) = (dims[rank - 2] as usize, dims[rank - 1] as usize);
    let step = strides[rank - 1];
    let outer = &dims[..rank - 2];
    let mut out = vec![0u8; length(dims) * size];
    let mut index = vec![0; outer.len()];
    let mut at = 0;
    for matrix in out.chunks_exact_mut(rows * columns * size) {
        let from = &data[at * size..];
        match size {
            1 => tiles::<1>(from, matrix, [rows, columns], step),
            2 => tiles::<2>(from, matrix, [rows, columns], step),
            4 => tiles::<4>(from, matrix, [rows, columns], step),
            8 => tiles::<8>(from, matrix, [rows, columns], step),
            _ => {
                for (position, to) in matrix.chunks_exact_mut(size).enumerate() {
                    let (row, column) = (position / columns, position % columns);
                    to.copy_from_slice(&from[(row + column * step) * size..][..size]);
                }
            }
        }
        for d in (0..outer.len()).rev() {
            index[d] += 1;
            at += strides[d];
            if index[d] < outer[d] {
                break;
            }
            index[d] = 0;
            at -= strides[d] * outer[d] as usize;
        }
    }
    out
}

/// Writes `matrix`, `rows` by `columns` elements of `N` bytes, whose element
/// `(row, column)` is the one `row + column * step` places into `from`.
fn tiles<const N: usize>(from: &[u8], matrix: &mut [u8], [rows, columns]: [usize; 2], step: usize) {
    for first_row in (0..rows).step_by(TILE) {
        let last_row = (first_row + TILE).min(rows);
        for first_column in (0..columns).step_by(TILE) {
            let last_column = (first_column + TILE).min(columns);
            for row in first_row..last_row {
                let to = &mut matrix[(row * columns + first_column) * N..]
                    [..(last_column - first_column) * N];
                let columns = to.as_chunks_mut::<N>().0.iter_mut();
                for (to, column) in columns.zip(first_column..last_column) {
                    to.copy_from_slice(&from[(row + column * step) * N..][..N]);
                }
            }
        }
    }
}

/// The elements of `input`, `size` bytes each, repeated to the shape `dims`,
/// which it must broadcast to.
pub(super) fn broadcast_to(input: &Tensor, size: usize, dims: &[i64]) -> Arc<Vec<u8>> {
    // Nothing is repeated if only dimensions of size one were added.
    if length(dims) == length(&input.dims) {
        return input.data.clone();
    }
    let strides = broadcast_strides(&input.dims, dims);
    Arc::new(strided(&input.data, size, dims, &strides))
}

/// ONNX `Expand`: `input` repeated to the shape it and `shape` broadcast to.
pub fn expand(input: &Tensor, shape: &Tensor) -> Result<Tensor> {
    let size = element_size(input.dtype).ok_or("unknown element type")?;
    let shape = integers(shape)?;
    if shape.iter().any(|d| *d < 0) {
        return Err(format!("negative size in {shape:?}"));
    }
    let dims = broadcast_dims(&input.dims, &shape)?;
    dims.iter()
        .try_fold(1i64, |n, d| n.checked_mul(*d))
        .filter(|n| *n <= LIMIT)
        .ok_or("the expanded tensor is too large")?;
    let data = broadcast_to(input, size, &dims);
    Ok(Tensor {
        dtype: input.dtype,
        dims,
        data,
    })
}

/// ONNX `Transpose`. An empty `order` reverses the dimensions.
pub fn permute(input: &Tensor, order: &[i64]) -> Result<Tensor> {
    let size = element_size(input.dtype).ok_or("unknown element type")?;
    let rank = input.dims.len();
    let order: Vec<usize> = match order {
        [] => (0..rank).rev().collect(),
        order => order
            .iter()
            .filter_map(|d| usize::try_from(*d).ok())
            .collect(),
    };
    let mut seen = vec![false; rank];
    let valid = order.len() == rank
        && order
            .iter()
            .all(|d| *d < rank && !std::mem::replace(&mut seen[*d], true));
    if !valid {
        return Err(format!("{order:?} does not order {rank} dimensions"));
    }
    // How far apart neighbours along each input dimension are.
    let steps: Vec<usize> = (0..rank).map(|d| length(&input.dims[d + 1..])).collect();
    let dims: Vec<i64> = order.iter().map(|d| input.dims[*d]).collect();
    let strides: Vec<usize> = order.iter().map(|d| steps[*d]).collect();
    Ok(Tensor {
        dtype: input.dtype,
        data: Arc::new(strided(&input.data, size, &dims, &strides)),
        dims,
    })
}
