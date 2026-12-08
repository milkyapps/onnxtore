//! The implemented operations, on tensors in host memory. Each behaves like its
//! ONNX operator and reports bad arguments instead of panicking. Matrix products,
//! and the convolutions built on them, are computed by [`product`].

mod cast;
mod conv;
mod math;
#[cfg(target_arch = "aarch64")]
mod nbits;
mod nd;
mod norm;
mod pad;
mod product;
mod reduce;
mod reshape;
mod split;
mod stft;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::{Tensor, dtype, element_size, lock, pool};

pub use cast::{cast, clamp};
pub use conv::{Geometry, conv, conv_transpose};
pub use math::*;
pub use nd::{gather_nd, scatter_nd};
pub use norm::{gelu, layer_norm};
pub use pad::pad;
pub use reduce::{argmin, full, mean_dim, softmax, sum_dim};
pub use reshape::{expand, permute, reshape, reshaped};
pub use split::{repeat, split};
pub use stft::stft;

type Result<T> = std::result::Result<T, String>;

/// Turns a possibly negative axis into an index below `rank`.
fn axis(value: i64, rank: usize) -> Result<usize> {
    let rank = rank as i64;
    if !(-rank..rank).contains(&value) {
        return Err(format!("axis {value} is out of range for rank {rank}"));
    }
    Ok(if value < 0 { value + rank } else { value } as usize)
}

fn length(dims: &[i64]) -> usize {
    dims.iter().map(|d| *d as usize).product()
}

/// The elements of an `i32` or `i64` tensor.
pub(crate) fn integers(tensor: &Tensor) -> Result<Vec<i64>> {
    let data = tensor.data.as_slice();
    match tensor.dtype {
        dtype::I64 => Ok(data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b))
            .collect()),
        dtype::I32 => Ok(data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i64::from(i32::from_le_bytes(*b)))
            .collect()),
        other => Err(format!("expected integers, found element type {other}")),
    }
}

/// ONNX `Shape`: the dimensions `start..end` as an `i64` vector.
pub fn shape(input: &Tensor, start: i64, end: i64) -> Result<Tensor> {
    let rank = input.dims.len() as i64;
    let clamp = |v: i64| if v < 0 { v.saturating_add(rank) } else { v }.clamp(0, rank) as usize;
    let (start, end) = (clamp(start), clamp(end));
    let part = &input.dims[start..end.max(start)];
    Ok(Tensor {
        dtype: dtype::I64,
        dims: vec![part.len() as i64],
        data: Arc::new(part.iter().flat_map(|d| d.to_le_bytes()).collect()),
    })
}

/// ONNX `Unsqueeze`. The data is shared, not copied.
pub fn unsqueeze_dims(input: &Tensor, axes: &Tensor) -> Result<Tensor> {
    Ok(Tensor {
        dtype: input.dtype,
        dims: unsqueezed(&input.dims, axes)?,
        data: input.data.clone(),
    })
}

/// The dimensions `Unsqueeze` gives a tensor of `dims`.
pub(crate) fn unsqueezed(dims: &[i64], axes: &Tensor) -> Result<Vec<i64>> {
    let axes = integers(axes)?;
    let rank = dims.len() + axes.len();
    let mut added = vec![false; rank];
    for value in axes {
        let index = axis(value, rank)?;
        if std::mem::replace(&mut added[index], true) {
            return Err(format!("axis {value} is repeated"));
        }
    }
    let mut old = dims.iter();
    Ok(added
        .iter()
        .map(|new| if *new { 1 } else { *old.next().unwrap() })
        .collect())
}

/// ONNX `Gather`.
pub fn take(input: &Tensor, indices: &Tensor, along: i64) -> Result<Tensor> {
    let along = axis(along, input.dims.len())?;
    let size = element_size(input.dtype).ok_or("unknown element type")?;
    let count = input.dims[along];
    let selected = integers(indices)?
        .into_iter()
        .map(|i| match i {
            i if (-count..0).contains(&i) => Ok((i + count) as usize),
            i if (0..count).contains(&i) => Ok(i as usize),
            i => Err(format!("index {i} is out of range for size {count}")),
        })
        .collect::<Result<Vec<_>>>()?;

    let outer = length(&input.dims[..along]);
    // Bytes of everything after the axis.
    let block = length(&input.dims[along + 1..]) * size;
    let mut data = Vec::with_capacity(outer * selected.len() * block);
    for o in 0..outer {
        for &index in &selected {
            let start = (o * count as usize + index) * block;
            data.extend_from_slice(&input.data[start..start + block]);
        }
    }
    let dims = [
        &input.dims[..along],
        &indices.dims,
        &input.dims[along + 1..],
    ]
    .concat();
    Ok(Tensor {
        dtype: input.dtype,
        dims,
        data: Arc::new(data),
    })
}

/// A tensor of 2, 4 or 8 bit unsigned values packed along its last dimension,
/// low-order bits first.
struct Packed<'a> {
    bytes: &'a [u8],
    bits: usize,
    /// Values, and bytes, in one run of the last dimension.
    run: usize,
    stride: usize,
}

impl<'a> Packed<'a> {
    fn new(bytes: &'a [u8], bits: usize, run: usize) -> Self {
        Self {
            bytes,
            bits,
            run,
            stride: run.div_ceil(8 / bits),
        }
    }

    /// The value at a position counted in values.
    fn get(&self, at: usize) -> u8 {
        let (run, column) = (at / self.run, at % self.run);
        let per_byte = 8 / self.bits;
        let byte = self.bytes[run * self.stride + column / per_byte];
        let shifted = byte >> ((column % per_byte) * self.bits);
        (u16::from(shifted) & ((1 << self.bits) - 1)) as u8
    }
}

/// The shape two tensors broadcast to, numpy style.
pub(crate) fn broadcast_dims(a: &[i64], b: &[i64]) -> Result<Vec<i64>> {
    let rank = a.len().max(b.len());
    // Missing leading dimensions count as 1.
    let get = |d: &[i64], i: usize| (i + d.len()).checked_sub(rank).map_or(1, |j| d[j]);
    (0..rank)
        .map(|i| match (get(a, i), get(b, i)) {
            (x, y) if x == y || y == 1 => Ok(x),
            (1, y) => Ok(y),
            _ => Err(format!("shapes {a:?} and {b:?} do not broadcast")),
        })
        .collect()
}

/// For each dimension of `out`, how many elements one step along it moves in a
/// tensor of shape `dims`: zero where that tensor is repeated.
fn broadcast_strides(dims: &[i64], out: &[i64]) -> Vec<usize> {
    let mut strides = vec![0; out.len()];
    let mut step = 1;
    for (i, d) in dims.iter().enumerate().rev() {
        if *d != 1 {
            strides[i + out.len() - dims.len()] = step;
        }
        step *= *d as usize;
    }
    strides
}

/// ONNX `Concat`.
pub fn cat(inputs: &[&Tensor], along: i64) -> Result<Tensor> {
    let first = inputs.first().ok_or("nothing to concatenate")?;
    let rank = first.dims.len();
    let along = axis(along, rank)?;
    let mut total = 0;
    for input in inputs {
        let fits = input.dtype == first.dtype
            && input.dims.len() == rank
            && (0..rank).all(|d| d == along || input.dims[d] == first.dims[d]);
        if !fits {
            return Err(format!(
                "cannot concatenate {:?} with {:?} along axis {along}",
                first.dims, input.dims
            ));
        }
        total += input.dims[along];
    }
    let size = element_size(first.dtype).ok_or("unknown element type")?;
    let outer = length(&first.dims[..along]);
    let mut data = Vec::with_capacity(inputs.iter().map(|i| i.data.len()).sum());
    for o in 0..outer {
        for input in inputs {
            let block = length(&input.dims[along..]) * size;
            data.extend_from_slice(&input.data[o * block..(o + 1) * block]);
        }
    }
    let mut dims = first.dims.clone();
    dims[along] = total;
    Ok(Tensor {
        dtype: first.dtype,
        dims,
        data: Arc::new(data),
    })
}

/// The most elements `range` will produce, to turn a nonsensical request into an
/// error rather than an exhausted machine.
const RANGE_LIMIT: u64 = 1 << 28;

/// ONNX `Range`: `start`, `start + delta`, ... up to but excluding `limit`.
pub fn range(start: &Tensor, limit: &Tensor, delta: &Tensor) -> Result<Tensor> {
    let kind = start.dtype;
    let size = element_size(kind).ok_or("unknown element type")?;
    let scalar = |t: &Tensor| t.dtype == kind && t.dims.len() <= 1 && t.data.len() == size;
    if ![start, limit, delta].into_iter().all(scalar) {
        return Err("start, limit and delta must be scalars of one type".into());
    }
    let too_long = || format!("a range of more than {RANGE_LIMIT} elements");
    macro_rules! integer {
        ($type:ty) => {{
            let read = |t: &Tensor| <$type>::from_le_bytes(t.data[..].try_into().unwrap());
            let (start, limit, delta) = (read(start), read(limit), read(delta));
            if delta == 0 {
                return Err("delta is zero".into());
            }
            // Wide enough that no difference overflows.
            let distance = i128::from(limit) - i128::from(start);
            let step = i128::from(delta);
            let count = (distance / step
                + i128::from(distance % step != 0 && (distance < 0) == (step < 0)))
            .max(0);
            let count = u64::try_from(count)
                .ok()
                .filter(|n| *n <= RANGE_LIMIT)
                .ok_or_else(too_long)?;
            (0..count)
                .flat_map(|i| ((i128::from(start) + i128::from(i) * step) as $type).to_le_bytes())
                .collect::<Vec<u8>>()
        }};
    }
    macro_rules! float {
        ($type:ty) => {{
            let read = |t: &Tensor| <$type>::from_le_bytes(t.data[..].try_into().unwrap());
            let (start, limit, delta) = (read(start), read(limit), read(delta));
            let count = ((limit - start) / delta).ceil().max(0.0);
            if delta == 0.0 || !count.is_finite() || count > RANGE_LIMIT as $type {
                return Err(too_long());
            }
            (0..count as u64)
                .flat_map(|i| (start + i as $type * delta).to_le_bytes())
                .collect::<Vec<u8>>()
        }};
    }
    let data = match kind {
        dtype::I16 => integer!(i16),
        dtype::I32 => integer!(i32),
        dtype::I64 => integer!(i64),
        dtype::F32 => float!(f32),
        dtype::F64 => float!(f64),
        other => return Err(format!("no range of element type {other}")),
    };
    Ok(Tensor {
        dtype: kind,
        dims: vec![(data.len() / size) as i64],
        data: Arc::new(data),
    })
}

/// ONNX `Squeeze`: removes the given dimensions of size one, or all of them. The
/// data is shared, not copied.
pub fn squeeze_dims(input: &Tensor, axes: Option<&Tensor>) -> Result<Tensor> {
    Ok(Tensor {
        dtype: input.dtype,
        dims: squeezed(&input.dims, axes)?,
        data: input.data.clone(),
    })
}

/// The dimensions `Squeeze` leaves of a tensor of `dims`.
pub(crate) fn squeezed(dims: &[i64], axes: Option<&Tensor>) -> Result<Vec<i64>> {
    let rank = dims.len();
    let removed = match axes {
        None => dims.iter().map(|d| *d == 1).collect(),
        Some(axes) => {
            let mut removed = vec![false; rank];
            for value in integers(axes)? {
                let index = axis(value, rank)?;
                if dims[index] != 1 {
                    return Err(format!("dimension {value} is not of size 1"));
                }
                if std::mem::replace(&mut removed[index], true) {
                    return Err(format!("axis {value} is repeated"));
                }
            }
            removed
        }
    };
    Ok(dims
        .iter()
        .zip(removed)
        .filter_map(|(d, removed)| (!removed).then_some(*d))
        .collect())
}

/// A copy of `input` with `update`, a tensor of the same rank and element type,
/// written over it: its first element goes to the position `starts` holds, one
/// number along each dimension, and all of it must fit.
pub fn update_slice(input: &Tensor, update: &Tensor, starts: &Tensor) -> Result<Tensor> {
    if update.dtype != input.dtype {
        return Err(format!(
            "cannot write element type {} into element type {}",
            update.dtype, input.dtype
        ));
    }
    let size = element_size(input.dtype).ok_or("unknown element type")?;
    let rank = input.dims.len();
    let starts = integers(starts)?;
    if update.dims.len() != rank || starts.len() != rank {
        return Err(format!(
            "writing {:?} into {:?} from {starts:?} takes {rank} dimensions each",
            update.dims, input.dims
        ));
    }
    let fits = (0..rank).all(|d| {
        let room = input.dims[d].checked_sub(update.dims[d]);
        room.is_some_and(|room| (0..=room).contains(&starts[d]))
    });
    if !fits {
        return Err(format!(
            "{:?} from {starts:?} does not fit in {:?}",
            update.dims, input.dims
        ));
    }
    let mut data = input.data.as_ref().clone();
    // The elements along the last dimension are neighbours in both, and copied
    // together; a tensor without dimensions is one such run.
    let run = size * update.dims.last().map_or(1, |&d| d as usize);
    if run > 0 {
        // How many elements apart neighbours along each input dimension are.
        let steps: Vec<usize> = (0..rank).map(|d| length(&input.dims[d + 1..])).collect();
        for (number, written) in update.data.chunks_exact(run).enumerate() {
            // Where the run starts: its position in the update, from the inner
            // dimensions out, moved by `starts`.
            let mut rest = number;
            let mut at = 0;
            for d in (0..rank).rev() {
                let mut position = starts[d] as usize;
                if d + 1 < rank {
                    let extent = update.dims[d] as usize;
                    position += rest % extent;
                    rest /= extent;
                }
                at += position * steps[d];
            }
            data[size * at..][..run].copy_from_slice(written);
        }
    }
    Ok(Tensor {
        dtype: input.dtype,
        dims: input.dims.clone(),
        data: Arc::new(data),
    })
}

/// For each dimension of a tensor of `dims`, the first index `Slice` takes
/// along it, its step, and how many it takes.
pub(crate) fn sliced(
    dims: &[i64],
    starts: &Tensor,
    ends: &Tensor,
    axes: Option<&Tensor>,
    steps: Option<&Tensor>,
) -> Result<Vec<(i64, i64, i64)>> {
    let rank = dims.len();
    let starts = integers(starts)?;
    let ends = integers(ends)?;
    let count = starts.len();
    let axes = axes.map_or_else(|| Ok((0..count as i64).collect()), integers)?;
    let steps = steps.map_or_else(|| Ok(vec![1; count]), integers)?;
    if [ends.len(), axes.len(), steps.len()] != [count; 3] {
        return Err("starts, ends, axes and steps differ in length".into());
    }

    let mut taken: Vec<(i64, i64, i64)> = dims.iter().map(|d| (0, 1, *d)).collect();
    let mut seen = vec![false; rank];
    for i in 0..count {
        let along = axis(axes[i], rank)?;
        if std::mem::replace(&mut seen[along], true) {
            return Err(format!("axis {} is repeated", axes[i]));
        }
        let (n, step) = (dims[along], steps[i]);
        if step == 0 {
            return Err("a step is zero".into());
        }
        let from_back = |v: i64| if v < 0 { v.saturating_add(n) } else { v };
        // Walking backwards may stop one before the start.
        let (low, high) = if step > 0 {
            ((0, n), (0, n))
        } else {
            ((0, n - 1), (-1, n - 1))
        };
        let start = from_back(starts[i]).max(low.0).min(low.1);
        let end = from_back(ends[i]).max(high.0).min(high.1);
        let distance = if step > 0 { end - start } else { start - end };
        let length = match u64::try_from(distance) {
            Ok(distance) => distance.div_ceil(step.unsigned_abs()) as i64,
            Err(_) => 0,
        };
        taken[along] = (start, step, length);
    }
    Ok(taken)
}

/// ONNX `Slice`.
pub fn slice(
    input: &Tensor,
    starts: &Tensor,
    ends: &Tensor,
    axes: Option<&Tensor>,
    steps: Option<&Tensor>,
) -> Result<Tensor> {
    let rank = input.dims.len();
    let size = element_size(input.dtype).ok_or("unknown element type")?;
    let taken = sliced(&input.dims, starts, ends, axes, steps)?;
    let dims: Vec<i64> = taken.iter().map(|t| t.2).collect();
    // Trailing dimensions taken whole are copied in one piece.
    let mut outer = rank;
    let mut block = size;
    while outer > 0 && taken[outer - 1] == (0, 1, input.dims[outer - 1]) {
        outer -= 1;
        block *= input.dims[outer] as usize;
    }
    let pieces = length(&dims[..outer]);
    let mut data = Vec::with_capacity(pieces * block);
    let mut index = vec![0i64; outer];
    for _ in 0..pieces {
        let mut at = 0;
        for d in 0..outer {
            let (start, step, _) = taken[d];
            at = at * input.dims[d] as usize + (start + index[d] * step) as usize;
        }
        data.extend_from_slice(&input.data[at * block..(at + 1) * block]);
        for d in (0..outer).rev() {
            index[d] += 1;
            if index[d] < dims[d] {
                break;
            }
            index[d] = 0;
        }
    }
    Ok(Tensor {
        dtype: input.dtype,
        dims,
        data: Arc::new(data),
    })
}

fn floats(data: &[u8]) -> Vec<f32> {
    let (chunks, _) = data.as_chunks();
    chunks.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

/// How `com.microsoft.MatMulNBits` is configured: the weight matrix is `n` by
/// `k`, quantized in blocks along `k`.
#[derive(Clone, Copy)]
pub struct NBits {
    pub k: i64,
    pub n: i64,
    pub bits: i64,
    pub block_size: i64,
}

/// `MatMulNBits` weights already turned into `f32`, `k` by `n`, so that later
/// calls skip that work. They take eight times the memory of 4 bit weights.
/// On AArch64 those of 4 bits in blocks of 32 or more are not among them, being
/// multiplied without.
///
/// An entry is known by where its operands' data is, so only operands that
/// stay in memory as long as the entry does may be used with it.
#[derive(Default)]
pub struct Dequantized(HashMap<Operands, Arc<Vec<f32>>>);

/// The data of the weights, scales and zero points (0 without them), and the
/// configuration.
type Operands = ([usize; 3], [i64; 4]);

impl Dequantized {
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }
}

/// `com.microsoft.MatMulNBits` for `f32`: `a` times the transposed weight
/// matrix, plus `bias`.
pub fn matmul_nbits(
    a: &Tensor,
    b: &Tensor,
    scales: &Tensor,
    zero_points: Option<&Tensor>,
    bias: Option<&Tensor>,
    how: NBits,
    cache: Option<&Mutex<Dequantized>>,
) -> Result<Tensor> {
    if a.dtype != dtype::F32 || scales.dtype != dtype::F32 || b.dtype != dtype::U8 {
        return Err("only f32 inputs and scales with ui8 weights are implemented".into());
    }
    let bits = match how.bits {
        2 | 4 | 8 => how.bits as usize,
        other => return Err(format!("{other} bit weights are not supported")),
    };
    let block = match usize::try_from(how.block_size) {
        Ok(size) if size >= 16 && size.is_power_of_two() => size,
        _ => return Err(format!("bad block size {}", how.block_size)),
    };
    let (Ok(k @ 1..), Ok(n @ 1..)) = (usize::try_from(how.k), usize::try_from(how.n)) else {
        return Err("K and N must be positive".into());
    };
    if a.dims.last() != Some(&how.k) {
        return Err(format!("the input {:?} does not end in K = {k}", a.dims));
    }
    let blocks = k.div_ceil(block);
    let blob = block * bits / 8;
    if b.dims != [n as i64, blocks as i64, blob as i64] {
        return Err(format!(
            "weights are {:?}, expected [{n}, {blocks}, {blob}]",
            b.dims
        ));
    }
    if length(&scales.dims) != n * blocks {
        return Err(format!("expected {} scales", n * blocks));
    }
    // Zero points are packed like the weights, or one `f32` per block.
    let packed = (blocks * bits).div_ceil(8);
    if let Some(zeros) = zero_points {
        let expected = match zeros.dtype {
            dtype::U8 => n * packed,
            dtype::F32 => n * blocks,
            other => return Err(format!("unsupported zero point type {other}")),
        };
        if length(&zeros.dims) != expected {
            return Err(format!("expected {expected} zero points"));
        }
    }
    if bias.is_some_and(|v| v.dtype != dtype::F32 || length(&v.dims) != n) {
        return Err(format!("the bias must be {n} f32 values"));
    }
    let rows = length(&a.dims[..a.dims.len() - 1]);
    // `product`, with the bias, as the result.
    let result = |mut product: Vec<f32>| {
        if let Some(bias) = bias {
            let bias = floats(&bias.data);
            for row in product.chunks_exact_mut(n) {
                row.iter_mut().zip(&bias).for_each(|(v, b)| *v += b);
            }
        }
        let mut dims = a.dims.clone();
        *dims.last_mut().unwrap() = how.n;
        Tensor {
            dtype: dtype::F32,
            dims,
            data: Arc::new(product.iter().flat_map(|v| v.to_le_bytes()).collect()),
        }
    };
    #[cfg(target_arch = "aarch64")]
    if bits == 4 && block.is_multiple_of(32) {
        let zeros = match zero_points {
            None => nbits::Zeros::Same(8.0),
            Some(z) if z.dtype == dtype::F32 => nbits::Zeros::Floats(&z.data),
            Some(z) => nbits::Zeros::Packed(&z.data),
        };
        let weights = nbits::Weights {
            rows: k,
            columns: n,
            block,
            values: &b.data,
            scales: &scales.data,
            zeros,
        };
        return Ok(result(match rows {
            0 => Vec::new(),
            _ => nbits::multiply(&floats(&a.data), rows, &weights),
        }));
    }

    let dequantize = || {
        let scales = floats(&scales.data);
        let weights = Packed::new(&b.data, bits, block);
        let zeros: Vec<f32> = match zero_points {
            None => vec![f32::from(1u8 << (bits - 1)); n * blocks],
            Some(z) if z.dtype == dtype::F32 => floats(&z.data),
            Some(z) => {
                let packed = Packed::new(&z.data, bits, blocks);
                (0..n * blocks).map(|i| f32::from(packed.get(i))).collect()
            }
        };
        // Already transposed to `k` by `n`.
        let mut matrix = vec![0.0; k * n];
        for row in 0..n {
            for column in 0..k {
                let at = row * blocks + column / block;
                let value = weights.get(at * block + column % block);
                matrix[column * n + row] = (f32::from(value) - zeros[at]) * scales[at];
            }
        }
        Arc::new(matrix)
    };
    let matrix = match cache {
        None => dequantize(),
        Some(cache) => {
            let address = |t: &Tensor| t.data.as_ptr() as usize;
            let operands = [address(b), address(scales), zero_points.map_or(0, address)];
            let configuration = [how.k, how.n, how.bits, how.block_size];
            let key = (operands, configuration);
            let kept = lock(cache).0.get(&key).cloned();
            // Made without the lock, so that other products go on meanwhile:
            // of two made at once, the first is kept.
            kept.unwrap_or_else(|| {
                let matrix = dequantize();
                lock(cache).0.entry(key).or_insert(matrix).clone()
            })
        }
    };

    Ok(result(match rows {
        0 => Vec::new(),
        _ => products(&floats(&a.data), &matrix, [1, rows, k, n]),
    }))
}

/// The most elements a matrix product may have, to turn a nonsensical request
/// into an error rather than an exhausted machine.
const PRODUCT_LIMIT: usize = 1 << 29;

/// ONNX `MatMul` for `f32`, as numpy's `matmul`: the last two dimensions are
/// matrices and the ones before them broadcast. A vector on the left is a row and
/// one on the right a column, and that added dimension is left out of the result.
pub fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if a.dtype != dtype::F32 || b.dtype != dtype::F32 {
        return Err("only f32 matrix products are implemented".into());
    }
    let fail = || format!("cannot multiply {:?} by {:?}", a.dims, b.dims);
    let (left_batch, rows, inner) = match a.dims.as_slice() {
        [] => return Err(fail()),
        [inner] => (&[][..], 1, *inner),
        [batch @ .., rows, inner] => (batch, *rows, *inner),
    };
    let (right_batch, right_inner, columns) = match b.dims.as_slice() {
        [] => return Err(fail()),
        [inner] => (&[][..], *inner, 1),
        [batch @ .., inner, columns] => (batch, *inner, *columns),
    };
    if inner != right_inner {
        return Err(fail());
    }
    let batch = broadcast_dims(left_batch, right_batch)?;
    let count = batch
        .iter()
        .chain([&rows, &columns])
        .try_fold(1usize, |n, d| n.checked_mul(*d as usize))
        .filter(|n| *n <= PRODUCT_LIMIT)
        .ok_or("the product is too large")?;

    let (inner, columns_wide) = (inner as usize, columns as usize);
    let product = if count == 0 || inner == 0 {
        // A sum of no terms.
        vec![0.0; count]
    } else if right_batch.is_empty() {
        // One matrix on the right: the left batches are simply more rows, so
        // nothing has to be repeated.
        let shape = [1, count / columns_wide, inner, columns_wide];
        products(&floats(&a.data), &floats(&b.data), shape)
    } else {
        let repeated = |t: &Tensor, matrix: [i64; 2]| {
            let dims = [batch.as_slice(), &matrix].concat();
            floats(&reshape::broadcast_to(t, 4, &dims))
        };
        let shape = [length(&batch), rows as usize, inner, columns_wide];
        products(
            &repeated(a, [rows, inner as i64]),
            &repeated(b, [inner as i64, columns]),
            shape,
        )
    };

    let mut dims = batch;
    if a.dims.len() > 1 {
        dims.push(rows);
    }
    if b.dims.len() > 1 {
        dims.push(columns);
    }
    Ok(Tensor {
        dtype: dtype::F32,
        dims,
        data: Arc::new(product.iter().flat_map(|v| v.to_le_bytes()).collect()),
    })
}

/// `batch` products of `rows x inner` by `inner x columns` matrices. No size may
/// be zero.
fn products(a: &[f32], b: &[f32], [batch, rows, inner, columns]: [usize; 4]) -> Vec<f32> {
    let mut out = vec![0.0; batch * rows * columns];
    let (a_size, b_size) = (rows * inner, inner * columns);
    // In multiplications.
    let each = [rows, inner, columns]
        .iter()
        .fold(1u64, |work, &size| work.saturating_mul(size as u64));
    let multiply = |parts, matrix: usize, out: &mut [f32]| {
        let a = &a[matrix * a_size..][..a_size];
        let b = &b[matrix * b_size..][..b_size];
        product::multiply_in_parts(parts, out, a, b, [rows, inner, columns]);
    };
    let parts = pool::parts(each.saturating_mul(batch as u64));
    if parts > 1 && batch >= parts {
        // Whole matrices to each thread.
        let share = batch.div_ceil(parts);
        pool::chunks(&mut out, share * rows * columns, |number, out| {
            for (at, out) in out.chunks_exact_mut(rows * columns).enumerate() {
                multiply(1, number * share + at, out);
            }
        });
    } else {
        let parts = pool::parts(each);
        for (matrix, out) in out.chunks_exact_mut(rows * columns).enumerate() {
            multiply(parts, matrix, out);
        }
    }
    out
}

/// How `com.microsoft.GatherBlockQuantized` is configured.
#[derive(Clone, Copy)]
pub struct Quantization {
    pub bits: i64,
    pub block_size: i64,
    pub gather_axis: i64,
    pub quantize_axis: i64,
}

/// `com.microsoft.GatherBlockQuantized` for `ui8` data and `f32` scales: gathers
/// rows of a block-quantized table and dequantizes them. As in ONNX Runtime,
/// such data is gathered along axis 0 and quantized along the last one, and an
/// out-of-range index gives a row of zeros.
pub fn gather_block_quantized(
    data: &Tensor,
    indices: &Tensor,
    scales: &Tensor,
    zero_points: Option<&Tensor>,
    how: Quantization,
) -> Result<Tensor> {
    if data.dtype != dtype::U8 || scales.dtype != dtype::F32 {
        return Err("only ui8 data with f32 scales is implemented".into());
    }
    if zero_points.is_some_and(|z| z.dtype != dtype::U8) {
        return Err("zero points must have the type of the data".into());
    }
    let bits = match how.bits {
        2 | 4 | 8 => how.bits as usize,
        other => return Err(format!("{other} bit data is not supported")),
    };
    let block = match usize::try_from(how.block_size) {
        Ok(size) if size >= 16 && size.is_power_of_two() => size,
        _ => return Err(format!("bad block size {}", how.block_size)),
    };
    let rank = data.dims.len();
    let gathered = axis(how.gather_axis, rank)?;
    let quantized = axis(how.quantize_axis, rank)?;
    if rank < 2 || gathered != 0 || quantized != rank - 1 {
        return Err("ui8 data is gathered along axis 0 and quantized along the last".into());
    }

    // One row of the table, unpacked.
    let rows = data.dims[0];
    let mut row = data.dims[1..].to_vec();
    row[rank - 2] *= (8 / bits) as i64;
    let along = row[rank - 2] as usize;
    // The shapes `scales` and `zero_points` must have.
    let blocks = along.div_ceil(block);
    let mut scale_dims = data.dims.clone();
    scale_dims[1..].copy_from_slice(&row);
    scale_dims[rank - 1] = blocks as i64;
    if scales.dims != scale_dims {
        return Err(format!(
            "scales are {:?}, expected {scale_dims:?}",
            scales.dims
        ));
    }
    let mut zero_dims = scale_dims.clone();
    zero_dims[rank - 1] = blocks.div_ceil(8 / bits) as i64;
    if let Some(zeros) = zero_points
        && zeros.dims != zero_dims
    {
        return Err(format!(
            "zero points are {:?}, expected {zero_dims:?}",
            zeros.dims
        ));
    }

    let values = Packed::new(&data.data, bits, along);
    let zeros = zero_points.map(|z| Packed::new(&z.data, bits, blocks));
    let default_zero = 1u8 << (bits - 1);
    let scale = |at: usize| {
        let bytes = &scales.data[at * 4..at * 4 + 4];
        f32::from_le_bytes(bytes.try_into().unwrap())
    };

    let row_length = length(&row);
    let scale_row = length(&scale_dims[1..]);
    let selected = integers(indices)?;
    let mut out = Vec::with_capacity(selected.len() * row_length * 4);
    for index in selected {
        let index = if index < 0 { index + rows } else { index };
        if !(0..rows).contains(&index) {
            out.resize(out.len() + row_length * 4, 0);
            continue;
        }
        let index = index as usize;
        for position in 0..row_length {
            let at = index * scale_row + position / along * blocks + position % along / block;
            let zero = zeros.as_ref().map_or(default_zero, |z| z.get(at));
            let value = values.get(index * row_length + position);
            let real = (f32::from(value) - f32::from(zero)) * scale(at);
            out.extend_from_slice(&real.to_le_bytes());
        }
    }
    Ok(Tensor {
        dtype: dtype::F32,
        dims: [indices.dims.as_slice(), &row].concat(),
        data: Arc::new(out),
    })
}

#[cfg(test)]
mod tests;
