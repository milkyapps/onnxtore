//! ONNX `Conv` and `ConvTranspose`, as matrix products: each block of positions
//! is laid out as a matrix of the values its kernel reads (or spreads), and
//! multiplied by the weights. Split between threads, each computes some of the
//! result's channels, as the whole would.

use std::sync::Arc;

use super::product::{Matrix, TALL, multiply_rows};
use super::{Result, floats, length};
use crate::{Tensor, dtype, pool};

/// About how many values the matrix of one block holds, so that the memory a
/// convolution needs does not grow with its length.
const BLOCK_VALUES: usize = 1 << 18;

/// The fewest positions in a block, below which products are inefficient.
const BLOCK_COLUMNS: usize = 64;

/// One, two or three spatial sizes as three, with `fill` for the leading ones
/// that are missing.
fn three(values: &[i64], fill: usize) -> [usize; 3] {
    let missing = 3 - values.len();
    std::array::from_fn(|d| {
        if d < missing {
            fill
        } else {
            values[d - missing] as usize
        }
    })
}

/// The spatial shape of a convolution.
struct Spatial {
    input: [usize; 3],
    kernel: [usize; 3],
    stride: [usize; 3],
    dilation: [usize; 3],
}

impl Spatial {
    fn new(input: &[i64], weight: &[i64], geometry: &Geometry) -> Self {
        Self {
            input: three(&input[2..], 1),
            kernel: three(&weight[2..], 1),
            stride: three(geometry.strides, 1),
            dilation: three(geometry.dilations, 1),
        }
    }

    /// Where the kernel's element `tap` reads or writes, relative to the
    /// position it is applied at.
    fn offset(&self, tap: usize) -> [usize; 3] {
        let [_, height, width] = self.kernel;
        let at = [tap / (height * width), tap / width % height, tap % width];
        std::array::from_fn(|d| at[d] * self.dilation[d])
    }
}

/// Splits the positions `start..start + count` of a grid into stretches along its
/// last dimension, giving `run` where each begins, in the grid and among those
/// positions, and its length.
fn stretches(
    grid: [usize; 3],
    start: usize,
    count: usize,
    mut run: impl FnMut([usize; 3], usize, usize),
) {
    let mut done = 0;
    while done < count {
        let at = start + done;
        let (line, x) = (at / grid[2], at % grid[2]);
        let length = (grid[2] - x).min(count - done);
        run([line / grid[1], line % grid[1], x], done, length);
        done += length;
    }
}

/// The positions handled at once, for a matrix with `rows` rows.
fn block(rows: usize, positions: usize) -> usize {
    (BLOCK_VALUES / rows).max(BLOCK_COLUMNS).min(positions)
}

/// What the kernel's element `offset` reads of one channel, `plane`, at the
/// output positions from `start` on, one for each value of `row`. Zero where
/// that is in the padding.
fn gather(
    row: &mut [f32],
    plane: &[f32],
    shape: &Spatial,
    before: [usize; 3],
    offset: [usize; 3],
    grid: [usize; 3],
    start: usize,
) {
    let [depth, height, width] = shape.input;
    stretches(grid, start, row.len(), |position, done, length| {
        let row = &mut row[done..done + length];
        // The input coordinate behind each dimension of the first position.
        let [z, y, x]: [isize; 3] = std::array::from_fn(|d| {
            (position[d] * shape.stride[d] + offset[d]) as isize - before[d] as isize
        });
        if !(0..depth as isize).contains(&z) || !(0..height as isize).contains(&y) {
            row.fill(0.0);
            return;
        }
        let step = shape.stride[2];
        // The positions that fall inside the line, which are all in one piece.
        let first = (x.min(0).unsigned_abs()).div_ceil(step).min(length);
        let end = (width as isize - x).max(0).unsigned_abs().div_ceil(step);
        let end = end.clamp(first, length);
        row[..first].fill(0.0);
        row[end..].fill(0.0);
        if first == end {
            return;
        }
        let line = (z as usize * height + y as usize) * width;
        let from = line + (x + (first * step) as isize) as usize;
        let inside = &mut row[first..end];
        if step == 1 {
            inside.copy_from_slice(&plane[from..from + inside.len()]);
        } else {
            for (value, source) in inside.iter_mut().zip(plane[from..].iter().step_by(step)) {
                *value = *source;
            }
        }
    });
}

/// Computes `out`, groups of `outputs` planes of `plane` values, in up to `parts`
/// parts on as many threads: whole groups to each if there are enough of them, or
/// else the planes of each shared out, [`TALL`] or a multiple of it to a part.
/// `part` is given a group, the first of its planes it is to compute, and their
/// values.
fn shared(
    out: &mut [f32],
    [outputs, plane]: [usize; 2],
    parts: usize,
    part: impl Fn(usize, usize, &mut [f32]) + Sync,
) {
    let group = outputs * plane;
    if parts > 1 && out.len() / group >= parts {
        let share = (out.len() / group).div_ceil(parts);
        pool::chunks(out, share * group, |number, out| {
            for (at, out) in out.chunks_mut(group).enumerate() {
                part(number * share + at, 0, out);
            }
        });
    } else {
        let each = outputs.div_ceil(parts.max(1)).next_multiple_of(TALL);
        for (at, out) in out.chunks_mut(group).enumerate() {
            pool::chunks(out, each * plane, |number, out| {
                part(at, number * each, out);
            });
        }
    }
}

/// The geometry of a convolution: one entry per spatial dimension, and for
/// `pads` all the beginnings followed by all the ends.
#[derive(Clone, Copy)]
pub struct Geometry<'a> {
    pub strides: &'a [i64],
    pub pads: &'a [i64],
    pub dilations: &'a [i64],
    pub group: i64,
}

/// ONNX `Conv` for `f32` tensors with one, two or three spatial dimensions.
pub fn conv(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    geometry: Geometry,
) -> Result<Tensor> {
    if [Some(input), Some(weight), bias]
        .into_iter()
        .flatten()
        .any(|t| t.dtype != dtype::F32)
    {
        return Err("only f32 convolutions are implemented".into());
    }
    let rank = input.dims.len();
    let spatial = rank.saturating_sub(2);
    if !(1..=3).contains(&spatial) || weight.dims.len() != rank {
        return Err(format!(
            "unsupported shapes {:?} and {:?}",
            input.dims, weight.dims
        ));
    }
    let Geometry {
        strides,
        pads,
        dilations,
        group,
    } = geometry;
    if strides.len() != spatial || dilations.len() != spatial || pads.len() != 2 * spatial {
        return Err(format!("expected {spatial} spatial dimensions"));
    }
    if strides.iter().chain(dilations).any(|v| *v < 1) || pads.iter().any(|v| *v < 0) {
        return Err("strides and dilations must be positive, pads not negative".into());
    }
    let (batch, channels, filters) = (input.dims[0], input.dims[1], weight.dims[0]);
    if group < 1 || filters % group != 0 || weight.dims[1].checked_mul(group) != Some(channels) {
        return Err(format!(
            "{channels} channels and weights {:?} do not fit {group} group(s)",
            weight.dims
        ));
    }
    if bias.is_some_and(|b| b.dims != [filters]) {
        return Err(format!("the bias must have {filters} values"));
    }

    let mut dims = vec![batch, filters];
    for d in 0..spatial {
        let padded = input.dims[2 + d] + pads[d] + pads[spatial + d];
        let reach = dilations[d] * (weight.dims[2 + d] - 1) + 1;
        if weight.dims[2 + d] < 1 || padded < reach {
            return Err(format!(
                "the kernel does not fit in {padded} padded elements"
            ));
        }
        dims.push((padded - reach) / strides[d] + 1);
    }
    if dims.contains(&0) {
        return Ok(Tensor {
            dtype: dtype::F32,
            dims,
            data: Arc::new(Vec::new()),
        });
    }

    let shape = Spatial::new(&input.dims, &weight.dims, &geometry);
    // The result's spatial sizes and the padding before them, as three.
    let grid = three(&dims[2..], 1);
    let before = three(&pads[..spatial], 0);
    let positions = length(&dims[2..]);
    let mut out = vec![0.0f32; length(&dims)];
    let (groups, batch) = (group as usize, batch as usize);
    let (channels, filters) = (channels as usize, filters as usize);
    // Of one group.
    let (inputs, outputs) = (channels / groups, filters / groups);
    let taps: usize = shape.kernel.iter().product();
    let rows = inputs * taps;
    if rows > 0 {
        let values = floats(&input.data);
        let weights = floats(&weight.data);
        let size: usize = shape.input.iter().product();
        // A kernel of one element reads the input as it is.
        let direct = taps == 1 && shape.stride == [1; 3] && before == [0; 3] && grid == shape.input;
        let step = block(rows, positions);
        // In multiplications.
        let work = length(&dims).saturating_mul(rows) as u64;
        let parts = pool::parts(work);
        // Groups follow one another in the result, batch after batch.
        let compute = |group: usize, first: usize, target: &mut [f32]| {
            let (b, g) = (group / groups, group % groups);
            let made = target.len() / positions;
            let planes = &values[(b * channels + g * inputs) * size..][..inputs * size];
            let weights = &weights[(g * outputs + first) * rows..][..made * rows];
            let kernel = Matrix::rows(weights, rows);
            if direct {
                let planes = Matrix::rows(planes, size);
                let sizes = [made, rows, positions];
                multiply_rows(target, positions, kernel, planes, sizes, outputs);
                return;
            }
            let mut matrix = vec![0.0f32; rows * step];
            for start in (0..positions).step_by(step) {
                let count = step.min(positions - start);
                for (r, row) in matrix[..rows * count].chunks_exact_mut(count).enumerate() {
                    let plane = &planes[r / taps * size..][..size];
                    let offset = shape.offset(r % taps);
                    gather(row, plane, &shape, before, offset, grid, start);
                }
                let read = Matrix::rows(&matrix[..rows * count], count);
                let sizes = [made, rows, count];
                let target = &mut target[start..];
                multiply_rows(target, positions, kernel, read, sizes, outputs);
            }
        };
        shared(&mut out, [outputs, positions], parts, compute);
    }
    if let Some(bias) = bias {
        let bias = floats(&bias.data);
        for (plane, values) in out.chunks_exact_mut(positions).enumerate() {
            let shift = bias[plane % filters];
            values.iter_mut().for_each(|v| *v += shift);
        }
    }
    Ok(Tensor {
        dtype: dtype::F32,
        dims,
        data: Arc::new(out.iter().flat_map(|v| v.to_le_bytes()).collect()),
    })
}

/// The whole result of a transposed convolution, before any cropping: `batch x
/// filters` planes of the sizes `grid`.
fn spread(
    input: &Tensor,
    weight: &Tensor,
    shape: &Spatial,
    group: usize,
    [batch, filters]: [usize; 2],
    grid: [usize; 3],
) -> Vec<f32> {
    let channels = input.dims[1] as usize;
    // Of one group.
    let (inputs, outputs) = (channels / group, filters / group);
    let taps: usize = shape.kernel.iter().product();
    let rows = outputs * taps;
    let full: usize = grid.iter().product();
    let mut out = vec![0.0f32; batch * filters * full];
    if inputs == 0 || rows == 0 {
        return out;
    }
    let values = floats(&input.data);
    let weights = floats(&weight.data);
    let size: usize = shape.input.iter().product();
    let step = block(rows, size);
    // In multiplications.
    let work = [batch, group, rows, inputs, size]
        .iter()
        .fold(1u64, |work, &n| work.saturating_mul(n as u64));
    let compute = |unit: usize, first: usize, target: &mut [f32]| {
        let (b, g) = (unit / group, unit % group);
        // Of the rows of the matrices, those of the planes to compute.
        let made = target.len() / full * taps;
        let planes = &values[(b * channels + g * inputs) * size..][..inputs * size];
        // The weights are stored by input channel, so they are read transposed.
        let kernel = Matrix {
            values: &weights[g * inputs * rows..][first * taps..inputs * rows],
            row_step: 1,
            column_step: rows,
        };
        let mut matrix = vec![0.0f32; made * step];
        for start in (0..size).step_by(step) {
            let count = step.min(size - start);
            let read = Matrix {
                values: &planes[start..],
                row_step: size,
                column_step: 1,
            };
            let sizes = [made, inputs, count];
            multiply_rows(&mut matrix, count, kernel, read, sizes, rows);
            for (r, row) in matrix[..made * count].chunks_exact(count).enumerate() {
                let target = &mut target[r / taps * full..][..full];
                let offset = shape.offset(r % taps);
                stretches(shape.input, start, count, |position, done, length| {
                    let [z, y, x]: [usize; 3] =
                        std::array::from_fn(|d| position[d] * shape.stride[d] + offset[d]);
                    let from = (z * grid[1] + y) * grid[2] + x;
                    let targets = target[from..].iter_mut().step_by(shape.stride[2]);
                    for (target, value) in targets.zip(&row[done..done + length]) {
                        *target += value;
                    }
                });
            }
        }
    };
    // Groups follow one another in the result, batch after batch.
    shared(&mut out, [outputs, full], pool::parts(work), compute);
    out
}

/// The most elements a transposed convolution may produce.
const LIMIT: i64 = 1 << 29;

/// ONNX `ConvTranspose` for `f32` tensors with one, two or three spatial
/// dimensions, with explicit padding.
pub fn conv_transpose(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    geometry: Geometry,
    output_padding: &[i64],
) -> Result<Tensor> {
    if [Some(input), Some(weight), bias]
        .into_iter()
        .flatten()
        .any(|t| t.dtype != dtype::F32)
    {
        return Err("only f32 convolutions are implemented".into());
    }
    let rank = input.dims.len();
    let spatial = rank.saturating_sub(2);
    if !(1..=3).contains(&spatial) || weight.dims.len() != rank {
        return Err(format!(
            "unsupported shapes {:?} and {:?}",
            input.dims, weight.dims
        ));
    }
    let Geometry {
        strides,
        pads,
        dilations,
        group,
    } = geometry;
    if [strides.len(), dilations.len(), output_padding.len()] != [spatial; 3]
        || pads.len() != 2 * spatial
    {
        return Err(format!("expected {spatial} spatial dimensions"));
    }
    if strides.iter().chain(dilations).any(|v| *v < 1) || pads.iter().any(|v| *v < 0) {
        return Err("strides and dilations must be positive, pads not negative".into());
    }
    if (0..spatial).any(|d| !(0..strides[d].max(dilations[d])).contains(&output_padding[d])) {
        return Err("output padding must be below the stride or the dilation".into());
    }
    let (batch, channels) = (input.dims[0], input.dims[1]);
    if group < 1 || channels % group != 0 || weight.dims[0] != channels {
        return Err(format!(
            "{channels} channels and weights {:?} do not fit {group} group(s)",
            weight.dims
        ));
    }
    let filters = weight.dims[1]
        .checked_mul(group)
        .ok_or("too many channels")?;
    if bias.is_some_and(|b| b.dims != [filters]) {
        return Err(format!("the bias must have {filters} values"));
    }
    if input.dims[2..]
        .iter()
        .chain(&weight.dims[1..])
        .any(|d| *d < 1)
    {
        return Err("empty spatial or kernel dimensions".into());
    }

    // The whole unpadded result is computed, then cut to the requested window.
    let mut full = vec![batch, filters];
    let mut dims = vec![batch, filters];
    for d in 0..spatial {
        let spread = (input.dims[2 + d] - 1)
            .checked_mul(strides[d])
            .and_then(|n| n.checked_add(dilations[d].checked_mul(weight.dims[2 + d] - 1)? + 1))
            .filter(|n| *n <= LIMIT)
            .ok_or("the result is too large")?;
        full.push(spread);
        let cut = spread + output_padding[d] - pads[d] - pads[spatial + d];
        if cut < 1 {
            return Err("the padding leaves nothing".into());
        }
        dims.push(cut);
    }
    for shape in [&full, &dims] {
        shape
            .iter()
            .try_fold(1i64, |n, d| {
                n.checked_mul((*d).max(1)).filter(|n| *n <= LIMIT)
            })
            .ok_or("the result is too large")?;
    }
    if batch == 0 {
        return Ok(Tensor {
            dtype: dtype::F32,
            dims,
            data: Arc::new(Vec::new()),
        });
    }

    let shape = Spatial::new(&input.dims, &weight.dims, &geometry);
    // The bias also applies outside the computed window, so it is added while
    // cutting.
    let values = spread(
        input,
        weight,
        &shape,
        group as usize,
        [batch as usize, filters as usize],
        three(&full[2..], 1),
    );

    let bias = bias.map(|b| floats(&b.data));
    let sizes = &dims[2..];
    // Elements of one channel.
    let (inside, wanted) = (length(&full[2..]), length(sizes));
    let planes = (batch * filters) as usize;
    let mut data = vec![0u8; planes * wanted * 4];
    // Whole planes to each thread.
    let share = planes.div_ceil(pool::parts((planes * wanted) as u64));
    let cut = |plane: usize, data: &mut [u8]| {
        let shift = bias.as_ref().map_or(0.0, |b| b[plane % filters as usize]);
        for (position, bytes) in data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            // Where this position of the result lies in the whole one, if it
            // does: output padding reaches past its end.
            let mut rest = position;
            let mut at = Some(0);
            let mut scale = wanted;
            for d in 0..spatial {
                scale /= sizes[d] as usize;
                let index = (rest / scale) as i64 + pads[d];
                rest %= scale;
                at = at.and_then(|at| {
                    (index < full[2 + d]).then(|| at * full[2 + d] as usize + index as usize)
                });
            }
            let value = at.map_or(0.0, |at| values[plane * inside + at]);
            bytes.copy_from_slice(&(value + shift).to_le_bytes());
        }
    };
    pool::chunks(&mut data, share * wanted * 4, |number, data| {
        for (at, data) in data.chunks_exact_mut(wanted * 4).enumerate() {
            cut(number * share + at, data);
        }
    });
    Ok(Tensor {
        dtype: dtype::F32,
        dims,
        data: Arc::new(data),
    })
}
