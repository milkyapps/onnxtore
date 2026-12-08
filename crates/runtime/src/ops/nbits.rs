//! `MatMulNBits` with weights of 4 bits, on NEON, keeping nothing unpacked.
//!
//! A few rows are multiplied by the weights as they are: their values are turned
//! into `f32` in registers, which reads an eighth of the memory that unpacked
//! ones take. Each block adds up `x * q` over its values `q` as stored, and what
//! it is scaled and shifted by comes in once: `scale * (sum - zero * sum of x)`.
//!
//! Many rows are quicker through the blocked product of `f32`, which reads the
//! weights once for several rows: they are unpacked for it, and then dropped.
//!
//! Both are split between threads as the operation is let be, giving the same,
//! bit for bit.

use std::arch::aarch64::*;

use super::products;
use crate::pool;

/// The fewest rows the weights are unpacked for. On whole runs of a model, any
/// number from 4 to 48 did as well.
pub const UNPACKED_FROM: usize = 8;

/// The values a kernel takes at once, held in 16 bytes.
const CHUNK: usize = 32;

/// The columns multiplied at once.
const COLUMNS: usize = 4;

/// What each block is shifted by, before it is scaled.
#[derive(Clone, Copy)]
pub enum Zeros<'a> {
    Same(f32),
    /// A little-endian `f32` for each block of each column.
    Floats(&'a [u8]),
    /// 4 bits for each block, those of a column in whole bytes, the low half of a
    /// byte first.
    Packed(&'a [u8]),
}

/// A matrix of `rows` by `columns` weights of 4 bits, in blocks of `block` along
/// the rows.
pub struct Weights<'a> {
    pub rows: usize,
    pub columns: usize,
    /// A multiple of 32.
    pub block: usize,
    /// Column after column, block after block, `block / 2` bytes each, the low
    /// half of a byte first. The last block may reach past the rows.
    pub values: &'a [u8],
    /// A little-endian `f32` for each block of each column.
    pub scales: &'a [u8],
    pub zeros: Zeros<'a>,
}

fn float(bytes: &[u8], at: usize) -> f32 {
    let four = bytes[4 * at..][..4].try_into();
    f32::from_le_bytes(four.expect("four bytes"))
}

impl Weights<'_> {
    fn blocks(&self) -> usize {
        self.rows.div_ceil(self.block)
    }

    /// The scale and the zero point of a block of a column.
    fn of(&self, column: usize, block: usize) -> (f32, f32) {
        let at = column * self.blocks() + block;
        let zero = match self.zeros {
            Zeros::Same(zero) => zero,
            Zeros::Floats(zeros) => float(zeros, at),
            Zeros::Packed(zeros) => {
                let byte = zeros[column * self.blocks().div_ceil(2) + block / 2];
                f32::from(byte >> (4 * (block % 2)) & 15)
            }
        };
        (float(self.scales, at), zero)
    }

    /// The 16 bytes of a chunk of a block of a column.
    fn chunk(&self, column: usize, block: usize, chunk: usize) -> &[u8] {
        let at = (column * self.blocks() + block) * (self.block / 2) + chunk * (CHUNK / 2);
        &self.values[at..][..CHUNK / 2]
    }
}

/// The 16 values of `bytes`, four to each of four vectors, as `f32`.
#[inline]
fn widen(bytes: uint8x16_t) -> [float32x4_t; 4] {
    /// Takes each of four bytes into a lane of its own, the rest of it zero.
    const SPREAD: [[u8; 16]; 4] = {
        let mut table = [[255; 16]; 4];
        let mut vector = 0;
        while vector < 4 {
            let mut lane = 0;
            while lane < 4 {
                table[vector][4 * lane] = (4 * vector + lane) as u8;
                lane += 1;
            }
            vector += 1;
        }
        table
    };
    SPREAD.map(|spread| {
        // SAFETY: the table holds 16 bytes; every AArch64 processor has NEON.
        unsafe {
            let lanes = vqtbl1q_u8(bytes, vld1q_u8(spread.as_ptr()));
            vcvtq_f32_u32(vreinterpretq_u32_u8(lanes))
        }
    })
}

/// A row of the left operand made ready.
struct Row {
    /// For each chunk, its values at even places, then those at odd ones, as the
    /// halves of the weights' bytes fall apart.
    halves: Vec<f32>,
    /// The sum of the values of each block.
    sums: Vec<f32>,
}

impl Row {
    fn new(values: &[f32], weights: &Weights) -> Self {
        // Past the rows of the weights there is nothing to add.
        let mut padded = values.to_vec();
        padded.resize(weights.blocks() * weights.block, 0.0);
        let halves = padded.as_chunks::<CHUNK>().0.iter().flat_map(|chunk| {
            let even = chunk.iter().step_by(2);
            even.chain(chunk[1..].iter().step_by(2)).copied()
        });
        let sums = padded.chunks_exact(weights.block);
        Self {
            halves: halves.collect(),
            sums: sums.map(|block| block.iter().sum()).collect(),
        }
    }
}

/// The columns `first..first + C` of `row` times the weights.
#[inline]
fn kernel<const C: usize>(row: &Row, weights: &Weights, first: usize) -> [f32; C] {
    let chunks = weights.block / CHUNK;
    let mut totals = [0.0f32; C];
    for (block, &sum) in row.sums.iter().enumerate() {
        // SAFETY: every AArch64 processor has NEON.
        let mut added = [[unsafe { vdupq_n_f32(0.0) }; 4]; C];
        for chunk in 0..chunks {
            let halves = &row.halves[(block * chunks + chunk) * CHUNK..][..CHUNK];
            // SAFETY: `halves` holds 32 values.
            let halves: [float32x4_t; 8] =
                std::array::from_fn(|v| unsafe { vld1q_f32(halves.as_ptr().add(4 * v)) });
            for (c, added) in added.iter_mut().enumerate() {
                let bytes = weights.chunk(first + c, block, chunk);
                // SAFETY: a chunk is 16 bytes.
                unsafe {
                    let bytes = vld1q_u8(bytes.as_ptr());
                    let low = widen(vandq_u8(bytes, vdupq_n_u8(15)));
                    let high = widen(vshrq_n_u8::<4>(bytes));
                    for v in 0..4 {
                        let even = vfmaq_f32(added[v], low[v], halves[v]);
                        added[v] = vfmaq_f32(even, high[v], halves[4 + v]);
                    }
                }
            }
        }
        for (c, (total, added)) in totals.iter_mut().zip(added).enumerate() {
            // SAFETY: every AArch64 processor has NEON.
            let added = unsafe {
                let [a, b, c, d] = added;
                vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)))
            };
            let (scale, zero) = weights.of(first + c, block);
            *total += scale * (added - zero * sum);
        }
    }
    totals
}

/// Sets `out` to the columns from `first` of `row` times the weights.
fn columns(out: &mut [f32], row: &Row, weights: &Weights, first: usize) {
    let (together, rest) = out.as_chunks_mut::<COLUMNS>();
    let done = together.len() * COLUMNS;
    for (number, out) in together.iter_mut().enumerate() {
        *out = kernel(row, weights, first + number * COLUMNS);
    }
    for (number, out) in rest.iter_mut().enumerate() {
        [*out] = kernel(row, weights, first + done + number);
    }
}

/// The weights as `f32`, `rows x columns`, row after row, in up to `parts` parts.
fn unpack(weights: &Weights, parts: usize) -> Vec<f32> {
    let Weights {
        rows,
        columns,
        block,
        ..
    } = *weights;
    let mut matrix = vec![0.0f32; rows * columns];
    // Whole blocks of rows to each part.
    let share = weights.blocks().div_ceil(parts.max(1)) * block;
    pool::chunks(&mut matrix, share * columns, |number, matrix| {
        let start = number * share;
        for (at, matrix) in matrix.chunks_mut(block * columns).enumerate() {
            let of = start / block + at;
            // The last block may have fewer rows.
            let tall = matrix.len() / columns;
            let mut first = 0;
            while first < columns {
                let wide = COLUMNS.min(columns - first);
                for chunk in 0..block / CHUNK {
                    // The values of this chunk of each column.
                    let mut values = [[0.0f32; CHUNK]; COLUMNS];
                    for (c, values) in values[..wide].iter_mut().enumerate() {
                        let bytes = weights.chunk(first + c, of, chunk);
                        let (scale, zero) = weights.of(first + c, of);
                        // SAFETY: a chunk is 16 bytes, and `values` holds the 32
                        // values they unpack to.
                        unsafe {
                            let bytes = vld1q_u8(bytes.as_ptr());
                            let low = vandq_u8(bytes, vdupq_n_u8(15));
                            let high = vshrq_n_u8::<4>(bytes);
                            let ordered = [vzip1q_u8(low, high), vzip2q_u8(low, high)];
                            let zero = vdupq_n_f32(zero);
                            for (half, ordered) in ordered.into_iter().enumerate() {
                                for (v, q) in widen(ordered).into_iter().enumerate() {
                                    let value = vmulq_n_f32(vsubq_f32(q, zero), scale);
                                    let to = values.as_mut_ptr().add(16 * half + 4 * v);
                                    vst1q_f32(to, value);
                                }
                            }
                        }
                    }
                    let top = chunk * CHUNK;
                    for row in top..tall.min(top + CHUNK) {
                        let to = &mut matrix[row * columns + first..][..wide];
                        for (to, values) in to.iter_mut().zip(&values) {
                            *to = values[row - top];
                        }
                    }
                }
                first += wide;
            }
        }
    });
    matrix
}

/// `a`, `rows` rows of as many values as the weights have rows, times them.
pub fn multiply(a: &[f32], rows: usize, weights: &Weights) -> Vec<f32> {
    let Weights {
        rows: inner,
        columns: wide,
        block,
        ..
    } = *weights;
    assert!(block.is_multiple_of(CHUNK) && inner > 0 && wide > 0);
    assert_eq!(a.len(), rows * inner);
    if rows >= UNPACKED_FROM {
        let size = (inner as u64).saturating_mul(wide as u64);
        let matrix = unpack(weights, pool::parts(size));
        return products(a, &matrix, [1, rows, inner, wide]);
    }
    let mut out = vec![0.0f32; rows * wide];
    // In multiplications.
    let each = (inner as u64).saturating_mul(wide as u64);
    let parts = pool::parts(each.saturating_mul(rows as u64));
    let rows_of = |number: usize| Row::new(&a[number * inner..][..inner], weights);
    if parts > 1 && rows >= parts {
        // Whole rows to each thread.
        let share = rows.div_ceil(parts);
        pool::chunks(&mut out, share * wide, |number, out| {
            for (at, out) in out.chunks_exact_mut(wide).enumerate() {
                columns(out, &rows_of(number * share + at), weights, 0);
            }
        });
    } else {
        // The columns of each row shared out, in whole kernels.
        let share = wide.div_ceil(parts).next_multiple_of(COLUMNS);
        for (number, out) in out.chunks_exact_mut(wide).enumerate() {
            let row = rows_of(number);
            pool::chunks(out, share, |part, out| {
                columns(out, &row, weights, part * share);
            });
        }
    }
    out
}

#[cfg(test)]
mod tests;
