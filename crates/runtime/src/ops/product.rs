//! The `f32` matrix product everything else is built on, on one thread or split
//! between several.
//!
//! It is the usual blocked product. A block of each operand is copied into
//! *panels*, narrow strips laid out in the order they are read, and a small
//! kernel multiplies one panel by another: `MR` rows of the result by `NR`
//! columns, all of it held in vector registers. The blocks are sized for the
//! caches. A single row times a matrix, which gains nothing from copying, is
//! computed where it is.
//!
//! There are kernels for NEON, for AVX2 with FMA (chosen when the processor has
//! them), and a portable one.

use std::cell::RefCell;

use crate::pool;

/// A matrix in a slice: element `(row, column)` is at
/// `row * row_step + column * column_step`.
#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    pub values: &'a [f32],
    pub row_step: usize,
    pub column_step: usize,
}

impl<'a> Matrix<'a> {
    /// A matrix of rows of `columns` values, one after another.
    pub fn rows(values: &'a [f32], columns: usize) -> Self {
        Self {
            values,
            row_step: columns,
            column_step: 1,
        }
    }

    fn at(&self, row: usize, column: usize) -> f32 {
        self.values[row * self.row_step + column * self.column_step]
    }
}

/// How many values a `rows x columns` matrix with these steps reaches over.
fn extent(rows: usize, columns: usize, row_step: usize, column_step: usize) -> usize {
    (rows - 1) * row_step + (columns - 1) * column_step + 1
}

/// Sets `out`, `rows x columns` with `out_row_step` between its rows, to the
/// product of `a`, `rows x inner`, and `b`, `inner x columns`.
///
/// # Panics
///
/// If a size is zero, rows of `out` would overlap, or a slice is too short.
pub fn multiply(
    out: &mut [f32],
    out_row_step: usize,
    a: Matrix,
    b: Matrix,
    [rows, inner, columns]: [usize; 3],
) {
    check(out, out_row_step, a, b, [rows, inner, columns]);
    if rows == 1 && a.column_step == 1 && b.column_step == 1 {
        row_times_matrix(&mut out[..columns], &a.values[..inner], b);
    } else {
        blocked_for_this_machine(out, out_row_step, a, b, [rows, inner, columns]);
    }
}

/// A multiple of the rows of every kernel, and of its columns.
pub const TALL: usize = 24;
const WIDE: usize = 48;

/// That the sizes of [`multiply`] fit its slices.
fn check(
    out: &[f32],
    out_row_step: usize,
    a: Matrix,
    b: Matrix,
    [rows, inner, columns]: [usize; 3],
) {
    assert!(rows > 0 && inner > 0 && columns > 0, "an empty product");
    assert!(out_row_step >= columns, "rows of the result would overlap");
    assert!(out.len() >= extent(rows, columns, out_row_step, 1));
    assert!(a.values.len() >= extent(rows, inner, a.row_step, a.column_step));
    assert!(b.values.len() >= extent(inner, columns, b.row_step, b.column_step));
}

/// As [`multiply`], of some of the rows of a product of `whole` rows, computing
/// each element as that does, bit for bit, if they begin a multiple of [`TALL`]
/// rows into it.
pub fn multiply_rows(
    out: &mut [f32],
    out_row_step: usize,
    a: Matrix,
    b: Matrix,
    sizes: [usize; 3],
    whole: usize,
) {
    if sizes[0] == whole {
        return multiply(out, out_row_step, a, b, sizes);
    }
    // Not [`multiply`], which would compute a single row of several another way.
    check(out, out_row_step, a, b, sizes);
    blocked_for_this_machine(out, out_row_step, a, b, sizes);
}

/// As [`multiply`], of matrices whose rows follow one another in `a`, `b` and
/// `out`, in up to `parts` parts on as many threads, giving the same, bit for
/// bit.
///
/// The columns are shared out, those of a single row in place, and those of
/// several rows by way of room of their own: each part then copies only its own
/// columns of `b` into panels. A matrix of at least as many rows as columns, or
/// of too few columns to share, is cut between rows instead.
pub fn multiply_in_parts(
    parts: usize,
    out: &mut [f32],
    a: &[f32],
    b: &[f32],
    [rows, inner, columns]: [usize; 3],
) {
    let whole = (Matrix::rows(a, inner), Matrix::rows(b, columns));
    if parts <= 1 {
        return multiply(out, columns, whole.0, whole.1, [rows, inner, columns]);
    }
    // The columns of `b` from `first`.
    let from = |first| Matrix {
        values: &b[first..],
        row_step: columns,
        column_step: 1,
    };
    let tall = rows.div_ceil(parts).next_multiple_of(TALL);
    let wide = columns.div_ceil(parts).next_multiple_of(WIDE);
    // Tiles stay where they are either way, so that each element is computed as
    // it would be of the whole.
    if rows >= 2 * TALL && (rows >= columns || wide >= columns) {
        return pool::chunks(out, tall * columns, |number, out| {
            let a = Matrix::rows(&a[number * tall * inner..], inner);
            let sizes = [out.len() / columns, inner, columns];
            multiply_rows(out, columns, a, whole.1, sizes, rows);
        });
    }
    if wide >= columns {
        multiply(out, columns, whole.0, whole.1, [rows, inner, columns]);
    } else if rows == 1 {
        pool::chunks(out, wide, |number, out| {
            let width = out.len();
            multiply(out, width, whole.0, from(number * wide), [1, inner, width]);
        });
    } else {
        let mut made = vec![0.0; rows * columns];
        pool::chunks(&mut made, rows * wide, |number, out| {
            let width = out.len() / rows;
            let sizes = [rows, inner, width];
            multiply(out, width, whole.0, from(number * wide), sizes);
        });
        // Each part holds its rows of its columns.
        for (number, part) in made.chunks(rows * wide).enumerate() {
            let width = part.len() / rows;
            for (row, part) in part.chunks_exact(width).enumerate() {
                out[row * columns + number * wide..][..width].copy_from_slice(part);
            }
        }
    }
}

/// `out = a * b` for a single row `a`: the rows of `b`, each scaled by one of its
/// values, added four at a time.
fn row_times_matrix(out: &mut [f32], a: &[f32], b: Matrix) {
    let columns = out.len();
    let row = |i: usize| &b.values[i * b.row_step..][..columns];
    out.fill(0.0);
    let (fours, rest) = a.as_chunks::<4>();
    for (number, &[x0, x1, x2, x3]) in fours.iter().enumerate() {
        let i = 4 * number;
        let rows = row(i)
            .iter()
            .zip(row(i + 1))
            .zip(row(i + 2))
            .zip(row(i + 3));
        for (value, (((b0, b1), b2), b3)) in out.iter_mut().zip(rows) {
            *value += (x0 * b0 + x1 * b1) + (x2 * b2 + x3 * b3);
        }
    }
    for (number, &x) in rest.iter().enumerate() {
        for (value, b) in out.iter_mut().zip(row(4 * fours.len() + number)) {
            *value += x * b;
        }
    }
}

/// Multiplies a panel of `a` by a panel of `b`, both `depth` deep: `MR` rows of
/// `a`, stored column after column, and `NR` columns of `b`, stored row after
/// row. The `MR x NR` result is written to `out`, rows `step` apart, or added to
/// what is there if `add`.
///
/// # Safety
///
/// `a` holds `depth * MR` values, `b` holds `depth * NR`, `out` reaches over the
/// result, and the processor has what the kernel was compiled for.
type Kernel =
    unsafe fn(depth: usize, a: *const f32, b: *const f32, out: *mut f32, step: usize, add: bool);

#[cfg(target_arch = "aarch64")]
fn blocked_for_this_machine(out: &mut [f32], step: usize, a: Matrix, b: Matrix, sizes: [usize; 3]) {
    // SAFETY: every AArch64 processor has NEON.
    unsafe { blocked::<8, 12>(neon::kernel, out, step, a, b, sizes) }
}

#[cfg(target_arch = "x86_64")]
fn blocked_for_this_machine(out: &mut [f32], step: usize, a: Matrix, b: Matrix, sizes: [usize; 3]) {
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: just detected.
        unsafe { blocked::<6, 16>(avx2::kernel, out, step, a, b, sizes) }
    } else {
        // SAFETY: the portable kernel needs nothing of the processor.
        unsafe { blocked::<4, 8>(portable::<4, 8>, out, step, a, b, sizes) }
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
fn blocked_for_this_machine(out: &mut [f32], step: usize, a: Matrix, b: Matrix, sizes: [usize; 3]) {
    // SAFETY: the portable kernel needs nothing of the processor.
    unsafe { blocked::<4, 8>(portable::<4, 8>, out, step, a, b, sizes) }
}

/// How deep a block is: a panel of `b` this deep fits the first level cache.
const DEPTH: usize = 256;
/// About how many rows of `a` a block has, to fit the second level cache.
const ROWS: usize = 192;
/// About how many columns of `b` a block has.
const COLUMNS: usize = 3072;
/// The largest tile of any kernel.
const TILE: usize = 128;

thread_local! {
    /// Room for the panels of `a` and of `b`, kept from one product to the next.
    static PANELS: RefCell<(Vec<f32>, Vec<f32>)> = const {
        RefCell::new((Vec::new(), Vec::new()))
    };
}

/// The product, block by block, with a kernel of `MR` by `NR`.
///
/// # Safety
///
/// `kernel` is an `MR` by `NR` one that this processor can run. The sizes have
/// been checked as in [`multiply`].
unsafe fn blocked<const MR: usize, const NR: usize>(
    kernel: Kernel,
    out: &mut [f32],
    step: usize,
    a: Matrix,
    b: Matrix,
    [rows, inner, columns]: [usize; 3],
) {
    const { assert!(MR * NR <= TILE) };
    let block_rows = ROWS.next_multiple_of(MR).min(rows.next_multiple_of(MR));
    let block_columns = COLUMNS
        .next_multiple_of(NR)
        .min(columns.next_multiple_of(NR));
    let block_depth = DEPTH.min(inner);
    PANELS.with_borrow_mut(|(a_panels, b_panels)| {
        let a_room = block_rows * block_depth;
        let b_room = block_columns * block_depth;
        a_panels.resize(a_panels.len().max(a_room), 0.0);
        b_panels.resize(b_panels.len().max(b_room), 0.0);
        for first_column in (0..columns).step_by(block_columns) {
            let width = block_columns.min(columns - first_column);
            for first_inner in (0..inner).step_by(block_depth) {
                let depth = block_depth.min(inner - first_inner);
                // The first slice of the inner dimension sets the result; the
                // others add to it.
                let add = first_inner > 0;
                pack_b::<NR>(b_panels, b, [first_inner, first_column], [depth, width]);
                for first_row in (0..rows).step_by(block_rows) {
                    let height = block_rows.min(rows - first_row);
                    pack_a::<MR>(a_panels, a, [first_row, first_inner], [height, depth]);
                    for column in (0..width).step_by(NR) {
                        let b_panel = &b_panels[column * depth..][..NR * depth];
                        for row in (0..height).step_by(MR) {
                            let a_panel = &a_panels[row * depth..][..MR * depth];
                            let at = (first_row + row) * step + first_column + column;
                            let (tall, wide) = (MR.min(height - row), NR.min(width - column));
                            if (tall, wide) == (MR, NR) {
                                let target = &mut out[at..][..(MR - 1) * step + NR];
                                // SAFETY: the panels are `depth` deep, and the
                                // target reaches over the whole tile.
                                unsafe {
                                    kernel(
                                        depth,
                                        a_panel.as_ptr(),
                                        b_panel.as_ptr(),
                                        target.as_mut_ptr(),
                                        step,
                                        add,
                                    );
                                }
                                continue;
                            }
                            // At an edge the kernel's whole tile would not fit.
                            let mut tile = [0.0f32; TILE];
                            // SAFETY: the panels are `depth` deep, and the tile
                            // holds `MR` rows of `NR`.
                            unsafe {
                                kernel(
                                    depth,
                                    a_panel.as_ptr(),
                                    b_panel.as_ptr(),
                                    tile.as_mut_ptr(),
                                    NR,
                                    false,
                                );
                            }
                            for (r, from) in tile.as_chunks::<NR>().0.iter().take(tall).enumerate()
                            {
                                let target = &mut out[at + r * step..][..wide];
                                for (value, part) in target.iter_mut().zip(from) {
                                    *value = if add { *value + part } else { *part };
                                }
                            }
                        }
                    }
                }
            }
        }
    });
}

/// Copies `height` rows and `depth` columns of `a`, from `(row, column)` on, into
/// panels of `MR` rows, each stored column after column. Missing rows of the last
/// panel are zero.
fn pack_a<const MR: usize>(
    panels: &mut [f32],
    a: Matrix,
    [row, column]: [usize; 2],
    [height, depth]: [usize; 2],
) {
    for (number, panel) in panels
        .chunks_exact_mut(MR * depth)
        .take(height.div_ceil(MR))
        .enumerate()
    {
        let first = row + number * MR;
        let present = MR.min(row + height - first);
        for (k, values) in panel.as_chunks_mut::<MR>().0.iter_mut().enumerate() {
            if present == MR && a.row_step == 1 {
                let from = first + (column + k) * a.column_step;
                values.copy_from_slice(&a.values[from..from + MR]);
            } else {
                for (r, value) in values.iter_mut().enumerate() {
                    *value = if r < present {
                        a.at(first + r, column + k)
                    } else {
                        0.0
                    };
                }
            }
        }
    }
}

/// Copies `depth` rows and `width` columns of `b`, from `(row, column)` on, into
/// panels of `NR` columns, each stored row after row. Missing columns of the last
/// panel are zero.
fn pack_b<const NR: usize>(
    panels: &mut [f32],
    b: Matrix,
    [row, column]: [usize; 2],
    [depth, width]: [usize; 2],
) {
    for (number, panel) in panels
        .chunks_exact_mut(NR * depth)
        .take(width.div_ceil(NR))
        .enumerate()
    {
        let first = column + number * NR;
        let present = NR.min(column + width - first);
        for (k, values) in panel.as_chunks_mut::<NR>().0.iter_mut().enumerate() {
            if present == NR && b.column_step == 1 {
                let from = (row + k) * b.row_step + first;
                values.copy_from_slice(&b.values[from..from + NR]);
            } else {
                for (c, value) in values.iter_mut().enumerate() {
                    *value = if c < present {
                        b.at(row + k, first + c)
                    } else {
                        0.0
                    };
                }
            }
        }
    }
}

/// A [`Kernel`] in plain Rust, which the compiler vectorizes as it can.
///
/// # Safety
///
/// As [`Kernel`] requires, of the processor nothing.
#[cfg(any(not(target_arch = "aarch64"), test))]
unsafe fn portable<const MR: usize, const NR: usize>(
    depth: usize,
    a: *const f32,
    b: *const f32,
    out: *mut f32,
    step: usize,
    add: bool,
) {
    // SAFETY: the panels hold that many values.
    let (a, b) = unsafe {
        (
            std::slice::from_raw_parts(a.cast::<[f32; MR]>(), depth),
            std::slice::from_raw_parts(b.cast::<[f32; NR]>(), depth),
        )
    };
    let mut sums = [[0.0f32; NR]; MR];
    for (a, b) in a.iter().zip(b) {
        for (sums, x) in sums.iter_mut().zip(a) {
            for (sum, y) in sums.iter_mut().zip(b) {
                *sum += x * y;
            }
        }
    }
    for (r, sums) in sums.iter().enumerate() {
        // SAFETY: `out` reaches over the tile.
        let target = unsafe { std::slice::from_raw_parts_mut(out.add(r * step), NR) };
        for (value, sum) in target.iter_mut().zip(sums) {
            *value = if add { *value + sum } else { *sum };
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    /// A [`super::Kernel`] of 8 rows by 12 columns: 24 registers of sums, 2 of
    /// `a` and 3 of `b`.
    ///
    /// # Safety
    ///
    /// As [`super::Kernel`] requires.
    #[target_feature(enable = "neon")]
    pub unsafe fn kernel(
        depth: usize,
        mut a: *const f32,
        mut b: *const f32,
        out: *mut f32,
        step: usize,
        add: bool,
    ) {
        // SAFETY: the caller's panels and result are as large as read here.
        unsafe {
            let zero = [vdupq_n_f32(0.0); 3];
            let [mut s0, mut s1, mut s2, mut s3] = [zero; 4];
            let [mut s4, mut s5, mut s6, mut s7] = [zero; 4];
            for _ in 0..depth {
                let y = [vld1q_f32(b), vld1q_f32(b.add(4)), vld1q_f32(b.add(8))];
                let low = vld1q_f32(a);
                let high = vld1q_f32(a.add(4));
                // Adds one value of `a`, a lane of a register, times the row of
                // `b` to a row of sums.
                macro_rules! row {
                    ($sums:ident, $x:ident, $lane:literal) => {
                        $sums[0] = vfmaq_laneq_f32::<$lane>($sums[0], y[0], $x);
                        $sums[1] = vfmaq_laneq_f32::<$lane>($sums[1], y[1], $x);
                        $sums[2] = vfmaq_laneq_f32::<$lane>($sums[2], y[2], $x);
                    };
                }
                row!(s0, low, 0);
                row!(s1, low, 1);
                row!(s2, low, 2);
                row!(s3, low, 3);
                row!(s4, high, 0);
                row!(s5, high, 1);
                row!(s6, high, 2);
                row!(s7, high, 3);
                a = a.add(8);
                b = b.add(12);
            }
            for (r, sums) in [s0, s1, s2, s3, s4, s5, s6, s7].into_iter().enumerate() {
                for (part, mut sum) in sums.into_iter().enumerate() {
                    let target = out.add(r * step + 4 * part);
                    if add {
                        sum = vaddq_f32(sum, vld1q_f32(target));
                    }
                    vst1q_f32(target, sum);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    /// A [`super::Kernel`] of 6 rows by 16 columns: 12 registers of sums, 1 of
    /// `a` and 2 of `b`.
    ///
    /// # Safety
    ///
    /// As [`super::Kernel`] requires: the processor has AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn kernel(
        depth: usize,
        mut a: *const f32,
        mut b: *const f32,
        out: *mut f32,
        step: usize,
        add: bool,
    ) {
        // SAFETY: the caller's panels and result are as large as read here.
        unsafe {
            let mut sums = [[_mm256_setzero_ps(); 2]; 6];
            for _ in 0..depth {
                let y = [_mm256_loadu_ps(b), _mm256_loadu_ps(b.add(8))];
                for (r, sums) in sums.iter_mut().enumerate() {
                    let x = _mm256_broadcast_ss(&*a.add(r));
                    sums[0] = _mm256_fmadd_ps(x, y[0], sums[0]);
                    sums[1] = _mm256_fmadd_ps(x, y[1], sums[1]);
                }
                a = a.add(6);
                b = b.add(16);
            }
            for (r, sums) in sums.into_iter().enumerate() {
                for (part, mut sum) in sums.into_iter().enumerate() {
                    let target = out.add(r * step + 8 * part);
                    if add {
                        sum = _mm256_add_ps(sum, _mm256_loadu_ps(target));
                    }
                    _mm256_storeu_ps(target, sum);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small whole numbers, so that every order of adding gives the same result.
    fn values(count: usize, seed: usize) -> Vec<f32> {
        (0..count)
            .map(|i| ((i * 7 + i / 11 + seed) % 5) as f32 - 2.0)
            .collect()
    }

    /// Which way the operands are stored.
    #[derive(Clone, Copy, Debug)]
    enum Layout {
        Rows,
        Columns,
    }

    fn matrix(values: &[f32], rows: usize, columns: usize, layout: Layout) -> Matrix<'_> {
        match layout {
            Layout::Rows => Matrix::rows(values, columns),
            Layout::Columns => Matrix {
                values,
                row_step: 1,
                column_step: rows,
            },
        }
    }

    /// Multiplies with `run`, into a result with room after each row, and checks
    /// it against the definition.
    fn check(
        [rows, inner, columns]: [usize; 3],
        layouts: [Layout; 2],
        run: impl Fn(&mut [f32], usize, Matrix, Matrix, [usize; 3]),
    ) {
        let (a, b) = (values(rows * inner, 1), values(inner * columns, 3));
        let a = matrix(&a, rows, inner, layouts[0]);
        let b = matrix(&b, inner, columns, layouts[1]);
        let step = columns + 3;
        let mut out = vec![99.0; rows * step];
        run(&mut out, step, a, b, [rows, inner, columns]);
        for r in 0..rows {
            for c in 0..columns {
                let expected: f32 = (0..inner).map(|k| a.at(r, k) * b.at(k, c)).sum();
                assert_eq!(
                    out[r * step + c],
                    expected,
                    "({r}, {c}) of {rows}x{inner}x{columns}, {layouts:?}"
                );
            }
            // Nothing is written between the rows.
            assert_eq!(out[r * step + columns..(r + 1) * step], [99.0; 3]);
        }
    }

    /// Sizes around the tiles and the blocks.
    const SIZES: [[usize; 3]; 12] = [
        [1, 1, 1],
        [1, 7, 13],
        [1, 301, 40],
        [3, 5, 2],
        [8, 4, 12],
        [9, 3, 13],
        [6, 9, 16],
        [17, 31, 29],
        [200, 3, 5],
        [5, 600, 7],
        [3, 2, 3100],
        [197, 259, 27],
    ];

    const LAYOUTS: [[Layout; 2]; 4] = [
        [Layout::Rows, Layout::Rows],
        [Layout::Rows, Layout::Columns],
        [Layout::Columns, Layout::Rows],
        [Layout::Columns, Layout::Columns],
    ];

    #[test]
    fn multiplies_every_size_and_layout() {
        for sizes in SIZES {
            for layouts in LAYOUTS {
                check(sizes, layouts, multiply);
            }
        }
    }

    #[test]
    fn splitting_changes_no_bit() {
        // Values whose sums depend on the order they are taken in.
        let values = |count: usize, seed: f32| -> Vec<f32> {
            (0..count).map(|i| (i as f32 * 0.7 + seed).sin()).collect()
        };
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for rows in [1, 2, 9, 47, 48, 49, 197, 1200] {
            for inner in [1, 17, 300] {
                for columns in [1, 47, 49, 100, 1000] {
                    let sizes = [rows, inner, columns];
                    let a = values(rows * inner, 1.0);
                    let b = values(inner * columns, 2.0);
                    let mut whole = vec![0.0; rows * columns];
                    multiply_in_parts(1, &mut whole, &a, &b, sizes);
                    for parts in [2, 3, 8, 64] {
                        let mut split = vec![f32::NAN; rows * columns];
                        multiply_in_parts(parts, &mut split, &a, &b, sizes);
                        assert_eq!(bits(&split), bits(&whole), "{sizes:?} in {parts} parts");
                    }
                }
            }
        }
    }

    #[test]
    fn the_portable_kernel_agrees() {
        for sizes in SIZES {
            for layouts in LAYOUTS {
                check(sizes, layouts, |out, step, a, b, sizes| {
                    // SAFETY: the sizes fit, and the kernel runs anywhere.
                    unsafe { blocked::<4, 8>(portable::<4, 8>, out, step, a, b, sizes) }
                });
            }
        }
    }
}
