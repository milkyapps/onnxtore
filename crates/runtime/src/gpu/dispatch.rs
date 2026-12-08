//! Computing a compiled function with the shaders the compiler made for it, on
//! behalf of `runtime_wgpu_run`.
//!
//! The function's operations are planned first, all of them, and then run in a
//! single submission: the values between them never leave the GPU. Its
//! arguments are uploaded and its results read back every time, except for
//! weights, which stay on the GPU once there.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use super::{Gpu, Pass, shape_rule};
use crate::timings::{self, Lane};
use crate::{Tensor, address, dtype, ops, progress};

/// What a runtime keeps from one function to the next.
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

/// One operation of a program. Its values are numbered: the arguments first,
/// then the result of each dispatch.
#[derive(Debug, PartialEq)]
struct Dispatch {
    shader: usize,
    rule: i32,
    /// What a workgroup covers: rows and columns.
    tile: [u32; 2],
    /// What the shape rule needs to know beyond the shapes.
    parameters: Vec<u32>,
    inputs: Vec<usize>,
}

impl Dispatch {
    /// Whether the result is the data of the first input, seen differently, with
    /// nothing to run.
    fn is_view(&self) -> bool {
        shape_rule::is_view(self.rule)
    }

    /// Whether the inputs after the first are arguments only the host reads, to
    /// plan.
    fn reads_on_the_host(&self) -> bool {
        reads_on_the_host(self.rule)
    }

    /// The inputs the GPU holds: not those only read to plan.
    fn on_the_gpu(&self) -> &[usize] {
        let count = if self.reads_on_the_host() {
            1
        } else {
            self.inputs.len()
        };
        &self.inputs[..count.min(self.inputs.len())]
    }
}

/// Whether the inputs a rule has after the first are only read by the host.
fn reads_on_the_host(rule: i32) -> bool {
    use shape_rule::{EXPAND, MEAN, SLICE, TAKE};
    shape_rule::is_view(rule) || matches!(rule, MEAN | SLICE | TAKE | EXPAND)
}

/// A compiled function.
#[derive(Debug, PartialEq)]
struct Program {
    dispatches: Vec<Dispatch>,
    /// The values returned.
    outputs: Vec<usize>,
}

/// Reads a program: the count of dispatches; for each one its shader, shape rule,
/// tile rows and columns, how many parameters the rule takes and which, how many
/// values it reads and which; then how many values are returned and which.
fn read(words: &[i64], shaders: usize, arguments: usize) -> Result<Program, String> {
    let mut words = words.iter().copied();
    // The next word, which must be below `limit`.
    let mut next = |limit: usize, what: &str| -> Result<usize, String> {
        let word = words.next().ok_or_else(|| format!("{what} is missing"))?;
        usize::try_from(word)
            .ok()
            .filter(|w| *w < limit)
            .ok_or_else(|| format!("{what} cannot be {word}"))
    };
    let small = u32::MAX as usize;
    let count = next(small, "the number of dispatches")?;
    let mut dispatches = Vec::new();
    for index in 0..count {
        // One past the shaders stands for none.
        let shader = next(shaders + 1, "a shader")?;
        let rule = next(small, "a shape rule")? as i32;
        if (shader == shaders) != shape_rule::is_view(rule) {
            return Err(format!("shader {shader} does not suit shape rule {rule}"));
        }
        let tile = [next(small, "a tile")? as u32, next(small, "a tile")? as u32];
        if tile.contains(&0) {
            return Err("a tile cannot be empty".into());
        }
        let parameters = next(small, "a number of parameters")?;
        let parameters = (0..parameters)
            .map(|_| Ok::<_, String>(next(small, "a parameter")? as u32))
            .collect::<Result<_, _>>()?;
        let inputs = next(small, "a number of inputs")?;
        // Only what is already computed.
        let inputs = (0..inputs)
            .map(|_| next(arguments + index, "an input"))
            .collect::<Result<_, _>>()?;
        dispatches.push(Dispatch {
            shader,
            rule,
            tile,
            parameters,
            inputs,
        });
    }
    let returned = next(small, "the number of results")?;
    let outputs = (0..returned)
        .map(|_| {
            let value = next(arguments + count, "a result")?;
            if value < arguments {
                return Err("an argument cannot be a result".to_string());
            }
            Ok(value)
        })
        .collect::<Result<_, _>>()?;
    if words.next().is_some() {
        return Err("the program goes on after its results".into());
    }
    Ok(Program {
        dispatches,
        outputs,
    })
}

/// How a shader is to be run on particular inputs.
#[derive(Debug, PartialEq)]
struct Plan {
    /// The dimensions of the result.
    dims: Vec<i64>,
    /// The words of the uniform buffer.
    uniform: Vec<u32>,
    workgroups: [u32; 3],
}

/// The plan of a rule for inputs of these dimensions; `None` if the rule does not
/// cover them, which leaves them, valid or not, to the CPU.
fn plan(
    rule: i32,
    tile: [u32; 2],
    parameters: &[u32],
    inputs: &[&[i64]],
) -> Result<Option<Plan>, String> {
    match rule {
        shape_rule::MATRIX_PRODUCT => Ok(matrix_product(tile, inputs)),
        shape_rule::ELEMENTWISE => Ok(elementwise(tile, inputs)),
        shape_rule::QUANTIZED_PRODUCT => Ok(quantized_product(tile, parameters, inputs)),
        shape_rule::SOFTMAX => Ok(softmax(tile, parameters, inputs)),
        shape_rule::PERMUTE => Ok(permute(tile, parameters, inputs)),
        shape_rule::CONCAT => Ok(concat(tile, parameters, inputs)),
        other => Err(format!("unknown shape rule {other}")),
    }
}

/// The element type the shader of a rule reads its input `at` as.
fn element_type(rule: i32, at: usize) -> i32 {
    match (rule, at) {
        // The weights and the zero points.
        (shape_rule::QUANTIZED_PRODUCT, 1 | 3) => dtype::U8,
        // What the host reads to plan: shapes, axes and indices.
        (rule, 1..) if reads_on_the_host(rule) => dtype::I64,
        _ => dtype::F32,
    }
}

/// A size a shader can count to.
fn size(n: i64) -> Option<u32> {
    u32::try_from(n).ok().filter(|n| *n > 0)
}

/// The number of elements of a tensor, if a shader can index them all.
fn count(dims: &[i64]) -> Option<u32> {
    size(dims.iter().try_fold(1i64, |n, d| n.checked_mul(*d))?)
}

/// The dimensions two tensors broadcast to, numpy style, if they do.
fn broadcast(a: &[i64], b: &[i64]) -> Option<Vec<i64>> {
    let rank = a.len().max(b.len());
    (0..rank)
        .map(|i| match (aligned(a, rank, i), aligned(b, rank, i)) {
            (x, y) if x == y || y == 1 => Some(x),
            (1, y) => Some(y),
            _ => None,
        })
        .collect()
}

/// Dimension `i` of `dims` seen as having `rank` dimensions, the missing leading
/// ones being 1.
fn aligned(dims: &[i64], rank: usize, i: usize) -> i64 {
    (i + dims.len()).checked_sub(rank).map_or(1, |at| dims[at])
}

/// [`shape_rule::MATRIX_PRODUCT`]
fn matrix_product(tile: [u32; 2], inputs: &[&[i64]]) -> Option<Plan> {
    let [a, b] = inputs else {
        return None;
    };
    let (a_batch, &[a_rows, summed]) = a.split_last_chunk()?;
    let (b_batch, &[inner, columns]) = b.split_last_chunk()?;
    if summed != inner {
        return None;
    }
    let (dims, rows, batches, steps) = if b_batch.is_empty() {
        // One matrix on the right: the batches on the left are more rows.
        let rows = a[..a.len() - 1]
            .iter()
            .try_fold(1i64, |n, d| n.checked_mul(*d))?;
        let dims = [&a[..a.len() - 1], &[columns]].concat();
        (dims, rows, 1, [0, 0])
    } else {
        let batch = broadcast(a_batch, b_batch)?;
        let batches = batch.iter().try_fold(1i64, |n, d| n.checked_mul(*d))?;
        // Each side has every batch, or one for all of them.
        let step = |own: &[i64], matrix: i64| {
            let own: i64 = own.iter().product();
            match own {
                _ if own == batches => Some(matrix),
                1 => Some(0),
                _ => None,
            }
        };
        let steps = [
            step(a_batch, a_rows.checked_mul(inner)?)?,
            step(b_batch, inner.checked_mul(columns)?)?,
        ];
        let dims = [batch.as_slice(), &[a_rows, columns]].concat();
        (dims, a_rows, batches, steps)
    };
    // The shader indexes all three with 32 bits.
    for tensor in [a, b, dims.as_slice()] {
        count(tensor)?;
    }
    let [rows, inner, columns, batches] =
        [size(rows)?, size(inner)?, size(columns)?, size(batches)?];
    let [a_step, b_step] = steps.map(|s| u32::try_from(s).ok());
    Some(Plan {
        dims,
        uniform: vec![rows, inner, columns, a_step?, b_step?, 0, 0, 0],
        workgroups: [columns.div_ceil(tile[1]), rows.div_ceil(tile[0]), batches],
    })
}

/// The most dimensions that differ in how their operands broadcast.
const RANK: usize = 8;

/// [`shape_rule::ELEMENTWISE`]
fn elementwise(tile: [u32; 2], inputs: &[&[i64]]) -> Option<Plan> {
    let (a, b) = match inputs {
        [a] => (*a, None),
        [a, b] => (*a, Some(*b)),
        _ => return None,
    };
    let dims = match b {
        Some(b) => broadcast(a, b)?,
        None => a.to_vec(),
    };
    count(&dims)?;
    // For each dimension of the result, how far one step along it moves in each
    // operand: zero where that operand repeats.
    let operands = [Some(a), b];
    let mut steps = vec![[0u32; 2]; dims.len()];
    let mut next = [1u32; 2];
    for i in (0..dims.len()).rev() {
        for (operand, dims_of) in operands.iter().enumerate() {
            let follows = dims_of.is_some_and(|o| aligned(o, dims.len(), i) == dims[i]);
            if follows && dims[i] != 1 {
                steps[i][operand] = next[operand];
                // At most the count of elements.
                next[operand] *= size(dims[i])?;
            }
        }
    }
    strided(tile, dims, &steps)
}

/// [`shape_rule::PERMUTE`]
fn permute(tile: [u32; 2], parameters: &[u32], inputs: &[&[i64]]) -> Option<Plan> {
    let [a] = *inputs else {
        return None;
    };
    count(a)?;
    let order: Vec<usize> = match parameters {
        [] => (0..a.len()).rev().collect(),
        order => order.iter().map(|&d| d as usize).collect(),
    };
    let mut sorted = order.clone();
    sorted.sort_unstable();
    if !sorted.into_iter().eq(0..a.len()) {
        return None;
    }
    let dims = order.iter().map(|&d| a[d]).collect();
    let steps = order
        .iter()
        .map(|&d| Some([size(a[d + 1..].iter().product())?, 0]))
        .collect::<Option<Vec<_>>>()?;
    strided(tile, dims, &steps)
}

/// The plan of an element-wise shader computing a result of `dims`, one step
/// along each of which moves `steps` elements in each of two operands.
fn strided(tile: [u32; 2], dims: Vec<i64>, steps: &[[u32; 2]]) -> Option<Plan> {
    let elements = count(&dims)?;
    // From the innermost out, the extents and steps, joining a dimension to the
    // one inside it where stepping along both is stepping on in each operand.
    let mut groups: Vec<(u32, [u32; 2])> = Vec::new();
    for (&dim, &step) in dims.iter().zip(steps).rev() {
        if dim == 1 {
            continue;
        }
        let extent = size(dim)?;
        match groups.last_mut() {
            Some((joined, inner))
                if (0..2)
                    .all(|o| u64::from(step[o]) == u64::from(inner[o]) * u64::from(*joined)) =>
            {
                // The product fits, being at most the count of elements.
                *joined *= extent;
            }
            _ => groups.push((extent, step)),
        }
    }
    if groups.len() > RANK {
        return None;
    }
    let mut uniform = vec![0; 4 + 3 * RANK];
    uniform[0] = elements;
    uniform[1] = groups.len() as u32;
    for (d, (extent, steps)) in groups.iter().enumerate() {
        uniform[4 + d] = *extent;
        for operand in 0..2 {
            uniform[4 + RANK * (1 + operand) + d] = steps[operand];
        }
    }
    let covered = tile[0].checked_mul(tile[1])?;
    Some(Plan {
        dims,
        uniform,
        workgroups: [elements.div_ceil(covered), 1, 1],
    })
}

/// [`shape_rule::RESHAPE`], of an input of dimensions `a` to what `shape` holds.
fn reshape(parameters: &[u32], a: &[i64], shape: &Tensor) -> Option<Plan> {
    let [allowzero] = *parameters else {
        return None;
    };
    // A shape that does not fit is for the CPU to report.
    let dims = ops::reshaped(a, shape, allowzero != 0).ok()?;
    count(&dims)?;
    Some(Plan {
        dims,
        uniform: Vec::new(),
        workgroups: [0; 3],
    })
}

/// The plan of a shader copying to a result of `dims` the elements of an input
/// starting at `first`, one step along each dimension of the result moving as
/// many elements in it as `steps` says. An empty result is left to the CPU.
fn copied(tile: [u32; 2], dims: Vec<i64>, first: i64, steps: &[i64]) -> Option<Plan> {
    count(&dims).filter(|&n| n > 0)?;
    // Backwards steps count on by wrapping round, as the shader's sums do.
    let steps: Vec<[u32; 2]> = steps.iter().map(|&s| [s as u32, 0]).collect();
    let mut plan = strided(tile, dims, &steps)?;
    plan.uniform[2] = first as u32;
    Some(plan)
}

/// How far one step along each dimension of a tensor of `dims` moves.
fn strides(dims: &[i64]) -> Vec<i64> {
    (0..dims.len())
        .map(|d| dims[d + 1..].iter().product())
        .collect()
}

/// [`shape_rule::SLICE`], of an input of dimensions `a`.
fn slice(tile: [u32; 2], parameters: &[u32], a: &[i64], host: &[&Tensor]) -> Option<Plan> {
    let [axes, steps] = *parameters else {
        return None;
    };
    count(a)?;
    let mut given = host.iter().copied();
    let (starts, ends) = (given.next()?, given.next()?);
    let axes = if axes != 0 { Some(given.next()?) } else { None };
    let steps = if steps != 0 {
        Some(given.next()?)
    } else {
        None
    };
    // A slice that does not fit is for the CPU to report.
    let taken = ops::sliced(a, starts, ends, axes, steps).ok()?;
    let strides = strides(a);
    let dims = taken.iter().map(|t| t.2).collect();
    let first = taken.iter().zip(&strides).map(|(t, s)| t.0 * s).sum();
    let steps: Vec<i64> = taken.iter().zip(&strides).map(|(t, s)| t.1 * s).collect();
    copied(tile, dims, first, &steps)
}

/// [`shape_rule::TAKE`], of an input of dimensions `a`.
fn take(tile: [u32; 2], parameters: &[u32], a: &[i64], indices: &Tensor) -> Option<Plan> {
    let [along] = *parameters else {
        return None;
    };
    let along = usize::try_from(along).ok().filter(|&d| d < a.len())?;
    count(a)?;
    if indices.dims.len() > 1 {
        return None;
    }
    let size = a[along];
    let places: Vec<i64> = ops::integers(indices)
        .ok()?
        .into_iter()
        .map(|i| (-size..size).contains(&i).then(|| (i + size) % size))
        .collect::<Option<_>>()?;
    let first = *places.first()?;
    if !places
        .iter()
        .copied()
        .eq(first..first + places.len() as i64)
    {
        return None;
    }
    let strides = strides(a);
    let dims = [&a[..along], &indices.dims, &a[along + 1..]].concat();
    let step = vec![strides[along]; indices.dims.len()];
    let steps = [&strides[..along], &step, &strides[along + 1..]].concat();
    copied(tile, dims, first * strides[along], &steps)
}

/// [`shape_rule::EXPAND`], of an input of dimensions `a`.
fn expand(tile: [u32; 2], a: &[i64], shape: &Tensor) -> Option<Plan> {
    count(a)?;
    let shape = ops::integers(shape).ok()?;
    if shape.iter().any(|&d| d < 0) {
        return None;
    }
    let dims = ops::broadcast_dims(a, &shape).ok()?;
    let lead = dims.len() - a.len();
    let strides = strides(a);
    // Along a dimension the input repeats, a step stays where it is.
    let steps: Vec<i64> = (0..dims.len())
        .map(|d| match d.checked_sub(lead) {
            Some(d) if a[d] != 1 => strides[d],
            _ => 0,
        })
        .collect();
    copied(tile, dims, 0, &steps)
}

/// A result of `dims` holding the data of an input, for no shader to run.
fn view(dims: Vec<i64>) -> Option<Plan> {
    count(&dims)?;
    Some(Plan {
        dims,
        uniform: Vec::new(),
        workgroups: [0; 3],
    })
}

/// [`shape_rule::CONCAT`]
fn concat(tile: [u32; 2], parameters: &[u32], inputs: &[&[i64]]) -> Option<Plan> {
    let ([along], [a, b]) = (parameters, inputs) else {
        return None;
    };
    let along = usize::try_from(*along).ok().filter(|&d| d < a.len())?;
    let others = |dims: &[i64]| [&dims[..along], &dims[along + 1..]].concat();
    if a.len() != b.len() || others(a) != others(b) {
        return None;
    }
    // Neither may be empty, as no buffer is.
    count(a).filter(|&n| n > 0)?;
    count(b).filter(|&n| n > 0)?;
    let mut dims = a.to_vec();
    dims[along] += b[along];
    let elements = count(&dims)?;
    let after: i64 = dims[along + 1..].iter().product();
    let blocks = [size(a[along] * after)?, size(b[along] * after)?];
    let covered = tile[0].checked_mul(tile[1])?;
    Some(Plan {
        dims,
        uniform: vec![elements, blocks[0], blocks[1], 0],
        workgroups: [elements.div_ceil(covered), 1, 1],
    })
}

/// [`shape_rule::QUANTIZED_PRODUCT`]
fn quantized_product(tile: [u32; 2], parameters: &[u32], inputs: &[&[i64]]) -> Option<Plan> {
    let &[k, n, block] = parameters else {
        return None;
    };
    let (a, weights, scales, zeros) = match *inputs {
        [a, weights, scales] => (a, weights, scales, None),
        [a, weights, scales, zeros] => (a, weights, scales, Some(zeros)),
        _ => return None,
    };
    // The shader reads whole blocks, two words of eight weights at a time.
    if !block.is_power_of_two() || block < 16 || !k.is_multiple_of(block) {
        return None;
    }
    let blocks = k / block;
    let (&summed, leading) = a.split_last()?;
    let expected = [n, blocks, block / 2].map(i64::from);
    // Zero points are packed two to a byte, a column starting a byte.
    let zero_stride = blocks.div_ceil(2);
    let holds = |dims: &[i64], rows: u32, columns: u32| {
        count(dims).is_some_and(|c| u64::from(c) == u64::from(rows) * u64::from(columns))
    };
    if summed != i64::from(k)
        || weights != expected
        || !holds(scales, n, blocks)
        || zeros.is_some_and(|z| !holds(z, n, zero_stride))
    {
        return None;
    }
    let rows = leading.iter().try_fold(1i64, |n, d| n.checked_mul(*d))?;
    let dims = [leading, &[i64::from(n)]].concat();
    // The shader indexes all of these with 32 bits.
    for tensor in [a, weights, dims.as_slice()] {
        count(tensor)?;
    }
    let rows = size(rows)?;
    Some(Plan {
        dims,
        uniform: vec![rows, k, n, blocks, block / 8, zero_stride, 0, 0],
        workgroups: [n.div_ceil(tile[1]), rows.div_ceil(tile[0]), 1],
    })
}

/// [`shape_rule::SOFTMAX`]
fn softmax(tile: [u32; 2], parameters: &[u32], inputs: &[&[i64]]) -> Option<Plan> {
    let (&[axis], &[a]) = (parameters, inputs) else {
        return None;
    };
    lines(tile, a, usize::try_from(axis).ok()?, a.to_vec())
}

/// [`shape_rule::MEAN`], of an input of dimensions `a` along the axis `axes`
/// holds.
fn mean(tile: [u32; 2], parameters: &[u32], a: &[i64], axes: &Tensor) -> Option<Plan> {
    let [keepdims] = *parameters else {
        return None;
    };
    let (words, rest) = axes.data.as_chunks();
    let ([axis], true) = (words, rest.is_empty()) else {
        return None;
    };
    // An axis counts from the end if negative.
    let axis = i64::from_le_bytes(*axis);
    let rank = i64::try_from(a.len()).ok()?;
    let axis = if axis < 0 {
        axis.checked_add(rank)?
    } else {
        axis
    };
    let axis = usize::try_from(axis).ok().filter(|axis| *axis < a.len())?;
    let mut dims = a.to_vec();
    match keepdims {
        0 => {
            dims.remove(axis);
        }
        _ => dims[axis] = 1,
    }
    lines(tile, a, axis, dims)
}

/// The plan of a shader computing a result of `dims` from the lines of an input
/// of dimensions `a` along `axis`.
fn lines(tile: [u32; 2], a: &[i64], axis: usize, dims: Vec<i64>) -> Option<Plan> {
    let length = size(*a.get(axis)?)?;
    // No dimension is zero if their product is a size.
    let elements = count(a)?;
    let stride = a[axis + 1..].iter().product();
    let lines = elements / length;
    let covered = tile[0].checked_mul(tile[1])?;
    Some(Plan {
        dims,
        uniform: vec![lines, length, size(stride)?, 0],
        workgroups: [lines.div_ceil(covered), 1, 1],
    })
}

/// The plan of every dispatch of `program`, called with `arguments`, `None`
/// standing for an operand left out; `None` if any dispatch is not covered.
fn plan_all(program: &Program, arguments: &[Option<&Tensor>]) -> Result<Option<Vec<Plan>>, String> {
    let mut plans: Vec<Plan> = Vec::with_capacity(program.dispatches.len());
    for dispatch in &program.dispatches {
        let mut inputs: Vec<&[i64]> = Vec::with_capacity(dispatch.inputs.len());
        for (at, &value) in dispatch.inputs.iter().enumerate() {
            let (element, dims) = match value.checked_sub(arguments.len()) {
                None => match arguments[value] {
                    Some(argument) => (argument.dtype, argument.dims.as_slice()),
                    None => return Err("a dispatch reads an operand left out".into()),
                },
                Some(index) => (dtype::F32, plans[index].dims.as_slice()),
            };
            if element != element_type(dispatch.rule, at) {
                return Ok(None);
            }
            inputs.push(dims);
        }
        let next = if dispatch.reads_on_the_host() {
            // What the host reads must be arguments.
            let host: Option<Vec<&Tensor>> = dispatch
                .inputs
                .iter()
                .skip(1)
                .map(|&value| arguments.get(value).copied().flatten())
                .collect();
            let (tile, parameters) = (dispatch.tile, &dispatch.parameters);
            match (inputs.first(), host.as_deref()) {
                (Some(&a), Some(host)) => match (dispatch.rule, host) {
                    (shape_rule::RESHAPE, &[shape]) => reshape(parameters, a, shape),
                    (shape_rule::MEAN, &[axes]) => mean(tile, parameters, a, axes),
                    (shape_rule::SLICE, host) => slice(tile, parameters, a, host),
                    (shape_rule::TAKE, &[indices]) => take(tile, parameters, a, indices),
                    (shape_rule::EXPAND, &[shape]) => expand(tile, a, shape),
                    (shape_rule::UNSQUEEZE, &[axes]) => {
                        ops::unsqueezed(a, axes).ok().and_then(view)
                    }
                    (shape_rule::SQUEEZE, &[axes]) => {
                        ops::squeezed(a, Some(axes)).ok().and_then(view)
                    }
                    _ => None,
                },
                _ => None,
            }
        } else {
            plan(dispatch.rule, dispatch.tile, &dispatch.parameters, &inputs)?
        };
        match next {
            Some(next) => plans.push(next),
            None => return Ok(None),
        }
    }
    Ok(Some(plans))
}

/// The name of an element type, for the timeline.
fn element_name(code: i32) -> &'static str {
    match code {
        dtype::F32 => "f32",
        dtype::U8 => "u8",
        dtype::I8 => "i8",
        dtype::I32 => "i32",
        dtype::I64 => "i64",
        dtype::BOOL => "bool",
        dtype::F16 => "f16",
        _ => "?",
    }
}

/// Dimensions as `2x3`, for the timeline.
fn dims_text(dims: &[i64]) -> String {
    match dims {
        [] => "scalar".into(),
        dims => dims
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join("x"),
    }
}

/// What a shape rule computes, for the timeline.
fn rule_name(rule: i32) -> &'static str {
    match rule {
        shape_rule::MATRIX_PRODUCT => "matmul",
        shape_rule::ELEMENTWISE => "element-wise",
        shape_rule::QUANTIZED_PRODUCT => "matmul_nbits",
        shape_rule::SOFTMAX => "softmax",
        shape_rule::PERMUTE => "permute",
        shape_rule::RESHAPE => "reshape",
        shape_rule::MEAN => "mean_dim",
        shape_rule::SLICE => "slice",
        shape_rule::TAKE => "take",
        shape_rule::EXPAND => "expand",
        shape_rule::UNSQUEEZE => "unsqueeze_dims",
        shape_rule::SQUEEZE => "squeeze_dims",
        shape_rule::CONCAT => "cat",
        _ => "?",
    }
}

/// A value of a program, for the timeline: `a3` is its fourth argument and `d2`
/// the result of its third dispatch.
fn value_name(value: usize, arguments: usize) -> String {
    match value.checked_sub(arguments) {
        None => format!("a{value}"),
        Some(dispatch) => format!("d{dispatch}"),
    }
}

/// The GPU, saying which, or why there is none.
fn open() -> Option<Gpu> {
    match Gpu::new() {
        Ok(gpu) => {
            progress::say(&format!("gpu: {}", gpu.name()));
            Some(gpu)
        }
        Err(error) => {
            progress::say(&format!("gpu: {error}; running on the CPU"));
            None
        }
    }
}

/// The bytes of a result of these dimensions.
fn bytes(dims: &[i64]) -> u64 {
    4 * dims.iter().product::<i64>() as u64
}

/// `data` filled up to whole words, which buffers are made of.
fn whole_words(data: &[u8]) -> Cow<'_, [u8]> {
    if data.len().is_multiple_of(4) {
        return Cow::Borrowed(data);
    }
    let mut filled = data.to_vec();
    filled.resize(data.len().next_multiple_of(4), 0);
    Cow::Owned(filled)
}

impl Accelerator {
    /// Drops the uploaded weights, whose copies on the host may be replaced.
    pub fn forget_weights(&mut self) {
        self.weights.clear();
    }

    /// Computes the function `program` of `shaders` on `arguments`, returning its
    /// results. `None` if it was not run, because there is no GPU or some
    /// operation is beyond its rule or the GPU. An argument that is `None` is an
    /// operand left out. `is_weight` says which arguments never change, so that
    /// their upload can be kept.
    pub fn run(
        &mut self,
        shaders: &[&str],
        program: &[i64],
        arguments: &[Option<&Tensor>],
        is_weight: impl Fn(&Tensor) -> bool,
    ) -> Result<Option<Vec<Tensor>>, String> {
        let began = Instant::now();
        let words = program;
        let program = read(program, shaders.len(), arguments.len())?;
        let Some(plans) = plan_all(&program, arguments)? else {
            return Ok(None);
        };
        // What the timeline says of the call, which is built only if there is one.
        let tracing = timings::recording();
        let views = program.dispatches.iter().filter(|d| d.is_view()).count();
        let shader_numbers: Vec<u32> = match tracing {
            true => shaders.iter().map(|text| timings::shader(text)).collect(),
            false => Vec::new(),
        };
        if tracing {
            let (call, number) = (timings::call(), timings::program(words));
            let count = program.dispatches.len();
            let summary = format!("{count} dispatches ({views} views)");
            let row = format!("p\t{number}\t{call}\t{count}\t{views}");
            let note = Some(format!("{summary}\n{row}"));
            timings::span(Lane::Host, "plan", began, began.elapsed(), note, 0);
            timings::describe(format!(
                "GPU call #{call}, program {number}: {summary}\n{row}"
            ));
        }
        let Some(gpu) = self.gpu.get_or_insert_with(open) else {
            return Ok(None);
        };
        // The arguments some dispatch reads there, the only ones the GPU needs.
        let mut read_by_one = vec![false; arguments.len()];
        for &value in program.dispatches.iter().flat_map(Dispatch::on_the_gpu) {
            if let Some(read) = read_by_one.get_mut(value) {
                *read = true;
            }
        }
        let needed: Vec<Option<&Tensor>> = arguments
            .iter()
            .zip(read_by_one)
            .map(|(argument, read)| argument.filter(|_| read))
            .collect();
        let uploads = needed
            .iter()
            .flatten()
            .map(|a| a.data.len().next_multiple_of(4) as u64);
        let mut sizes = uploads.chain(plans.iter().map(|p| bytes(&p.dims)));
        let too_wide = |p: &Plan| p.workgroups.iter().any(|n| *n > gpu.most_workgroups());
        if sizes.any(|size| size > gpu.largest_buffer()) || plans.iter().any(too_wide) {
            return Ok(None);
        }

        for dispatch in program.dispatches.iter().filter(|d| !d.is_view()) {
            let shader = shaders[dispatch.shader];
            if !self.pipelines.contains_key(shader) {
                let compiling = Instant::now();
                let compiled = gpu.compile(shader)?;
                self.pipelines.insert(shader.to_string(), compiled);
                if tracing {
                    let number = shader_numbers[dispatch.shader];
                    let note = format!("shader {number}, compiled once\nc\t{number}");
                    let took = compiling.elapsed();
                    timings::span(Lane::Host, "compile", compiling, took, Some(note), 0);
                }
            }
        }
        let uploading = Instant::now();
        let (mut sent, mut kept, mut moved) = (0usize, 0usize, 0u64);
        let (sources, mut rows) = (timings::sources(), String::new());
        // A buffer for every value read or computed, the arguments first.
        let mut buffers = Vec::with_capacity(arguments.len() + plans.len());
        for (index, argument) in needed.into_iter().enumerate() {
            let upload = |a: &Tensor| gpu.upload(&whole_words(&a.data));
            let mut role = "";
            let buffer = match argument {
                None => None,
                Some(argument) if is_weight(argument) => {
                    Some(match self.weights.get(&address(argument)) {
                        Some(already) => {
                            kept += 1;
                            role = "weight, already on the GPU";
                            already.clone()
                        }
                        None => {
                            let uploaded = upload(argument)?;
                            sent += 1;
                            moved += argument.data.len() as u64;
                            role = "weight, first upload";
                            self.weights.insert(address(argument), uploaded.clone());
                            uploaded
                        }
                    })
                }
                Some(argument) => {
                    sent += 1;
                    moved += argument.data.len() as u64;
                    role = "activation";
                    Some(upload(argument)?)
                }
            };
            if let (true, Some(argument)) = (tracing, argument) {
                let source = sources.get(index).map_or("?", String::as_str);
                rows += &format!(
                    "\nu\t{index}\t{}\t{}\t{}\t{role}\t{source}",
                    element_name(argument.dtype),
                    dims_text(&argument.dims),
                    argument.data.len()
                );
            }
            buffers.push(buffer);
        }
        if tracing {
            let note = format!("{sent} buffers, {kept} weights already there{rows}");
            let took = uploading.elapsed();
            timings::span(Lane::Host, "upload", uploading, took, Some(note.clone()), 0);
            if sent > 0 {
                timings::span(Lane::Movement, "upload", uploading, took, Some(note), moved);
            }
        }
        let allocating = Instant::now();
        let mut allocated = 0u64;
        let mut rows = String::new();
        for (index, (dispatch, plan)) in program.dispatches.iter().zip(&plans).enumerate() {
            let buffer = if dispatch.is_view() {
                // The same data: `wgpu` buffers are shared by their handles.
                buffers.get(dispatch.inputs[0]).cloned().flatten()
            } else {
                let size = usize::try_from(bytes(&plan.dims)).map_err(|e| e.to_string())?;
                allocated += size as u64;
                if tracing {
                    rows += &format!("\na\t{index}\t{}\t{size}", dims_text(&plan.dims));
                }
                Some(gpu.storage(size)?)
            };
            buffers.push(buffer);
        }
        if tracing {
            let note = format!(
                "{} for results{rows}",
                crate::bytes_text(allocated as usize)
            );
            timings::span(
                Lane::Host,
                "allocate",
                allocating,
                allocating.elapsed(),
                Some(note),
                0,
            );
        }
        // Planning found every value a dispatch reads, and results are computed.
        let buffer = |value: usize| buffers[value].as_ref().ok_or("a value has no buffer");
        let passes: Vec<Pass> = program
            .dispatches
            .iter()
            .zip(&plans)
            .enumerate()
            .filter(|(_, (dispatch, _))| !dispatch.is_view())
            .map(|(index, (dispatch, plan))| {
                let result = arguments.len() + index;
                Ok(Pass {
                    pipeline: &self.pipelines[shaders[dispatch.shader]],
                    buffers: dispatch
                        .on_the_gpu()
                        .iter()
                        .chain([&result])
                        .map(|&value| buffer(value))
                        .collect::<Result<_, _>>()?,
                    uniform: Some(plan.uniform.iter().flat_map(|w| w.to_le_bytes()).collect()),
                    workgroups: plan.workgroups,
                })
            })
            .collect::<Result<_, String>>()?;
        let results: Vec<&wgpu::Buffer> = program
            .outputs
            .iter()
            .map(|&v| buffer(v))
            .collect::<Result<_, _>>()?;
        if tracing {
            // What the steps that follow say of themselves.
            let (count, mut record) = (passes.len(), String::new());
            for (index, (dispatch, plan)) in program.dispatches.iter().zip(&plans).enumerate() {
                let shader = match dispatch.is_view() {
                    true => "-".to_string(),
                    false => shader_numbers[dispatch.shader].to_string(),
                };
                let inputs: Vec<String> = dispatch
                    .inputs
                    .iter()
                    .map(|&value| value_name(value, arguments.len()))
                    .collect();
                let [x, y, z] = plan.workgroups;
                record += &format!(
                    "\nd\t{index}\t{shader}\t{}\t{x},{y},{z}\t{}\t{}",
                    rule_name(dispatch.rule),
                    inputs.join(","),
                    dims_text(&plan.dims)
                );
            }
            let mut back = format!("{} results", program.outputs.len());
            for &value in &program.outputs {
                let index = value - arguments.len();
                let dims = &plans[index].dims;
                back += &format!("\nr\t{index}\t{}\t{}", dims_text(dims), bytes(dims));
            }
            timings::describe_step("record", format!("{count} dispatches{record}"));
            timings::describe_step("gpu", format!("{count} dispatches{record}"));
            timings::describe_step("read", back);
        }
        let data = gpu.run(&passes, &results);
        timings::forget_steps();
        let data = data?;
        let tensors = program
            .outputs
            .iter()
            .zip(data)
            .map(|(&value, data)| Tensor {
                dtype: dtype::F32,
                dims: plans[value - arguments.len()].dims.clone(),
                data: Arc::new(data),
            })
            .collect();
        Ok(Some(tensors))
    }
}

#[cfg(test)]
mod tests;
