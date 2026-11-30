//! Computing a compiled function with the shaders the compiler made for it, on
//! behalf of `runtime_wgpu_run`.
//!
//! The function's operations are planned first, all of them, and then run in a
//! single submission: the values between them never leave the GPU. Its
//! arguments are uploaded and its results read back every time, except for
//! weights, which stay on the GPU once there.

use std::collections::HashMap;
use std::rc::Rc;

use super::{Gpu, Pass, shape_rule};
use crate::{Tensor, address, dtype};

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
    inputs: Vec<usize>,
}

/// A compiled function.
#[derive(Debug, PartialEq)]
struct Program {
    dispatches: Vec<Dispatch>,
    /// The values returned.
    outputs: Vec<usize>,
}

/// Reads a program: the count of dispatches; for each one its shader, shape rule,
/// tile rows and columns, how many values it reads and which; then how many
/// values are returned and which.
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
        let shader = next(shaders, "a shader")?;
        let rule = next(small, "a shape rule")? as i32;
        let tile = [next(small, "a tile")? as u32, next(small, "a tile")? as u32];
        if tile.contains(&0) {
            return Err("a tile cannot be empty".into());
        }
        let inputs = next(small, "a number of inputs")?;
        // Only what is already computed.
        let inputs = (0..inputs)
            .map(|_| next(arguments + index, "an input"))
            .collect::<Result<_, _>>()?;
        dispatches.push(Dispatch {
            shader,
            rule,
            tile,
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
fn plan(rule: i32, tile: [u32; 2], inputs: &[&[i64]]) -> Result<Option<Plan>, String> {
    match rule {
        shape_rule::MATRIX_PRODUCT => Ok(matrix_product(tile, inputs)),
        shape_rule::ELEMENTWISE => Ok(elementwise(tile, inputs)),
        other => Err(format!("unknown shape rule {other}")),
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
    let elements = count(&dims)?;
    let operands = [Some(a), b];
    // From the innermost out, the extents and whether each operand follows them,
    // joining neighbours that are alike.
    let mut groups: Vec<(u32, [bool; 2])> = Vec::new();
    for i in (0..dims.len()).rev() {
        if dims[i] == 1 {
            continue;
        }
        let follows = operands.map(|o| o.is_some_and(|o| aligned(o, dims.len(), i) == dims[i]));
        let extent = size(dims[i])?;
        match groups.last_mut() {
            // The product fits, being at most the count of elements.
            Some((joined, same)) if *same == follows => *joined *= extent,
            _ => groups.push((extent, follows)),
        }
    }
    if groups.len() > RANK {
        return None;
    }
    let mut uniform = vec![0; 4 + 3 * RANK];
    uniform[0] = elements;
    uniform[1] = groups.len() as u32;
    let mut steps = [1u32; 2];
    for (d, (extent, follows)) in groups.iter().enumerate() {
        uniform[4 + d] = *extent;
        for operand in 0..2 {
            if follows[operand] {
                uniform[4 + RANK * (1 + operand) + d] = steps[operand];
                steps[operand] *= extent;
            }
        }
    }
    let covered = tile[0].checked_mul(tile[1])?;
    Some(Plan {
        dims,
        uniform,
        workgroups: [elements.div_ceil(covered), 1, 1],
    })
}

/// The plan of every dispatch of `program`, called with arguments of these
/// dimensions; `None` if any is not covered.
fn plan_all(program: &Program, arguments: &[&[i64]]) -> Result<Option<Vec<Plan>>, String> {
    let mut plans: Vec<Plan> = Vec::with_capacity(program.dispatches.len());
    for dispatch in &program.dispatches {
        let inputs: Vec<&[i64]> = dispatch
            .inputs
            .iter()
            .map(|&value| match value.checked_sub(arguments.len()) {
                None => arguments[value],
                Some(index) => plans[index].dims.as_slice(),
            })
            .collect();
        match plan(dispatch.rule, dispatch.tile, &inputs)? {
            Some(next) => plans.push(next),
            None => return Ok(None),
        }
    }
    Ok(Some(plans))
}

/// The GPU, saying on the standard error which, or why there is none.
fn open() -> Option<Gpu> {
    match Gpu::new() {
        Ok(gpu) => {
            eprintln!("gpu: {}", gpu.name());
            Some(gpu)
        }
        Err(error) => {
            eprintln!("gpu: {error}; running on the CPU");
            None
        }
    }
}

/// The bytes of a result of these dimensions.
fn bytes(dims: &[i64]) -> u64 {
    4 * dims.iter().product::<i64>() as u64
}

impl Accelerator {
    /// Drops the uploaded weights, whose copies on the host may be replaced.
    pub fn forget_weights(&mut self) {
        self.weights.clear();
    }

    /// Computes the function `program` of `shaders` on `arguments`, returning its
    /// results. `None` if it was not run, because there is no GPU or some
    /// operation is beyond its rule or the GPU. `is_weight` says which arguments
    /// never change, so that their upload can be kept.
    pub fn run(
        &mut self,
        shaders: &[&str],
        program: &[i64],
        arguments: &[&Tensor],
        is_weight: impl Fn(&Tensor) -> bool,
    ) -> Result<Option<Vec<Tensor>>, String> {
        let program = read(program, shaders.len(), arguments.len())?;
        if arguments.iter().any(|a| a.dtype != dtype::F32) {
            return Ok(None);
        }
        let dims: Vec<&[i64]> = arguments.iter().map(|a| a.dims.as_slice()).collect();
        let Some(plans) = plan_all(&program, &dims)? else {
            return Ok(None);
        };
        let Some(gpu) = self.gpu.get_or_insert_with(open) else {
            return Ok(None);
        };
        let uploads = arguments.iter().map(|a| a.data.len() as u64);
        let mut sizes = uploads.chain(plans.iter().map(|p| bytes(&p.dims)));
        let too_wide = |p: &Plan| p.workgroups.iter().any(|n| *n > gpu.most_workgroups());
        if sizes.any(|size| size > gpu.largest_buffer()) || plans.iter().any(too_wide) {
            return Ok(None);
        }

        for dispatch in &program.dispatches {
            let shader = shaders[dispatch.shader];
            if !self.pipelines.contains_key(shader) {
                let compiled = gpu.compile(shader)?;
                self.pipelines.insert(shader.to_string(), compiled);
            }
        }
        // A buffer for every value, the arguments first.
        let mut buffers = Vec::with_capacity(arguments.len() + plans.len());
        for argument in arguments {
            let buffer = if is_weight(argument) {
                match self.weights.get(&address(argument)) {
                    Some(kept) => kept.clone(),
                    None => {
                        let uploaded = gpu.upload(&argument.data)?;
                        self.weights.insert(address(argument), uploaded.clone());
                        uploaded
                    }
                }
            } else {
                gpu.upload(&argument.data)?
            };
            buffers.push(buffer);
        }
        for plan in &plans {
            let size = usize::try_from(bytes(&plan.dims)).map_err(|e| e.to_string())?;
            buffers.push(gpu.storage(size)?);
        }
        let passes: Vec<Pass> = program
            .dispatches
            .iter()
            .zip(&plans)
            .enumerate()
            .map(|(index, (dispatch, plan))| {
                let result = arguments.len() + index;
                Pass {
                    pipeline: &self.pipelines[shaders[dispatch.shader]],
                    buffers: dispatch
                        .inputs
                        .iter()
                        .chain([&result])
                        .map(|&value| &buffers[value])
                        .collect(),
                    uniform: Some(plan.uniform.iter().flat_map(|w| w.to_le_bytes()).collect()),
                    workgroups: plan.workgroups,
                }
            })
            .collect();
        let results: Vec<&wgpu::Buffer> = program.outputs.iter().map(|&v| &buffers[v]).collect();
        let data = gpu.run(&passes, &results)?;
        let tensors = program
            .outputs
            .iter()
            .zip(data)
            .map(|(&value, data)| Tensor {
                dtype: dtype::F32,
                dims: plans[value - arguments.len()].dims.clone(),
                data: Rc::new(data),
            })
            .collect();
        Ok(Some(tensors))
    }
}

#[cfg(test)]
mod tests;
