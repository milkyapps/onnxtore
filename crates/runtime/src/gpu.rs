//! Runs WGSL compute shaders on the GPU through `wgpu`, whatever they compute:
//! the shaders come from the caller.

mod dispatch;
mod profile;

use std::sync::mpsc;
use std::time::{Duration, Instant};

use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::{BufferUsages, ErrorFilter};

pub(crate) use dispatch::Accelerator;
use profile::{Phase, Profile};

use crate::timings::{self, Lane};

/// How the shape of a dispatch's result, which is `f32`, follows from its
/// inputs: the rules of `runtime_wgpu_run`. Each says what its inputs are, `f32`
/// unless said otherwise, what the uniform buffer holds, as `u32`s, and what the
/// tile counts. Rules take no parameters unless they say which.
pub mod shape_rule {
    /// A matrix product of `a` and `b`, of two or more dimensions. Their
    /// leading ones, the batches, are equal or all of size one on a side; if `b`
    /// is a single matrix, the leading dimensions of `a` all count as rows.
    ///
    /// The uniforms are the rows, the size summed over, the columns, and how
    /// many elements `a` and `b` move from one batch to the next. A workgroup
    /// covers a tile of rows by columns; the batches are the third dimension.
    pub const MATRIX_PRODUCT: i32 = 0;

    /// An element-wise operation on one or two inputs, which broadcast as numpy
    /// has them.
    ///
    /// The uniforms are the count of elements, the rank, two zeros, then eight
    /// extents of the result and eight steps for each of two inputs, from the
    /// innermost dimension out, with neighbouring dimensions that behave alike
    /// joined. A workgroup covers as many elements as the tile's rows times its
    /// columns.
    pub const ELEMENTWISE: i32 = 1;

    /// `MatMulNBits` with 4 bit weights and no bias: `a` by the transpose of a
    /// matrix of `N` by `K`, kept in blocks along `K`. The parameters are `K`,
    /// `N` and the block size. The inputs are `a`, whose leading dimensions all
    /// count as rows, the `ui8` weights, the scales and, if any, the `ui8` zero
    /// points. The block size must divide `K`.
    ///
    /// The uniforms are the rows, `K`, `N`, the blocks along `K`, the words of
    /// weights in a block and the bytes of zero points of a column. A workgroup
    /// covers a tile of rows by columns of the result.
    pub const QUANTIZED_PRODUCT: i32 = 2;

    /// The softmax of one input along an axis, the parameter, counted from the
    /// start. The result has the dimensions of the input.
    ///
    /// The uniforms are the count of lines along the axis, the elements of a
    /// line and how far apart they are. A workgroup covers as many lines as the
    /// tile's rows times its columns.
    pub const SOFTMAX: i32 = 3;

    /// `Transpose` of one input. The parameters are, for each dimension of the
    /// result, the dimension of the input it is; none reverse them all.
    ///
    /// The uniforms are those of [`ELEMENTWISE`] for a single input, and so is
    /// what a workgroup covers.
    pub const PERMUTE: i32 = 4;

    /// `Reshape` of the first input to the dimensions the second, an `i64`
    /// argument, holds. The parameter is its `allowzero`.
    ///
    /// No shader runs: the result is the data of the input. The shader of such
    /// a dispatch is the count of shaders, and its tile is not used.
    pub const RESHAPE: i32 = 5;

    /// `ReduceMean` of the first input along one axis, which the second, an
    /// `i64` argument of one element, holds. The parameter is its `keepdims`.
    /// Only the first input is bound.
    ///
    /// The uniforms and what a workgroup covers are those of [`SOFTMAX`].
    pub const MEAN: i32 = 6;

    /// `Slice` of the first input; the others, `i64` arguments, are its starts
    /// and ends, then its axes and steps if the parameters, one for each, say
    /// they are given. Only the first input is bound.
    ///
    /// The uniforms are those of [`ELEMENTWISE`] for a single input, with the
    /// place of the first element taken in the third word, and so is what a
    /// workgroup covers.
    pub const SLICE: i32 = 7;

    /// `Gather` along the parameter, counted from the start, of the first
    /// input at the indices the second, an `i64` argument of one dimension at
    /// most, holds. These are to follow one another, and the rule declines
    /// otherwise. Only the first input is bound.
    ///
    /// The uniforms and what a workgroup covers are those of [`SLICE`].
    pub const TAKE: i32 = 8;

    /// `Expand` of the first input to the shape the second, an `i64` argument,
    /// holds. Only the first input is bound.
    ///
    /// The uniforms and what a workgroup covers are those of [`SLICE`].
    pub const EXPAND: i32 = 9;

    /// `Unsqueeze` of the first input at the axes the second, an `i64`
    /// argument, holds. No shader runs, as for [`RESHAPE`].
    pub const UNSQUEEZE: i32 = 10;

    /// `Squeeze` of the first input at the axes the second, an `i64` argument,
    /// holds. No shader runs, as for [`RESHAPE`].
    pub const SQUEEZE: i32 = 11;

    /// The two inputs, one after the other along the parameter, an axis counted
    /// from the start.
    ///
    /// The uniforms are the count of elements, then how many of each input come
    /// before the other's next. A workgroup covers as many elements as the
    /// tile's rows times its columns.
    pub const CONCAT: i32 = 12;

    /// Whether a rule gives the data of its first input another shape, with
    /// nothing to run.
    pub const fn is_view(rule: i32) -> bool {
        matches!(rule, RESHAPE | UNSQUEEZE | SQUEEZE)
    }
}

/// One dispatch of [`Gpu::run`].
pub struct Pass<'a> {
    pub pipeline: &'a wgpu::ComputePipeline,
    /// The storage buffers of group 0, in the order of their bindings.
    pub buffers: Vec<&'a wgpu::Buffer>,
    /// The contents of a uniform buffer to bind after them.
    pub uniform: Option<Vec<u8>>,
    pub workgroups: [u32; 3],
}

/// A GPU ready to run shaders.
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// `<adapter> (<backend>)`
    name: String,
    /// Where the time goes, when asked for.
    profile: Option<Profile>,
    /// For the GPU to say how long a submission's shaders ran, when profiling
    /// and the GPU can.
    clock: Option<Clock>,
}

/// Timestamps at the start and end of a compute pass.
struct Clock {
    queries: wgpu::QuerySet,
    /// Where the two timestamps are written before being copied out.
    resolved: wgpu::Buffer,
}

/// The bytes of the two timestamps.
const TIMESTAMPS: u64 = 16;

impl Gpu {
    /// The most capable GPU of the machine.
    pub fn new() -> Result<Self, String> {
        let instance = wgpu::Instance::default();
        let options = wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        };
        let adapter = pollster::block_on(instance.request_adapter(&options))
            .map_err(|e| format!("no GPU: {e}"))?;
        let info = adapter.get_info();
        let name = format!("{} ({})", info.name, info.backend);
        // Weights may be larger than the buffers every GPU must allow.
        let limits = adapter.limits();
        let profile = Profile::requested();
        let timed =
            profile.is_some() && adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let descriptor = wgpu::DeviceDescriptor {
            required_features: if timed {
                wgpu::Features::TIMESTAMP_QUERY
            } else {
                wgpu::Features::empty()
            },
            required_limits: wgpu::Limits {
                max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
                max_buffer_size: limits.max_buffer_size,
                ..Default::default()
            },
            ..Default::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&descriptor))
            .map_err(|e| format!("cannot use {name}: {e}"))?;
        let clock = timed.then(|| Clock {
            queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: None,
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            }),
            resolved: device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: TIMESTAMPS,
                usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
        });
        Ok(Self {
            device,
            queue,
            name,
            profile,
            clock,
        })
    }

    /// Does `action`, as part of `phase` if profiling.
    fn time<T>(&self, phase: Phase, action: impl FnOnce() -> T) -> T {
        match &self.profile {
            Some(profile) => profile.time(phase, action),
            None => action(),
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// The most bytes a buffer that a shader binds can hold.
    pub fn largest_buffer(&self) -> u64 {
        let limits = self.device.limits();
        limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
    }

    /// The most workgroups a dispatch can have along one dimension.
    pub fn most_workgroups(&self) -> u32 {
        self.device.limits().max_compute_workgroups_per_dimension
    }

    /// Dispatches `workgroups` of the entry point `main` of `shader` and returns
    /// what it wrote.
    ///
    /// The bindings of group 0 are storage buffers: the `inputs` in order, which
    /// the shader reads, then one of `output_bytes`, which it writes. Every size
    /// must be a positive multiple of 4.
    pub fn dispatch(
        &self,
        shader: &str,
        inputs: &[&[u8]],
        output_bytes: usize,
        workgroups: [u32; 3],
    ) -> Result<Vec<u8>, String> {
        let pipeline = self.compile(shader)?;
        let inputs = inputs
            .iter()
            .map(|contents| self.upload(contents))
            .collect::<Result<Vec<_>, _>>()?;
        let output = self.storage(output_bytes)?;
        let pass = Pass {
            pipeline: &pipeline,
            buffers: inputs.iter().chain([&output]).collect(),
            uniform: None,
            workgroups,
        };
        let mut read = self.run(&[pass], &[&output])?;
        read.pop().ok_or_else(|| "nothing was read".to_string())
    }

    /// The entry point `main` of `shader`, ready to dispatch.
    pub fn compile(&self, shader: &str) -> Result<wgpu::ComputePipeline, String> {
        let compile = || {
            let module = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: None,
                    source: wgpu::ShaderSource::Wgsl(shader.into()),
                });
            self.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: None,
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                })
        };
        self.time(Phase::Compile, || self.checked(compile))
    }

    /// A copy of `contents` on the GPU, for shaders to read.
    pub fn upload(&self, contents: &[u8]) -> Result<wgpu::Buffer, String> {
        words(contents.len())?;
        if let Some(profile) = &self.profile {
            profile.uploaded(contents.len());
        }
        let upload = || {
            self.device.create_buffer_init(&BufferInitDescriptor {
                label: None,
                contents,
                // Copied from when a result is the same data, only reshaped.
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            })
        };
        self.time(Phase::Upload, || self.checked(upload))
    }

    /// A buffer of `bytes` for a shader to write, which later passes can read.
    pub fn storage(&self, bytes: usize) -> Result<wgpu::Buffer, String> {
        words(bytes)?;
        let usage = BufferUsages::STORAGE | BufferUsages::COPY_SRC;
        let allocate = || self.buffer(bytes as u64, usage);
        self.time(Phase::Allocate, || self.checked(allocate))
    }

    /// Runs the passes in order, all in one submission, then returns what the
    /// buffers `results`, made by [`Gpu::storage`], ended up holding.
    pub fn run(&self, passes: &[Pass], results: &[&wgpu::Buffer]) -> Result<Vec<Vec<u8>>, String> {
        let recording = Instant::now();
        let (commands, copies) = self.time(Phase::Record, || {
            self.checked(|| self.record(passes, results))
        })?;
        let submitting = Instant::now();
        self.time(Phase::Submit, || {
            self.checked(|| self.queue.submit([commands]))
        })?;
        let waiting = Instant::now();
        self.time(Phase::Wait, || self.wait(&copies))?;
        let reading = Instant::now();
        let data = self.time(Phase::Read, || self.copy_out(&copies))?;
        let done = Instant::now();
        let mut shaders = None;
        if let Some(profile) = &self.profile {
            profile.submitted(passes.len());
            profile.read(data.iter().map(Vec::len).sum());
            if let Some(clock) = &self.clock {
                let ran = self.elapsed(clock)?;
                profile.ran(ran);
                shaders = Some(ran);
            }
        }
        if timings::recording() {
            let times = [recording, submitting, waiting, reading, done];
            self.show(
                passes.len(),
                times,
                data.iter().map(Vec::len).sum(),
                shaders,
            );
        }
        Ok(data)
    }

    /// Tells the timeline of the report how a submission of `dispatches` went: when
    /// each of its steps began, the last being when it ended, how many bytes came
    /// back and how long the shaders ran, if known.
    fn show(&self, dispatches: usize, times: [Instant; 5], read: usize, shaders: Option<Duration>) {
        let [recording, submitting, waiting, reading, done] = times;
        let work = format!("{dispatches} dispatches");
        let step = |lane, name, from: Instant, to: Instant, note: Option<String>, bytes| {
            let took = to.saturating_duration_since(from);
            timings::span(lane, name, from, took, note, bytes);
        };
        // What the call said of a step, after the first line, which says it here.
        let with_rows = |name: &str, first: String| match timings::step(name) {
            Some(text) => match text.split_once('\n') {
                Some((_, rows)) => format!("{first}\n{rows}"),
                None => first,
            },
            None => first,
        };
        let record = with_rows("record", work.clone());
        step(Lane::Host, "record", recording, submitting, Some(record), 0);
        step(Lane::Host, "submit", submitting, waiting, None, 0);
        step(Lane::Host, "wait", waiting, reading, Some(work.clone()), 0);
        let back = format!("{} read back", crate::bytes_text(read));
        let rows = with_rows("read", back.clone());
        step(Lane::Host, "read", reading, done, Some(rows.clone()), 0);
        let busy = match shaders {
            Some(ran) => format!("{work}; the shaders ran {:.0} µs", ran.as_secs_f64() * 1e6),
            None => work,
        };
        let busy = with_rows("gpu", busy);
        step(Lane::Device, "gpu", submitting, reading, Some(busy), 0);
        step(
            Lane::Movement,
            "read",
            reading,
            done,
            Some(rows),
            read as u64,
        );
    }

    /// The time between the two timestamps of the last submission, which must be
    /// done: Metal may not have written them before. Reading them takes a
    /// submission of its own, counted in no phase.
    fn elapsed(&self, clock: &Clock) -> Result<Duration, String> {
        let read = BufferUsages::MAP_READ | BufferUsages::COPY_DST;
        let (commands, copy) = self.checked(|| {
            let mut encoder = self.device.create_command_encoder(&Default::default());
            encoder.resolve_query_set(&clock.queries, 0..2, &clock.resolved, 0);
            let copy = self.buffer(TIMESTAMPS, read);
            encoder.copy_buffer_to_buffer(&clock.resolved, 0, &copy, 0, TIMESTAMPS);
            (encoder.finish(), copy)
        })?;
        self.checked(|| self.queue.submit([commands]))?;
        let copies = std::slice::from_ref(&copy);
        self.wait(copies)?;
        let bytes = self.copy_out(copies)?.concat();
        let (words, _) = bytes.as_chunks();
        let [start, end] = words else {
            return Err(format!("{}: expected two timestamps", self.name));
        };
        let ticks = u64::from_le_bytes(*end).saturating_sub(u64::from_le_bytes(*start));
        let nanoseconds = ticks as f64 * f64::from(self.queue.get_timestamp_period());
        Ok(Duration::from_nanos(nanoseconds as u64))
    }

    /// What `action` makes, unless the GPU rejects it.
    fn checked<T>(&self, action: impl FnOnce() -> T) -> Result<T, String> {
        // Without these, `wgpu` panics on a shader or buffer it rejects.
        let memory = self.device.push_error_scope(ErrorFilter::OutOfMemory);
        let validation = self.device.push_error_scope(ErrorFilter::Validation);
        let made = action();
        // In the reverse order of pushing.
        let rejected = pollster::block_on(validation.pop());
        let exhausted = pollster::block_on(memory.pop());
        match rejected.or(exhausted) {
            Some(error) => Err(format!("{}: {error}", self.name)),
            None => Ok(made),
        }
    }

    fn buffer(&self, size: u64, usage: BufferUsages) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    }

    /// The commands running the passes and then copying `results` to buffers the
    /// host can map, which are returned too. With a clock, the passes are timed.
    fn record(
        &self,
        passes: &[Pass],
        results: &[&wgpu::Buffer],
    ) -> (wgpu::CommandBuffer, Vec<wgpu::Buffer>) {
        let device = &self.device;
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let timestamp_writes =
                self.clock
                    .as_ref()
                    .map(|clock| wgpu::ComputePassTimestampWrites {
                        query_set: &clock.queries,
                        beginning_of_pass_write_index: Some(0),
                        end_of_pass_write_index: Some(1),
                    });
            // `wgpu` makes each dispatch wait for what it reads to be written.
            let mut compute = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes,
            });
            for pass in passes {
                let uniform = pass.uniform.as_deref().map(|contents| {
                    device.create_buffer_init(&BufferInitDescriptor {
                        label: None,
                        contents,
                        usage: BufferUsages::UNIFORM,
                    })
                });
                let entries: Vec<wgpu::BindGroupEntry> = pass
                    .buffers
                    .iter()
                    .copied()
                    .chain(&uniform)
                    .zip(0..)
                    .map(|(buffer, binding)| wgpu::BindGroupEntry {
                        binding,
                        resource: buffer.as_entire_binding(),
                    })
                    .collect();
                let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pass.pipeline.get_bind_group_layout(0),
                    entries: &entries,
                });
                compute.set_pipeline(pass.pipeline);
                compute.set_bind_group(0, &bindings, &[]);
                let [x, y, z] = pass.workgroups;
                compute.dispatch_workgroups(x, y, z);
            }
        }
        let copies = results
            .iter()
            .map(|result| {
                let size = result.size();
                let copy = self.buffer(size, BufferUsages::MAP_READ | BufferUsages::COPY_DST);
                encoder.copy_buffer_to_buffer(result, 0, &copy, 0, size);
                copy
            })
            .collect();
        (encoder.finish(), copies)
    }

    /// Waits for the GPU to be done with `buffers`, and maps them.
    fn wait(&self, buffers: &[wgpu::Buffer]) -> Result<(), String> {
        let (send, receive) = mpsc::channel();
        for buffer in buffers {
            let send = send.clone();
            buffer.map_async(wgpu::MapMode::Read, .., move |result| {
                // The receiver outlives the wait below.
                let _ = send.send(result);
            });
        }
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| self.fail(&e))?;
        for _ in buffers {
            receive
                .recv()
                .map_err(|e| self.fail(&e))?
                .map_err(|e| self.fail(&e))?;
        }
        Ok(())
    }

    /// Copies buffers [`Gpu::wait`] mapped to the host, and unmaps them.
    fn copy_out(&self, buffers: &[wgpu::Buffer]) -> Result<Vec<Vec<u8>>, String> {
        buffers
            .iter()
            .map(|buffer| {
                let bytes = buffer
                    .get_mapped_range(..)
                    .map_err(|e| self.fail(&e))?
                    .to_vec();
                buffer.unmap();
                Ok(bytes)
            })
            .collect()
    }

    fn fail(&self, error: &dyn std::fmt::Display) -> String {
        format!("{}: {error}", self.name)
    }
}

/// Buffers are made of words.
fn words(bytes: usize) -> Result<(), String> {
    if bytes == 0 || !bytes.is_multiple_of(4) {
        return Err(format!("a buffer cannot be {bytes} bytes long"));
    }
    Ok(())
}

/// `sum[i] = a[i] + b[i]`
const ADD: &str = "
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> sum: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    // The last workgroup reaches past the end.
    if id.x < arrayLength(&sum) {
        sum[id.x] = a[id.x] + b[id.x];
    }
}
";

/// Adds two vectors on the GPU and verifies the result, to show that this program
/// can use it. Returns what was done.
pub fn check() -> Result<String, String> {
    // Not a multiple of the workgroup size.
    const LENGTH: u16 = 1000;
    let bytes = |factor: f32| -> Vec<u8> {
        (0..LENGTH)
            .flat_map(|i| (f32::from(i) * factor).to_le_bytes())
            .collect()
    };
    let gpu = Gpu::new()?;
    let (a, b) = (bytes(1.0), bytes(2.0));
    let workgroups = [u32::from(LENGTH).div_ceil(64), 1, 1];
    let sum = gpu.dispatch(ADD, &[&a, &b], a.len(), workgroups)?;
    // Small integers, which every GPU adds exactly.
    if sum != bytes(3.0) {
        return Err(format!("{}: the sum is wrong", gpu.name()));
    }
    Ok(format!("{}: added {LENGTH} pairs of f32", gpu.name()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "needs a GPU"]
    fn adds_on_the_gpu() {
        check().unwrap();
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn reports_what_the_gpu_rejects() {
        let gpu = Gpu::new().unwrap();
        let error = gpu.dispatch("not a shader", &[], 4, [1, 1, 1]);
        assert!(error.is_err(), "{error:?}");
        // It still works afterwards.
        check().unwrap();
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn rejects_sizes_that_are_not_words() {
        let gpu = Gpu::new().unwrap();
        for output in [0, 6] {
            assert!(gpu.dispatch(ADD, &[], output, [1, 1, 1]).is_err());
        }
    }
}
