//! Runs WGSL compute shaders on the GPU through `wgpu`, whatever they compute:
//! the shaders come from the caller.

mod dispatch;

use std::sync::mpsc;

use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::{BufferUsages, ErrorFilter};

pub(crate) use dispatch::Accelerator;

/// How the shape of a dispatch's result follows from its inputs, which are
/// `f32`: the rules of `runtime_wgpu_run`. Each also says what the uniform
/// buffer holds, as `u32`s, and what the tile counts.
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
}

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
        let descriptor = wgpu::DeviceDescriptor {
            required_limits: wgpu::Limits {
                max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
                max_buffer_size: limits.max_buffer_size,
                ..Default::default()
            },
            ..Default::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&descriptor))
            .map_err(|e| format!("cannot use {name}: {e}"))?;
        Ok(Self {
            device,
            queue,
            name,
        })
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
        self.checked(|| {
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
        })
    }

    /// A copy of `contents` on the GPU, for shaders to read.
    pub fn upload(&self, contents: &[u8]) -> Result<wgpu::Buffer, String> {
        words(contents.len())?;
        self.checked(|| {
            self.device.create_buffer_init(&BufferInitDescriptor {
                label: None,
                contents,
                usage: BufferUsages::STORAGE,
            })
        })
    }

    /// A buffer of `bytes` for a shader to write, which later passes can read.
    pub fn storage(&self, bytes: usize) -> Result<wgpu::Buffer, String> {
        words(bytes)?;
        self.checked(|| self.buffer(bytes as u64, BufferUsages::STORAGE | BufferUsages::COPY_SRC))
    }

    /// Runs the passes in order, all in one submission, then returns what the
    /// buffers `results`, made by [`Gpu::storage`], ended up holding.
    pub fn run(&self, passes: &[Pass], results: &[&wgpu::Buffer]) -> Result<Vec<Vec<u8>>, String> {
        let copies = self.checked(|| self.submit(passes, results))?;
        self.read(&copies)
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

    /// Submits the passes, followed by copies of `results` to buffers the host
    /// can map, which are returned.
    fn submit(&self, passes: &[Pass], results: &[&wgpu::Buffer]) -> Vec<wgpu::Buffer> {
        let device = &self.device;
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            // `wgpu` makes each dispatch wait for what it reads to be written.
            let mut compute = encoder.begin_compute_pass(&Default::default());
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
        self.queue.submit([encoder.finish()]);
        copies
    }

    /// Waits for the GPU, then copies mappable buffers to the host.
    fn read(&self, buffers: &[wgpu::Buffer]) -> Result<Vec<Vec<u8>>, String> {
        let (send, receive) = mpsc::channel();
        for buffer in buffers {
            let send = send.clone();
            buffer.map_async(wgpu::MapMode::Read, .., move |result| {
                // The receiver outlives the wait below.
                let _ = send.send(result);
            });
        }
        let fail = |e: &dyn std::fmt::Display| format!("{}: {e}", self.name);
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| fail(&e))?;
        for _ in buffers {
            receive
                .recv()
                .map_err(|e| fail(&e))?
                .map_err(|e| fail(&e))?;
        }
        buffers
            .iter()
            .map(|buffer| {
                let bytes = buffer.get_mapped_range(..).map_err(|e| fail(&e))?.to_vec();
                buffer.unmap();
                Ok(bytes)
            })
            .collect()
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
