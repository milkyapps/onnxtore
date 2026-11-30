//! Runs WGSL compute shaders on the GPU through `wgpu`, whatever they compute:
//! the shaders come from the caller.

mod dispatch;

use std::sync::mpsc;

use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::{BufferUsages, ErrorFilter};

pub(crate) use dispatch::Accelerator;

/// How the shape of a shader's result follows from its inputs: the `rule` of
/// `runtime_wgpu_dispatch`.
pub mod shape_rule {
    /// A matrix product. The inputs are `a`, of two or more dimensions, and the
    /// matrix `b`, both `f32`; the result has the leading dimensions of `a` and
    /// the columns of `b`. The uniform buffer holds three `u32`: the rows (all
    /// leading dimensions of `a` together), the size summed over and the
    /// columns.
    pub const MATRIX_PRODUCT: i32 = 0;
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
        let inputs: Vec<&wgpu::Buffer> = inputs.iter().collect();
        self.compute(&pipeline, &inputs, output_bytes, None, workgroups)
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

    /// Like [`Gpu::dispatch`], with a compiled shader and inputs already
    /// uploaded. A uniform buffer holding `uniform`, if given, is bound after
    /// the output.
    pub fn compute(
        &self,
        pipeline: &wgpu::ComputePipeline,
        inputs: &[&wgpu::Buffer],
        output_bytes: usize,
        uniform: Option<&[u8]>,
        workgroups: [u32; 3],
    ) -> Result<Vec<u8>, String> {
        words(output_bytes)?;
        let size = output_bytes as u64;
        let read = self.checked(|| self.submit(pipeline, inputs, size, uniform, workgroups))?;
        self.read(&read)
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

    /// Submits the shader, followed by a copy of its output to a buffer the host
    /// can map, which is returned.
    fn submit(
        &self,
        pipeline: &wgpu::ComputePipeline,
        inputs: &[&wgpu::Buffer],
        output_bytes: u64,
        uniform: Option<&[u8]>,
        workgroups: [u32; 3],
    ) -> wgpu::Buffer {
        let device = &self.device;
        let buffer = |size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let uniform = uniform.map(|contents| {
            device.create_buffer_init(&BufferInitDescriptor {
                label: None,
                contents,
                usage: BufferUsages::UNIFORM,
            })
        });
        let output = buffer(output_bytes, BufferUsages::STORAGE | BufferUsages::COPY_SRC);
        let read = buffer(
            output_bytes,
            BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        );
        let entries: Vec<wgpu::BindGroupEntry> = inputs
            .iter()
            .copied()
            .chain([&output])
            .chain(&uniform)
            .zip(0..)
            .map(|(buffer, binding)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });

        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            let [x, y, z] = workgroups;
            pass.dispatch_workgroups(x, y, z);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &read, 0, output_bytes);
        self.queue.submit([encoder.finish()]);
        read
    }

    /// Waits for the GPU, then copies a mappable buffer to the host.
    fn read(&self, buffer: &wgpu::Buffer) -> Result<Vec<u8>, String> {
        let (send, receive) = mpsc::channel();
        buffer.map_async(wgpu::MapMode::Read, .., move |result| {
            // The receiver outlives the wait below.
            let _ = send.send(result);
        });
        let fail = |e: &dyn std::fmt::Display| format!("{}: {e}", self.name);
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| fail(&e))?;
        receive
            .recv()
            .map_err(|e| fail(&e))?
            .map_err(|e| fail(&e))?;
        let bytes = buffer.get_mapped_range(..).map_err(|e| fail(&e))?.to_vec();
        buffer.unmap();
        Ok(bytes)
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
