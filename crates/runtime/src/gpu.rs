//! Runs WGSL compute shaders on the GPU through `wgpu`, whatever they compute:
//! the shaders come from the caller.

use std::sync::mpsc;

use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::{BufferUsages, ErrorFilter};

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
        let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))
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
        let sizes = inputs.iter().map(|i| i.len()).chain([output_bytes]);
        for size in sizes {
            if size == 0 || size % 4 != 0 {
                return Err(format!("a buffer cannot be {size} bytes long"));
            }
        }
        // Without these, `wgpu` panics on a shader or buffer it rejects.
        let memory = self.device.push_error_scope(ErrorFilter::OutOfMemory);
        let validation = self.device.push_error_scope(ErrorFilter::Validation);
        let read = self.run(shader, inputs, output_bytes as u64, workgroups);
        // In the reverse order of pushing.
        let rejected = pollster::block_on(validation.pop());
        let exhausted = pollster::block_on(memory.pop());
        if let Some(error) = rejected.or(exhausted) {
            return Err(format!("{}: {error}", self.name));
        }
        self.read(&read?)
    }

    /// Submits the shader, followed by a copy of its output to a buffer the host
    /// can map, which is returned.
    fn run(
        &self,
        shader: &str,
        inputs: &[&[u8]],
        output_bytes: u64,
        workgroups: [u32; 3],
    ) -> Result<wgpu::Buffer, String> {
        let device = &self.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(shader.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffer = |size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let inputs: Vec<wgpu::Buffer> = inputs
            .iter()
            .map(|contents| {
                device.create_buffer_init(&BufferInitDescriptor {
                    label: None,
                    contents,
                    usage: BufferUsages::STORAGE,
                })
            })
            .collect();
        let output = buffer(output_bytes, BufferUsages::STORAGE | BufferUsages::COPY_SRC);
        let read = buffer(
            output_bytes,
            BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        );
        let entries: Vec<wgpu::BindGroupEntry> = inputs
            .iter()
            .chain([&output])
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
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            let [x, y, z] = workgroups;
            pass.dispatch_workgroups(x, y, z);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &read, 0, output_bytes);
        self.queue.submit([encoder.finish()]);
        Ok(read)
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
