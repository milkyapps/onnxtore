//! The runtime, called through its C ABI as compiled models call it.

use std::cell::RefCell;
use std::ffi::CString;
use std::hint::black_box;
use std::path::PathBuf;
use std::rc::Rc;

use runtime::*;
use safetensors::Dtype;
use safetensors::tensor::TensorView;

use super::{Backend, Prepared, Result};
use crate::data::Data;
use crate::scenario::{Op, Scenario};

/// The runtime every scenario shares, as a program has one.
fn rt() -> *mut Runtime {
    thread_local! {
        static RUNTIME: *mut Runtime = unsafe { runtime_new() };
    }
    RUNTIME.with(|rt| *rt)
}

/// A tensor reference that is released when dropped.
struct Held(*mut Tensor);

impl Held {
    fn ptr(&self) -> *const Tensor {
        self.0
    }

    fn new(data: &Data) -> Self {
        Held(unsafe { new_tensor(data.dtype, &data.dims, &data.bytes) })
    }

    fn read(&self) -> Data {
        unsafe {
            let dtype = runtime_tensor_dtype(rt(), self.0);
            let mut dims = vec![0; runtime_tensor_rank(rt(), self.0) as usize];
            runtime_tensor_dims(rt(), self.0, dims.as_mut_ptr());
            let size = element_size(dtype).expect("a known element type");
            let mut bytes = vec![0; crate::data::count(&dims) as usize * size];
            runtime_tensor_read(rt(), self.0, bytes.as_mut_ptr(), bytes.len() as i64);
            Data::new(dtype, &dims, bytes)
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        unsafe { runtime_release(rt(), self.0) }
    }
}

unsafe fn new_tensor(dtype: i32, dims: &[i64], bytes: &[u8]) -> *mut Tensor {
    unsafe {
        runtime_tensor_new(
            rt(),
            dtype,
            dims.len() as i64,
            dims.as_ptr(),
            bytes.as_ptr(),
            bytes.len() as i64,
        )
    }
}

/// A weights file, deleted when dropped.
struct Pack {
    path: PathBuf,
    /// The path and the file name, as the runtime takes them.
    c_path: CString,
    c_file: CString,
}

impl Pack {
    /// Writes `tensors` byte tensors, `w0` onwards, of `size` bytes each.
    fn new(label: &str, tensors: usize, size: usize) -> Self {
        let data: Vec<Vec<u8>> = (0..tensors).map(|i| vec![i as u8; size]).collect();
        let tensors = data.iter().enumerate().map(|(i, data)| {
            let view = TensorView::new(Dtype::U8, vec![size], data).expect("a weight");
            (format!("w{i}"), view)
        });
        Self::write(label, tensors)
    }

    /// Writes `u8` and `f32` tensors, `w0` onwards.
    fn of(label: &str, data: &[Data]) -> Self {
        let tensors = data.iter().enumerate().map(|(i, data)| {
            let kind = match data.dtype {
                dtype::F32 => Dtype::F32,
                _ => Dtype::U8,
            };
            let shape = data.dims.iter().map(|d| *d as usize).collect();
            let view = TensorView::new(kind, shape, &data.bytes).expect("a weight");
            (format!("w{i}"), view)
        });
        Self::write(label, tensors)
    }

    fn write<'a>(label: &str, tensors: impl Iterator<Item = (String, TensorView<'a>)>) -> Self {
        let name = format!("benchmarks-{label}-{}.safetensors", std::process::id());
        let path = std::env::temp_dir().join(&name);
        safetensors::serialize_to_file(tensors, None, &path).expect("writing the weights");
        let c_path = CString::new(path.to_str().expect("a UTF-8 path")).unwrap();
        Self {
            path,
            c_path,
            c_file: CString::new(name).unwrap(),
        }
    }

    fn load(&self) {
        unsafe { runtime_load_weights(rt(), self.c_path.as_ptr()) }
    }

    /// The tensor `w<index>`.
    fn fetch(&self, index: usize) -> Held {
        let name = CString::new(format!("w{index}")).unwrap();
        Held(unsafe { runtime_weight(rt(), self.c_file.as_ptr(), name.as_ptr()) })
    }
}

impl Drop for Pack {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// An operation with one result.
fn one(run: impl Fn() -> *mut Tensor + 'static) -> Prepared {
    Prepared::new(move || Ok(Held(run())), |out| Ok(vec![out.read()]))
}

/// A call whose result is not compared.
fn unchecked<O: 'static>(run: impl Fn() -> O + 'static) -> Prepared {
    Prepared::new(move || Ok(run()), |_| Ok(Vec::new()))
}

type Unary = unsafe extern "C" fn(*mut Runtime, *const Tensor) -> *mut Tensor;
type Binary = unsafe extern "C" fn(*mut Runtime, *const Tensor, *const Tensor) -> *mut Tensor;

fn unary(f: Unary, mut inputs: Vec<Held>) -> Prepared {
    let a = inputs.remove(0);
    one(move || unsafe { f(rt(), a.ptr()) })
}

fn binary(f: Binary, inputs: Vec<Held>) -> Prepared {
    one(move || unsafe { f(rt(), inputs[0].ptr(), inputs[1].ptr()) })
}

/// The tensor at `i`, or null when it is omitted.
fn optional(inputs: &[Held], i: usize) -> *const Tensor {
    inputs.get(i).map_or(std::ptr::null(), Held::ptr)
}

/// The runtime aborts on arguments it does not take, so it has no errors to
/// return here.
pub struct Ours;

impl Backend for Ours {
    fn name(&self) -> &'static str {
        super::OURS
    }

    fn prepare(&self, scenario: &Scenario, data: &[Data], _: &[Data]) -> Result<Prepared> {
        // The scenarios without tensors of their own, and those that start from
        // host memory.
        match scenario.op {
            Op::Lifecycle => {
                return Ok(unchecked(|| unsafe {
                    runtime_destroy(black_box(runtime_new()));
                }));
            }
            Op::LoadWeights { tensors, size } => {
                let pack = Pack::new("index", tensors, size);
                return Ok(unchecked(move || pack.load()));
            }
            Op::CachedWeight { tensors, size } => {
                let pack = Pack::new("cached", tensors, size);
                pack.load();
                drop(pack.fetch(0));
                return Ok(unchecked(move || pack.fetch(0)));
            }
            Op::FirstWeight { size } => {
                let pack = Pack::new("first", 1, size);
                return Ok(unchecked(move || {
                    pack.load();
                    pack.fetch(0)
                }));
            }
            Op::TensorNew | Op::Constant => {
                let source = data[0].clone();
                let constant = matches!(scenario.op, Op::Constant);
                return Ok(one(move || unsafe {
                    let make = if constant {
                        runtime_constant
                    } else {
                        runtime_tensor_new
                    };
                    make(
                        rt(),
                        source.dtype,
                        source.dims.len() as i64,
                        source.dims.as_ptr(),
                        source.bytes.as_ptr(),
                        source.bytes.len() as i64,
                    )
                }));
            }
            _ => {}
        }

        let mut inputs: Vec<Held> = data.iter().map(Held::new).collect();
        // As in a compiled model, everything but the activations of a quantized
        // product is a loaded weight, which the runtime prepares once.
        if let Op::MatmulNbits { k, n, .. } = scenario.op {
            let pack = Pack::of(&format!("nbits-{k}-{n}"), &data[1..]);
            pack.load();
            for (i, input) in inputs.iter_mut().skip(1).enumerate() {
                *input = pack.fetch(i);
            }
        }
        Ok(match scenario.op {
            Op::Lifecycle
            | Op::LoadWeights { .. }
            | Op::CachedWeight { .. }
            | Op::FirstWeight { .. }
            | Op::TensorNew
            | Op::Constant => unreachable!("handled above"),

            Op::Retain => {
                let a = inputs.remove(0);
                unchecked(move || Held(unsafe { runtime_retain(rt(), a.ptr()) }))
            }
            Op::TensorRead => {
                let a = inputs.remove(0);
                let like = data[0].clone();
                let buffer = Rc::new(RefCell::new(vec![0u8; like.bytes.len()]));
                let filled = buffer.clone();
                Prepared::new(
                    move || {
                        let mut buffer = filled.borrow_mut();
                        let length = buffer.len() as i64;
                        unsafe {
                            runtime_tensor_read(rt(), a.ptr(), buffer.as_mut_ptr(), length);
                        }
                        black_box(buffer.as_ptr());
                        Ok(())
                    },
                    move |()| {
                        let bytes = buffer.borrow().clone();
                        Ok(vec![Data::new(like.dtype, &like.dims, bytes)])
                    },
                )
            }
            Op::TensorDtype => {
                let a = inputs.remove(0);
                unchecked(move || unsafe { runtime_tensor_dtype(rt(), a.ptr()) })
            }
            Op::TensorRank => {
                let a = inputs.remove(0);
                unchecked(move || unsafe { runtime_tensor_rank(rt(), a.ptr()) })
            }
            Op::TensorDims => {
                let a = inputs.remove(0);
                unchecked(move || {
                    let mut dims = [0i64; 4];
                    unsafe { runtime_tensor_dims(rt(), a.ptr(), dims.as_mut_ptr()) };
                    dims
                })
            }

            Op::Add => binary(runtime_add, inputs),
            Op::Sub => binary(runtime_sub, inputs),
            Op::Mul => binary(runtime_mul, inputs),
            Op::Div => binary(runtime_div, inputs),
            Op::Powf => binary(runtime_powf, inputs),
            Op::MaxPair => binary(runtime_max_pair, inputs),
            Op::Neg => unary(runtime_neg, inputs),
            Op::Recip => unary(runtime_recip, inputs),
            Op::Sqrt => unary(runtime_sqrt, inputs),
            Op::Log => unary(runtime_log, inputs),
            Op::Sin => unary(runtime_sin, inputs),
            Op::Cos => unary(runtime_cos, inputs),
            Op::Equal => binary(runtime_equal, inputs),
            Op::Lower => binary(runtime_lower, inputs),
            Op::LowerEqual => binary(runtime_lower_equal, inputs),
            Op::BoolAnd => binary(runtime_bool_and, inputs),
            Op::Select => one(move || unsafe {
                runtime_select(rt(), inputs[0].ptr(), inputs[1].ptr(), inputs[2].ptr())
            }),
            Op::Clamp => one(move || unsafe {
                runtime_clamp(
                    rt(),
                    inputs[0].ptr(),
                    optional(&inputs, 1),
                    optional(&inputs, 2),
                )
            }),
            Op::Cast { to } => {
                let a = inputs.remove(0);
                one(move || unsafe { runtime_cast(rt(), a.ptr(), to) })
            }

            Op::Relu => unary(runtime_relu, inputs),
            Op::Sigmoid => unary(runtime_sigmoid, inputs),
            Op::Tanh => unary(runtime_tanh, inputs),
            Op::Elu { alpha } => {
                let a = inputs.remove(0);
                one(move || unsafe { runtime_elu(rt(), a.ptr(), alpha) })
            }
            Op::Gelu => {
                let a = inputs.remove(0);
                one(move || unsafe { runtime_gelu(rt(), a.ptr(), gelu::NONE) })
            }
            Op::Softmax { axis } => {
                let a = inputs.remove(0);
                one(move || unsafe { runtime_softmax(rt(), a.ptr(), axis) })
            }

            Op::MeanDim { keep, .. } => one(move || unsafe {
                runtime_mean_dim(rt(), inputs[0].ptr(), inputs[1].ptr(), keep.into(), 0)
            }),
            Op::SumDim { keep, .. } => one(move || unsafe {
                runtime_sum_dim(rt(), inputs[0].ptr(), inputs[1].ptr(), keep.into(), 0)
            }),
            Op::Argmin { axis } => {
                let a = inputs.remove(0);
                one(move || unsafe { runtime_argmin(rt(), a.ptr(), axis, 0, 0) })
            }

            Op::Shape { start, end } => {
                let a = inputs.remove(0);
                one(move || unsafe { runtime_shape(rt(), a.ptr(), start, end) })
            }
            Op::Reshape => {
                one(move || unsafe { runtime_reshape(rt(), inputs[0].ptr(), inputs[1].ptr(), 1) })
            }
            Op::Permute { order } => {
                let a = inputs.remove(0);
                one(move || unsafe {
                    runtime_permute(rt(), a.ptr(), order.as_ptr(), order.len() as i64)
                })
            }
            Op::Squeeze { .. } => binary(runtime_squeeze_dims, inputs),
            Op::Unsqueeze { .. } => binary(runtime_unsqueeze_dims, inputs),
            Op::Expand => binary(runtime_expand, inputs),
            Op::Repeat => binary(runtime_repeat, inputs),
            Op::Slice { .. } => one(move || unsafe {
                runtime_slice(
                    rt(),
                    inputs[0].ptr(),
                    inputs[1].ptr(),
                    inputs[2].ptr(),
                    inputs[3].ptr(),
                    inputs[4].ptr(),
                )
            }),
            Op::Pad { mode, .. } => one(move || unsafe {
                runtime_pad(
                    rt(),
                    inputs[0].ptr(),
                    inputs[1].ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    mode,
                )
            }),
            Op::Cat { axis } => {
                let pointers: Vec<*const Tensor> = inputs.iter().map(Held::ptr).collect();
                one(move || {
                    // Keeps the tensors behind the pointers alive.
                    black_box(&inputs);
                    unsafe { runtime_cat(rt(), pointers.as_ptr(), pointers.len() as i64, axis) }
                })
            }
            Op::Split { axis, parts } => {
                let a = inputs.remove(0);
                Prepared::new(
                    move || {
                        let mut out = vec![std::ptr::null_mut(); parts];
                        unsafe {
                            runtime_split(
                                rt(),
                                a.ptr(),
                                std::ptr::null(),
                                axis,
                                out.as_mut_ptr(),
                                parts as i64,
                            );
                        }
                        Ok(out.into_iter().map(Held).collect::<Vec<_>>())
                    },
                    |out| Ok(out.iter().map(Held::read).collect()),
                )
            }

            Op::Take { axis } => {
                one(move || unsafe { runtime_take(rt(), inputs[0].ptr(), inputs[1].ptr(), axis) })
            }
            Op::GatherNd => {
                one(move || unsafe { runtime_gather_nd(rt(), inputs[0].ptr(), inputs[1].ptr(), 0) })
            }
            Op::ScatterNd => one(move || unsafe {
                runtime_scatter_nd(
                    rt(),
                    inputs[0].ptr(),
                    inputs[1].ptr(),
                    inputs[2].ptr(),
                    reduction::NONE,
                )
            }),
            Op::Range => one(move || unsafe {
                runtime_range(rt(), inputs[0].ptr(), inputs[1].ptr(), inputs[2].ptr())
            }),
            Op::Full { value } => {
                let shape = inputs.remove(0);
                one(move || {
                    let value = value.to_le_bytes();
                    unsafe { runtime_full(rt(), shape.ptr(), dtype::F32, value.as_ptr(), 4) }
                })
            }

            Op::Matmul => binary(runtime_matmul, inputs),
            Op::Conv {
                stride,
                pads,
                dilation,
            } => one(move || unsafe {
                let (strides, dilations) = ([stride], [dilation]);
                runtime_conv(
                    rt(),
                    inputs[0].ptr(),
                    inputs[1].ptr(),
                    inputs[2].ptr(),
                    strides.as_ptr(),
                    1,
                    pads.as_ptr(),
                    2,
                    dilations.as_ptr(),
                    1,
                    1,
                )
            }),
            Op::ConvTranspose { stride } => one(move || unsafe {
                let (strides, pads, dilations, output) = ([stride], [0i64, 0], [1i64], [0i64]);
                runtime_conv_transpose(
                    rt(),
                    inputs[0].ptr(),
                    inputs[1].ptr(),
                    inputs[2].ptr(),
                    strides.as_ptr(),
                    1,
                    pads.as_ptr(),
                    2,
                    dilations.as_ptr(),
                    1,
                    output.as_ptr(),
                    1,
                    1,
                )
            }),
            Op::LayerNorm { epsilon } => one(move || unsafe {
                runtime_layer_norm(
                    rt(),
                    inputs[0].ptr(),
                    inputs[1].ptr(),
                    inputs[2].ptr(),
                    -1,
                    epsilon,
                )
            }),
            Op::Stft { .. } => one(move || unsafe {
                runtime_stft(
                    rt(),
                    inputs[0].ptr(),
                    inputs[1].ptr(),
                    inputs[2].ptr(),
                    inputs[3].ptr(),
                    1,
                )
            }),

            Op::MatmulNbits { k, n, bits, block } => one(move || unsafe {
                runtime_matmul_nbits(
                    rt(),
                    inputs[0].ptr(),
                    inputs[1].ptr(),
                    inputs[2].ptr(),
                    inputs[3].ptr(),
                    std::ptr::null(),
                    k,
                    n,
                    bits,
                    block,
                )
            }),
            Op::GatherBlockQuantized { bits, block } => one(move || unsafe {
                runtime_gather_block_quantized(
                    rt(),
                    inputs[0].ptr(),
                    inputs[1].ptr(),
                    inputs[2].ptr(),
                    inputs[3].ptr(),
                    bits,
                    block,
                    0,
                    1,
                )
            }),
        })
    }
}
