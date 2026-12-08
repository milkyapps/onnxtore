//! The runtime behind compiled models: every function that LLVM IR lowered from
//! the `runtime` dialect calls, plus what a host needs to run it, and the
//! command-line [`driver`] of a compiled model.
//!
//! Every operation is implemented in `ops.rs`, on tensors in host memory. A
//! combination of arguments or element types it does not support panics with the
//! operation's name. Compiled code may also offer a function to the GPU with
//! [`runtime_wgpu_run`], bringing the shaders.
//!
//! # Contract
//!
//! - Every function takes the [`Runtime`] first.
//! - Tensors are opaque handles. Arguments are borrowed. A returned tensor is a
//!   new reference, which its receiver releases exactly once with
//!   [`runtime_release`].
//! - A null tensor stands for an omitted optional operand.
//! - Array pointers are only valid during the call. Strings are NUL-terminated.
//! - Weights live in one safetensors file per model. Before running a model the host
//!   loads its file with [`runtime_load_weights`]; the model then asks for
//!   tensors by file name and tensor name.
//! - Calls may be made from several threads at once, as those of [`pool`] are,
//!   but for [`runtime_load_weights`] and [`runtime_destroy`], which need the
//!   runtime to themselves.
//! - Operations behave like the ONNX operator (opset 18 to 22) they come from.
//! - There is no error return: a failure panics, which aborts the process.
//!
//! # Safety
//!
//! Callers must pass a live runtime, live (or, where allowed, null) tensors, and
//! arrays at least as long as stated.

#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
// The runtime argument, which most operations do not need.
#![allow(unused_variables)]

pub mod audio;
pub mod driver;
pub mod gpu;
pub mod host;
pub mod linked;
pub mod model;
mod ops;
pub mod pool;
pub mod progress;
pub mod timings;
pub mod tokenizer;

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, c_char};
use std::fs::File;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use memmap2::Mmap;
use safetensors::tensor::Metadata;
use safetensors::{Dtype, SafeTensors};

/// The `main` of a runtime's program, which only calls `onnxtore_main`: the IR it
/// is linked with defines that, and calls a driver with the compiled models.
#[macro_export]
macro_rules! program {
    () => {
        unsafe extern "C" {
            fn onnxtore_main();
        }

        fn main() {
            // SAFETY: the IR defines it, taking and returning nothing.
            unsafe { onnxtore_main() }
        }
    };
}

/// Backend state, owned by the host. What calls keep in it or change is locked,
/// as several may be made at once.
#[derive(Default)]
pub struct Runtime {
    /// Loaded weights files by file name. Their data is read from disk when
    /// first asked for.
    packs: HashMap<String, Pack>,
    /// Weights already read.
    weights: Mutex<Weights>,
    /// Quantized weights turned into `f32`, kept from their first use.
    dequantized: Mutex<ops::Dequantized>,
    /// What [`runtime_once`] keeps, by the function that made it.
    kept: Mutex<HashMap<usize, Vec<Arc<Tensor>>>>,
    /// The GPU, with what it keeps between dispatches.
    accelerator: Mutex<gpu::Accelerator>,
}

#[derive(Default)]
struct Weights {
    /// By file name and tensor name.
    read: HashMap<(String, String), Arc<Tensor>>,
    /// Where their data is.
    data: HashSet<usize>,
}

// Threads share the runtime and the tensors.
const _: () = {
    const fn shared<T: Send + Sync>() {}
    shared::<Runtime>();
    shared::<Tensor>();
};

/// What `shared` protects. A panic while it is locked aborts a compiled model,
/// so that nothing is left half changed.
pub(crate) fn lock<T>(shared: &Mutex<T>) -> MutexGuard<'_, T> {
    shared.lock().unwrap_or_else(PoisonError::into_inner)
}

/// As [`lock`], of what nothing else can be using.
fn own<T>(shared: &mut Mutex<T>) -> &mut T {
    shared.get_mut().unwrap_or_else(PoisonError::into_inner)
}

/// A weights file, mapped into memory.
struct Pack {
    file: Mmap,
    header: Metadata,
    /// Where the tensors' data begins in the file.
    data: usize,
}

impl Pack {
    fn open(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let file = File::open(path)?;
        // SAFETY: weights are never changed in place: onnxtore replaces a file
        // by renaming a complete new one over it.
        let file = unsafe { Mmap::map(&file) }?;
        // Also checks that every tensor lies within the file.
        let (length, header) = SafeTensors::read_metadata(&file)?;
        // The header follows its own length, as eight bytes.
        let data = 8 + length;
        Ok(Self { file, header, data })
    }
}

/// A reference-counted tensor in host memory.
pub struct Tensor {
    dtype: i32,
    dims: Vec<i64>,
    /// Little-endian, row-major, one byte per boolean. Shared by operations
    /// that only change the shape.
    data: Arc<Vec<u8>>,
}

impl Runtime {
    /// Opens a safetensors file, making its tensors available under its file name.
    /// Returns how many it holds.
    pub fn load_weights(&mut self, path: &Path) -> Result<usize, String> {
        let fail = |error: &dyn std::fmt::Display| format!("{}: {error}", path.display());
        let file = path.file_name().ok_or_else(|| fail(&"not a file"))?;
        let file = file.to_string_lossy().into_owned();
        let pack = Pack::open(path).map_err(|e| fail(&e))?;
        let count = pack.header.tensors().len();
        let weights = own(&mut self.weights);
        weights.read.retain(|(read, _), _| *read != file);
        weights.data = weights.read.values().map(|t| address(t)).collect();
        // Made again when next used: their operands may be the ones replaced.
        own(&mut self.dequantized).clear();
        own(&mut self.kept).clear();
        own(&mut self.accelerator).forget_weights();
        self.packs.insert(file, pack);
        Ok(count)
    }

    /// Whether the data of `tensor` is that of a loaded weight, or of what is
    /// kept of them: it stays where it is, unchanged, until weights are loaded
    /// again.
    fn is_weight(&self, tensor: &Tensor) -> bool {
        lock(&self.weights).data.contains(&address(tensor))
    }

    fn weight(&self, file: &str, name: &str) -> Result<Arc<Tensor>, String> {
        let key = (file.to_string(), name.to_string());
        // Locked until it is read, so that it is read once.
        let mut weights = lock(&self.weights);
        if let Some(tensor) = weights.read.get(&key) {
            return Ok(tensor.clone());
        }
        let pack = self
            .packs
            .get(file)
            .ok_or_else(|| format!("weights file {file} is not loaded"))?;
        let stored = pack
            .header
            .info(name)
            .ok_or_else(|| format!("{file} has no tensor {name}"))?;
        let dtype = match stored.dtype {
            Dtype::F32 => dtype::F32,
            Dtype::U8 => dtype::U8,
            Dtype::I8 => dtype::I8,
            Dtype::U16 => dtype::U16,
            Dtype::I16 => dtype::I16,
            Dtype::I32 => dtype::I32,
            Dtype::I64 => dtype::I64,
            Dtype::BOOL => dtype::BOOL,
            Dtype::F16 => dtype::F16,
            Dtype::F64 => dtype::F64,
            Dtype::U32 => dtype::U32,
            Dtype::U64 => dtype::U64,
            Dtype::BF16 => dtype::BF16,
            other => return Err(format!("{name}: unsupported element type {other:?}")),
        };
        let (start, end) = stored.data_offsets;
        let data = pack.file[pack.data + start..pack.data + end].to_vec();
        let tensor = Arc::new(Tensor {
            dtype,
            dims: stored.shape.iter().map(|d| *d as i64).collect(),
            data: Arc::new(data),
        });
        weights.data.insert(address(&tensor));
        weights.read.insert(key, tensor.clone());
        Ok(tensor)
    }
}

/// Where a tensor's data is.
fn address(tensor: &Tensor) -> usize {
    tensor.data.as_ptr() as usize
}

/// A number of bytes as people read them, such as `1.5 MB`.
pub(crate) fn bytes_text(bytes: usize) -> String {
    match bytes {
        1_000_000_000.. => format!("{:.2} GB", bytes as f64 / 1e9),
        1_000_000.. => format!("{:.1} MB", bytes as f64 / 1e6),
        1_000.. => format!("{:.0} KB", bytes as f64 / 1e3),
        _ => format!("{bytes} B"),
    }
}

/// The size in bytes of one element, if the code is known.
pub fn element_size(code: i32) -> Option<usize> {
    Some(match code {
        dtype::U8 | dtype::I8 | dtype::BOOL => 1,
        dtype::U16 | dtype::I16 | dtype::F16 | dtype::BF16 => 2,
        dtype::F32 | dtype::I32 | dtype::U32 => 4,
        dtype::I64 | dtype::U64 | dtype::F64 => 8,
        _ => return None,
    })
}

fn handle(tensor: Arc<Tensor>) -> *mut Tensor {
    let made = Arc::into_raw(tensor).cast_mut();
    // What was made at this address before is not what is made now.
    timings::unlabelled(made as usize);
    made
}

/// Says to the timeline what made the tensor `made`.
fn made_by(made: *mut Tensor, label: impl FnOnce() -> String) -> *mut Tensor {
    if timings::recording() {
        timings::produced(made as usize, label());
    }
    made
}

/// The result of an operation as a new tensor. A failure panics.
fn finish(operation: &str, result: Result<Tensor, String>) -> *mut Tensor {
    match result {
        Ok(tensor) => {
            // What [`runtime_split_next`] said was for this operation.
            pool::split_next(0);
            progress::operation_done();
            let made = handle(Arc::new(tensor));
            made_by(made, || {
                operation
                    .strip_prefix("runtime_")
                    .unwrap_or(operation)
                    .to_string()
            })
        }
        Err(error) => panic!("{operation}: {error}"),
    }
}

/// # Safety
/// `items` holds `length` values that outlive the result; it may be null when
/// `length` is 0.
unsafe fn list<'a>(items: *const i64, length: i64) -> &'a [i64] {
    match usize::try_from(length).expect("negative length") {
        0 => &[],
        length => unsafe { std::slice::from_raw_parts(items, length) },
    }
}

/// # Safety
/// `string` is NUL-terminated and outlives the result.
unsafe fn text<'a>(string: *const c_char) -> &'a str {
    let string = unsafe { CStr::from_ptr(string) };
    string.to_str().expect("a name that is not UTF-8")
}

/// A new tensor copied from raw parts.
///
/// # Safety
/// `dims` holds `rank` values and `data` holds `bytes` bytes; either may be null
/// when its length is 0.
unsafe fn host_tensor(
    dtype: i32,
    rank: i64,
    dims: *const i64,
    data: *const u8,
    bytes: i64,
) -> *mut Tensor {
    let rank = usize::try_from(rank).expect("negative rank");
    let bytes = usize::try_from(bytes).expect("negative size");
    let dims = match rank {
        0 => Vec::new(),
        _ => unsafe { std::slice::from_raw_parts(dims, rank) }.to_vec(),
    };
    let size = element_size(dtype).expect("unknown element type");
    let expected = dims.iter().try_fold(size, |n, d| {
        usize::try_from(*d).ok().and_then(|d| n.checked_mul(d))
    });
    assert_eq!(expected, Some(bytes), "data does not match the shape");
    let data = match bytes {
        0 => Vec::new(),
        _ => unsafe { std::slice::from_raw_parts(data, bytes) }.to_vec(),
    };
    let data = Arc::new(data);
    handle(Arc::new(Tensor { dtype, dims, data }))
}

/// Element type codes (the ONNX numbering).
pub mod dtype {
    pub const F32: i32 = 1;
    pub const U8: i32 = 2;
    pub const I8: i32 = 3;
    pub const U16: i32 = 4;
    pub const I16: i32 = 5;
    pub const I32: i32 = 6;
    pub const I64: i32 = 7;
    pub const BOOL: i32 = 9;
    pub const F16: i32 = 10;
    pub const F64: i32 = 11;
    pub const U32: i32 = 12;
    pub const U64: i32 = 13;
    pub const BF16: i32 = 16;
}

/// `approximate` of [`runtime_gelu`].
pub mod gelu {
    pub const NONE: i32 = 0;
    pub const TANH: i32 = 1;
}

/// `mode` of [`runtime_pad`].
pub mod pad_mode {
    pub const CONSTANT: i32 = 0;
    pub const REFLECT: i32 = 1;
    pub const EDGE: i32 = 2;
    pub const WRAP: i32 = 3;
}

/// `reduction` of [`runtime_scatter_nd`].
pub mod reduction {
    pub const NONE: i32 = 0;
    pub const ADD: i32 = 1;
    pub const MUL: i32 = 2;
    pub const MAX: i32 = 3;
    pub const MIN: i32 = 4;
}

// ---- Host: lifecycle and tensor access ----

/// Creates a runtime.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_new() -> *mut Runtime {
    Box::into_raw(Box::default())
}

/// Opens a safetensors file, making its tensors available to [`runtime_weight`]
/// under its file name. A file with the same name replaces an earlier one.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_load_weights(rt: *mut Runtime, path: *const c_char) {
    let _timer = unsafe { timings::start("load_weights", &[]) };
    let (rt, path) = unsafe { (&mut *rt, text(path)) };
    if let Err(error) = rt.load_weights(Path::new(path)) {
        panic!("{error}");
    }
}

/// Destroys a runtime. Tensors are separate: release each of them.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_destroy(rt: *mut Runtime) {
    drop(unsafe { Box::from_raw(rt) });
}

/// A tensor copied from host memory, laid out as for [`runtime_constant`] but
/// neither static nor necessarily aligned. Used to pass inputs to a model, and
/// by compiled models for `tensor.from_elements`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_tensor_new(
    rt: *mut Runtime,
    dtype: i32,
    rank: i64,
    dims: *const i64,
    data: *const u8,
    bytes: i64,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("tensor_new", &[]) };
    let made = unsafe { host_tensor(dtype, rank, dims, data, bytes) };
    made_by(made, || "tensor_new".into())
}

/// The element type code of a tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_tensor_dtype(rt: *mut Runtime, tensor: *const Tensor) -> i32 {
    unsafe { &*tensor }.dtype
}

/// The number of dimensions of a tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_tensor_rank(rt: *mut Runtime, tensor: *const Tensor) -> i64 {
    unsafe { &*tensor }.dims.len() as i64
}

/// Writes the dimensions of a tensor; `dims` holds `rank` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_tensor_dims(
    rt: *mut Runtime,
    tensor: *const Tensor,
    dims: *mut i64,
) {
    let source = &unsafe { &*tensor }.dims;
    unsafe { std::ptr::copy_nonoverlapping(source.as_ptr(), dims, source.len()) }
}

/// Copies the elements of a tensor into `data`, which is `bytes` long.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_tensor_read(
    rt: *mut Runtime,
    tensor: *const Tensor,
    data: *mut u8,
    bytes: i64,
) {
    let _timer = unsafe { timings::start("tensor_read", &[("tensor", tensor)]) };
    let source = &unsafe { &*tensor }.data;
    assert_eq!(
        usize::try_from(bytes),
        Ok(source.len()),
        "wrong buffer size"
    );
    unsafe { std::ptr::copy_nonoverlapping(source.as_ptr(), data, source.len()) }
}

// ---- Kept ----

/// Writes into `outputs` the `count` results of `make`, a compiled function of
/// no inputs that computes from weights and constants alone. It is called the
/// first time only, and again once weights are loaded anew: what it returns is
/// kept until then. Its operations are not told to what
/// [`progress::on_operation`] set.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_once(
    rt: *mut Runtime,
    make: *const std::ffi::c_void,
    outputs: *mut *mut Tensor,
    count: i64,
) {
    let count = usize::try_from(count).expect("negative count");
    let runtime = unsafe { &*rt };
    let kept = lock(&runtime.kept).get(&(make as usize)).cloned();
    let tensors = kept.unwrap_or_else(|| {
        // SAFETY: the caller passes a compiled function, which writes `count`
        // new references into `outputs`.
        let made: Vec<Arc<Tensor>> = unsafe {
            let function = std::mem::transmute::<*const std::ffi::c_void, driver::Run>(make);
            progress::quietly(|| function(rt, std::ptr::null(), outputs));
            (0..count).map(|i| Arc::from_raw(*outputs.add(i))).collect()
        };
        let mut kept = lock(&runtime.kept);
        let kept = kept.entry(make as usize).or_insert(made);
        // Of what is kept only, which stays where it is.
        lock(&runtime.weights)
            .data
            .extend(kept.iter().map(|t| address(t)));
        kept.clone()
    });
    assert_eq!(
        tensors.len(),
        count,
        "runtime_once: wrong number of results"
    );
    for (i, tensor) in tensors.into_iter().enumerate() {
        unsafe { outputs.add(i).write(handle(tensor)) };
    }
}

// ---- Threads ----

/// Lets the next operation the calling thread computes run in parts on several
/// threads, each of at least `grain` of its work: multiplications for a matrix
/// product or a convolution. Operations not splitting their work ignore it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_split_next(rt: *mut Runtime, grain: i64) {
    pool::split_next(u64::try_from(grain).expect("negative grain"));
}

// ---- Ownership ----

/// A new reference to a tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_retain(rt: *mut Runtime, tensor: *const Tensor) -> *mut Tensor {
    let _timer = unsafe { timings::start("retain", &[("tensor", tensor)]) };
    if !tensor.is_null() {
        unsafe { Arc::increment_strong_count(tensor) }
    }
    tensor.cast_mut()
}

/// Drops one reference.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_release(rt: *mut Runtime, tensor: *mut Tensor) {
    let _timer = unsafe { timings::start("release", &[("tensor", tensor.cast_const())]) };
    if !tensor.is_null() {
        unsafe { Arc::decrement_strong_count(tensor.cast_const()) }
    }
}

// ---- Constants ----

/// A tensor holding a weight or other constant of the model.
/// `dims` is null when `rank` is 0. `data` is static, little-endian, row-major, 16-byte
/// aligned, one byte per boolean, so results may be cached, keyed by all the arguments.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_constant(
    rt: *mut Runtime,
    dtype: i32,
    rank: i64,
    dims: *const i64,
    data: *const u8,
    bytes: i64,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("constant", &[]) };
    let made = unsafe { host_tensor(dtype, rank, dims, data, bytes) };
    made_by(made, || "constant".into())
}

/// A tensor of shape `shape` filled with the element at `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_full(
    rt: *mut Runtime,
    shape: *const Tensor,
    dtype: i32,
    value: *const u8,
    value_bytes: i64,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("full", &[("shape", shape)]) };
    let bytes = usize::try_from(value_bytes).expect("negative size");
    let value = unsafe { std::slice::from_raw_parts(value, bytes) };
    finish("runtime_full", ops::full(unsafe { &*shape }, dtype, value))
}

/// The tensor `name` of the loaded weights file called `file`. Its element type
/// and shape are those stored there.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_weight(
    rt: *mut Runtime,
    file: *const c_char,
    name: *const c_char,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("weight", &[]) };
    let (rt, file, name) = unsafe { (&*rt, text(file), text(name)) };
    match rt.weight(file, name) {
        Ok(tensor) => made_by(handle(tensor), || format!("weight {name}")),
        Err(error) => panic!("{error}"),
    }
}

// ---- GPU ----

/// Computes a function on the GPU: runs its operations, each a WGSL compute
/// shader, in one submission. Returns 1 after storing the `output_count` results
/// in `outputs`. Returns 0, having stored nothing, if there is no GPU, or if the
/// shapes or sizes of any operation are beyond what its rule or the GPU can
/// take: the caller then computes the function otherwise.
///
/// `shaders` holds `shader_count` NUL-terminated shaders with the entry point
/// `main`. `program`, of `length` words, is the count of dispatches; for each
/// one its shader, its shape rule (see [`gpu::shape_rule`]), the rows and
/// columns a workgroup covers, how many parameters its rule takes and which, how
/// many values it reads and which; then how many values are returned and which.
/// Values are numbered from the `input_count` tensors of `inputs`, followed by
/// the result of each dispatch. An input is null for an operand left out, which
/// no dispatch reads. The bindings of a shader are what it reads, in order, its
/// result, then the uniform buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_wgpu_run(
    rt: *mut Runtime,
    shaders: *const *const c_char,
    shader_count: i64,
    program: *const i64,
    length: i64,
    inputs: *const *const Tensor,
    input_count: i64,
    outputs: *mut *mut Tensor,
    output_count: i64,
) -> i32 {
    let input_count = usize::try_from(input_count).expect("negative count");
    let operands: &[*const Tensor] = match input_count {
        0 => &[],
        _ => unsafe { std::slice::from_raw_parts(inputs, input_count) },
    };
    let operands: Vec<_> = operands.iter().map(|t| ("inputs", *t)).collect();
    let _timer = unsafe { timings::start("wgpu_run", &operands) };
    let inputs: Vec<Option<&Tensor>> = operands
        .iter()
        .map(|(_, t)| unsafe { t.as_ref() })
        .collect();
    let shader_count = usize::try_from(shader_count).expect("negative count");
    let shaders: Vec<&str> = (0..shader_count)
        .map(|i| unsafe { text(*shaders.add(i)) })
        .collect();
    let program = unsafe { list(program, length) };
    let rt = unsafe { &*rt };
    if timings::recording() {
        // Which call this is, and what made what it is given.
        timings::next_call();
        let made = |tensor: &*const Tensor| match tensor.is_null() {
            true => "left out".to_string(),
            false => timings::producer(*tensor as usize),
        };
        timings::set_sources(operands.iter().map(|(_, tensor)| made(tensor)).collect());
    }
    let result = lock(&rt.accelerator).run(&shaders, program, &inputs, |t| rt.is_weight(t));
    match result {
        Ok(Some(tensors)) => {
            assert_eq!(
                tensors.len() as i64,
                output_count,
                "runtime_wgpu_run: wrong number of results"
            );
            // Every dispatch computed an operation of the model.
            for _ in 0..program[0] {
                progress::operation_done();
            }
            for (index, tensor) in tensors.into_iter().enumerate() {
                let made = handle(Arc::new(tensor));
                let call = timings::call();
                made_by(made, || format!("GPU call #{call} result {index}"));
                unsafe { *outputs.add(index) = made };
            }
            1
        }
        Ok(None) => 0,
        Err(error) => panic!("runtime_wgpu_run: {error}"),
    }
}

// ---- Element-wise ----

/// `a + b`, with broadcasting.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_add(
    rt: *mut Runtime,
    a: *const Tensor,
    b: *const Tensor,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("add", &[("a", a), ("b", b)]) };
    let result = ops::add(unsafe { &*a }, unsafe { &*b });
    finish("runtime_add", result)
}

/// `a - b`, with broadcasting.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_sub(
    rt: *mut Runtime,
    a: *const Tensor,
    b: *const Tensor,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("sub", &[("a", a), ("b", b)]) };
    let result = ops::sub(unsafe { &*a }, unsafe { &*b });
    finish("runtime_sub", result)
}

/// `a * b`, with broadcasting.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_mul(
    rt: *mut Runtime,
    a: *const Tensor,
    b: *const Tensor,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("mul", &[("a", a), ("b", b)]) };
    let result = ops::mul(unsafe { &*a }, unsafe { &*b });
    finish("runtime_mul", result)
}

/// `a / b`, with broadcasting.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_div(
    rt: *mut Runtime,
    a: *const Tensor,
    b: *const Tensor,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("div", &[("a", a), ("b", b)]) };
    let result = ops::div(unsafe { &*a }, unsafe { &*b });
    finish("runtime_div", result)
}

/// `a` raised to `b`, with broadcasting.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_powf(
    rt: *mut Runtime,
    a: *const Tensor,
    b: *const Tensor,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("powf", &[("a", a), ("b", b)]) };
    let result = ops::powf(unsafe { &*a }, unsafe { &*b });
    finish("runtime_powf", result)
}

/// The larger of `a` and `b`, with broadcasting.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_max_pair(
    rt: *mut Runtime,
    a: *const Tensor,
    b: *const Tensor,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("max_pair", &[("a", a), ("b", b)]) };
    let result = ops::max_pair(unsafe { &*a }, unsafe { &*b });
    finish("runtime_max_pair", result)
}

/// `-input`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_neg(rt: *mut Runtime, input: *const Tensor) -> *mut Tensor {
    let _timer = unsafe { timings::start("neg", &[("input", input)]) };
    let result = ops::neg(unsafe { &*input });
    finish("runtime_neg", result)
}

/// `1 / input`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_recip(rt: *mut Runtime, input: *const Tensor) -> *mut Tensor {
    let _timer = unsafe { timings::start("recip", &[("input", input)]) };
    let result = ops::recip(unsafe { &*input });
    finish("runtime_recip", result)
}

/// Square root.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_sqrt(rt: *mut Runtime, input: *const Tensor) -> *mut Tensor {
    let _timer = unsafe { timings::start("sqrt", &[("input", input)]) };
    let result = ops::sqrt(unsafe { &*input });
    finish("runtime_sqrt", result)
}

/// Natural logarithm.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_log(rt: *mut Runtime, input: *const Tensor) -> *mut Tensor {
    let _timer = unsafe { timings::start("log", &[("input", input)]) };
    let result = ops::log(unsafe { &*input });
    finish("runtime_log", result)
}

/// Sine.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_sin(rt: *mut Runtime, input: *const Tensor) -> *mut Tensor {
    let _timer = unsafe { timings::start("sin", &[("input", input)]) };
    let result = ops::sin(unsafe { &*input });
    finish("runtime_sin", result)
}

/// Cosine.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_cos(rt: *mut Runtime, input: *const Tensor) -> *mut Tensor {
    let _timer = unsafe { timings::start("cos", &[("input", input)]) };
    let result = ops::cos(unsafe { &*input });
    finish("runtime_cos", result)
}

/// `a == b`, boolean result, with broadcasting.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_equal(
    rt: *mut Runtime,
    a: *const Tensor,
    b: *const Tensor,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("equal", &[("a", a), ("b", b)]) };
    let result = ops::equal(unsafe { &*a }, unsafe { &*b });
    finish("runtime_equal", result)
}

/// `a < b`, boolean result, with broadcasting.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_lower(
    rt: *mut Runtime,
    a: *const Tensor,
    b: *const Tensor,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("lower", &[("a", a), ("b", b)]) };
    let result = ops::lower(unsafe { &*a }, unsafe { &*b });
    finish("runtime_lower", result)
}

/// `a <= b`, boolean result, with broadcasting.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_lower_equal(
    rt: *mut Runtime,
    a: *const Tensor,
    b: *const Tensor,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("lower_equal", &[("a", a), ("b", b)]) };
    let result = ops::lower_equal(unsafe { &*a }, unsafe { &*b });
    finish("runtime_lower_equal", result)
}

/// `a && b`, boolean result, with broadcasting.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_bool_and(
    rt: *mut Runtime,
    a: *const Tensor,
    b: *const Tensor,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("bool_and", &[("a", a), ("b", b)]) };
    let result = ops::bool_and(unsafe { &*a }, unsafe { &*b });
    finish("runtime_bool_and", result)
}

/// `on_true` where `condition` holds, else `on_false`, with broadcasting.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_select(
    rt: *mut Runtime,
    condition: *const Tensor,
    on_true: *const Tensor,
    on_false: *const Tensor,
) -> *mut Tensor {
    let _timer = unsafe {
        timings::start(
            "select",
            &[
                ("condition", condition),
                ("on_true", on_true),
                ("on_false", on_false),
            ],
        )
    };
    let result = unsafe { ops::select(&*condition, &*on_true, &*on_false) };
    finish("runtime_select", result)
}

/// `input` limited to `[min, max]`. `min` and `max` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_clamp(
    rt: *mut Runtime,
    input: *const Tensor,
    min: *const Tensor,
    max: *const Tensor,
) -> *mut Tensor {
    let _timer =
        unsafe { timings::start("clamp", &[("input", input), ("min", min), ("max", max)]) };
    let result = unsafe { ops::clamp(&*input, min.as_ref(), max.as_ref()) };
    finish("runtime_clamp", result)
}

/// `input` converted to the element type `dtype`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_cast(
    rt: *mut Runtime,
    input: *const Tensor,
    dtype: i32,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("cast", &[("input", input)]) };
    let result = ops::cast(unsafe { &*input }, dtype);
    finish("runtime_cast", result)
}

// ---- Activations ----

/// Rectified linear unit.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_relu(rt: *mut Runtime, input: *const Tensor) -> *mut Tensor {
    let _timer = unsafe { timings::start("relu", &[("input", input)]) };
    let result = ops::relu(unsafe { &*input });
    finish("runtime_relu", result)
}

/// Logistic function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_sigmoid(rt: *mut Runtime, input: *const Tensor) -> *mut Tensor {
    let _timer = unsafe { timings::start("sigmoid", &[("input", input)]) };
    let result = ops::sigmoid(unsafe { &*input });
    finish("runtime_sigmoid", result)
}

/// Hyperbolic tangent.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_tanh(rt: *mut Runtime, input: *const Tensor) -> *mut Tensor {
    let _timer = unsafe { timings::start("tanh", &[("input", input)]) };
    let result = ops::tanh(unsafe { &*input });
    finish("runtime_tanh", result)
}

/// Exponential linear unit.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_elu(
    rt: *mut Runtime,
    input: *const Tensor,
    alpha: f32,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("elu", &[("input", input)]) };
    let result = ops::elu(unsafe { &*input }, alpha);
    finish("runtime_elu", result)
}

/// Gaussian error linear unit. `approximate` is one of [`gelu`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_gelu(
    rt: *mut Runtime,
    input: *const Tensor,
    approximate: i32,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("gelu", &[("input", input)]) };
    let result = ops::gelu(unsafe { &*input }, approximate);
    finish("runtime_gelu", result)
}

/// Softmax along `axis`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_softmax(
    rt: *mut Runtime,
    input: *const Tensor,
    axis: i64,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("softmax", &[("input", input)]) };
    let result = ops::softmax(unsafe { &*input }, axis);
    finish("runtime_softmax", result)
}

// ---- Reductions ----

/// Mean over `axes`, which may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_mean_dim(
    rt: *mut Runtime,
    input: *const Tensor,
    axes: *const Tensor,
    keepdims: i64,
    noop_with_empty_axes: i64,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("mean_dim", &[("input", input), ("axes", axes)]) };
    let result = unsafe {
        ops::mean_dim(
            &*input,
            axes.as_ref(),
            keepdims != 0,
            noop_with_empty_axes != 0,
        )
    };
    finish("runtime_mean_dim", result)
}

/// Sum over `axes`, which may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_sum_dim(
    rt: *mut Runtime,
    input: *const Tensor,
    axes: *const Tensor,
    keepdims: i64,
    noop_with_empty_axes: i64,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("sum_dim", &[("input", input), ("axes", axes)]) };
    let result = unsafe {
        ops::sum_dim(
            &*input,
            axes.as_ref(),
            keepdims != 0,
            noop_with_empty_axes != 0,
        )
    };
    finish("runtime_sum_dim", result)
}

/// Index of the smallest element along `axis`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_argmin(
    rt: *mut Runtime,
    input: *const Tensor,
    axis: i64,
    keepdims: i64,
    select_last_index: i64,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("argmin", &[("input", input)]) };
    let result = unsafe { ops::argmin(&*input, axis, keepdims != 0, select_last_index != 0) };
    finish("runtime_argmin", result)
}

// ---- Shape ----

/// The dimensions `start..end` of `input` as an i64 vector. Negative values count
/// from the back; out-of-range ones are clamped.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_shape(
    rt: *mut Runtime,
    input: *const Tensor,
    start: i64,
    end: i64,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("shape", &[("input", input)]) };
    let result = ops::shape(unsafe { &*input }, start, end);
    finish("runtime_shape", result)
}

/// ONNX `Reshape`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_reshape(
    rt: *mut Runtime,
    input: *const Tensor,
    shape: *const Tensor,
    allowzero: i64,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("reshape", &[("input", input), ("shape", shape)]) };
    let result = unsafe { ops::reshape(&*input, &*shape, allowzero != 0) };
    finish("runtime_reshape", result)
}

/// Reorders the dimensions; an empty `perm` reverses them.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_permute(
    rt: *mut Runtime,
    input: *const Tensor,
    perm: *const i64,
    perm_len: i64,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("permute", &[("input", input)]) };
    let result = unsafe { ops::permute(&*input, list(perm, perm_len)) };
    finish("runtime_permute", result)
}

/// Removes the size-one dimensions `axes`, or all of them if `axes` is null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_squeeze_dims(
    rt: *mut Runtime,
    input: *const Tensor,
    axes: *const Tensor,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("squeeze_dims", &[("input", input), ("axes", axes)]) };
    let result = unsafe { ops::squeeze_dims(&*input, axes.as_ref()) };
    finish("runtime_squeeze_dims", result)
}

/// Inserts size-one dimensions at `axes`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_unsqueeze_dims(
    rt: *mut Runtime,
    input: *const Tensor,
    axes: *const Tensor,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("unsqueeze_dims", &[("input", input), ("axes", axes)]) };
    let result = ops::unsqueeze_dims(unsafe { &*input }, unsafe { &*axes });
    finish("runtime_unsqueeze_dims", result)
}

/// ONNX `Expand`: broadcasts `input` and `shape` together.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_expand(
    rt: *mut Runtime,
    input: *const Tensor,
    shape: *const Tensor,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("expand", &[("input", input), ("shape", shape)]) };
    let result = unsafe { ops::expand(&*input, &*shape) };
    finish("runtime_expand", result)
}

/// ONNX `Tile`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_repeat(
    rt: *mut Runtime,
    input: *const Tensor,
    repeats: *const Tensor,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("repeat", &[("input", input), ("repeats", repeats)]) };
    let result = unsafe { ops::repeat(&*input, &*repeats) };
    finish("runtime_repeat", result)
}

/// ONNX `Slice`. `axes` and `steps` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_slice(
    rt: *mut Runtime,
    input: *const Tensor,
    starts: *const Tensor,
    ends: *const Tensor,
    axes: *const Tensor,
    steps: *const Tensor,
) -> *mut Tensor {
    let _timer = unsafe {
        timings::start(
            "slice",
            &[
                ("input", input),
                ("starts", starts),
                ("ends", ends),
                ("axes", axes),
                ("steps", steps),
            ],
        )
    };
    let result = unsafe { ops::slice(&*input, &*starts, &*ends, axes.as_ref(), steps.as_ref()) };
    finish("runtime_slice", result)
}

/// ONNX `Pad`. `value` and `axes` may be null. `mode` is one of [`pad_mode`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_pad(
    rt: *mut Runtime,
    input: *const Tensor,
    pads: *const Tensor,
    value: *const Tensor,
    axes: *const Tensor,
    mode: i32,
) -> *mut Tensor {
    let _timer = unsafe {
        timings::start(
            "pad",
            &[
                ("input", input),
                ("pads", pads),
                ("value", value),
                ("axes", axes),
            ],
        )
    };
    let result = unsafe { ops::pad(&*input, &*pads, value.as_ref(), axes.as_ref(), mode) };
    finish("runtime_pad", result)
}

/// Concatenates the `count` tensors in `inputs` along `axis`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_cat(
    rt: *mut Runtime,
    inputs: *const *const Tensor,
    count: i64,
    axis: i64,
) -> *mut Tensor {
    let operands: &[*const Tensor] = match usize::try_from(count) {
        Ok(count @ 1..) => unsafe { std::slice::from_raw_parts(inputs, count) },
        _ => &[],
    };
    let operands: Vec<_> = operands.iter().map(|t| ("inputs", *t)).collect();
    let _timer = unsafe { timings::start("cat", &operands) };
    let count = usize::try_from(count).expect("negative count");
    let inputs: Vec<&Tensor> = match count {
        0 => Vec::new(),
        _ => unsafe { std::slice::from_raw_parts(inputs, count) }
            .iter()
            .map(|t| unsafe { &**t })
            .collect(),
    };
    finish("runtime_cat", ops::cat(&inputs, axis))
}

/// Splits `input` along `axis` into `count` tensors, stored in `outputs`. Without
/// `sizes` (null) the parts are equal, except that the last may be smaller.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_split(
    rt: *mut Runtime,
    input: *const Tensor,
    sizes: *const Tensor,
    axis: i64,
    outputs: *mut *mut Tensor,
    count: i64,
) {
    let _timer = unsafe { timings::start("split", &[("input", input), ("sizes", sizes)]) };
    let count = usize::try_from(count).expect("negative count");
    let result = unsafe { ops::split(&*input, sizes.as_ref(), axis, count) };
    match result {
        Ok(parts) => {
            progress::operation_done();
            for (i, part) in parts.into_iter().enumerate() {
                unsafe { outputs.add(i).write(handle(Arc::new(part))) }
            }
        }
        Err(error) => panic!("runtime_split: {error}"),
    }
}

// ---- Indexing ----

/// ONNX `Gather`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_take(
    rt: *mut Runtime,
    input: *const Tensor,
    indices: *const Tensor,
    axis: i64,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("take", &[("input", input), ("indices", indices)]) };
    let result = ops::take(unsafe { &*input }, unsafe { &*indices }, axis);
    finish("runtime_take", result)
}

/// ONNX `GatherND`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_gather_nd(
    rt: *mut Runtime,
    input: *const Tensor,
    indices: *const Tensor,
    batch_dims: i64,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("gather_nd", &[("input", input), ("indices", indices)]) };
    let result = unsafe { ops::gather_nd(&*input, &*indices, batch_dims) };
    finish("runtime_gather_nd", result)
}

/// ONNX `ScatterND`. `reduction` is one of [`reduction`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_update_slice(
    rt: *mut Runtime,
    input: *const Tensor,
    update: *const Tensor,
    starts: *const Tensor,
) -> *mut Tensor {
    let _timer = unsafe {
        timings::start(
            "update_slice",
            &[("input", input), ("update", update), ("starts", starts)],
        )
    };
    let result = unsafe { ops::update_slice(&*input, &*update, &*starts) };
    finish("runtime_update_slice", result)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_scatter_nd(
    rt: *mut Runtime,
    input: *const Tensor,
    indices: *const Tensor,
    updates: *const Tensor,
    reduction: i32,
) -> *mut Tensor {
    let _timer = unsafe {
        timings::start(
            "scatter_nd",
            &[("input", input), ("indices", indices), ("updates", updates)],
        )
    };
    let result = unsafe { ops::scatter_nd(&*input, &*indices, &*updates, reduction) };
    finish("runtime_scatter_nd", result)
}

/// ONNX `Range`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_range(
    rt: *mut Runtime,
    start: *const Tensor,
    limit: *const Tensor,
    delta: *const Tensor,
) -> *mut Tensor {
    let _timer = unsafe {
        timings::start(
            "range",
            &[("start", start), ("limit", limit), ("delta", delta)],
        )
    };
    let result = unsafe { ops::range(&*start, &*limit, &*delta) };
    finish("runtime_range", result)
}

// ---- Neural network ----

/// Matrix product with broadcasting (numpy `matmul`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_matmul(
    rt: *mut Runtime,
    a: *const Tensor,
    b: *const Tensor,
) -> *mut Tensor {
    let _timer = unsafe { timings::start("matmul", &[("a", a), ("b", b)]) };
    let result = ops::matmul(unsafe { &*a }, unsafe { &*b });
    finish("runtime_matmul", result)
}

/// ONNX `Conv` with explicit padding. `bias` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_conv(
    rt: *mut Runtime,
    input: *const Tensor,
    weight: *const Tensor,
    bias: *const Tensor,
    strides: *const i64,
    strides_len: i64,
    pads: *const i64,
    pads_len: i64,
    dilations: *const i64,
    dilations_len: i64,
    group: i64,
) -> *mut Tensor {
    let _timer = unsafe {
        timings::start(
            "conv",
            &[("input", input), ("weight", weight), ("bias", bias)],
        )
    };
    let result = unsafe {
        let geometry = ops::Geometry {
            strides: list(strides, strides_len),
            pads: list(pads, pads_len),
            dilations: list(dilations, dilations_len),
            group,
        };
        ops::conv(&*input, &*weight, bias.as_ref(), geometry)
    };
    finish("runtime_conv", result)
}

/// ONNX `ConvTranspose` with explicit padding. `bias` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_conv_transpose(
    rt: *mut Runtime,
    input: *const Tensor,
    weight: *const Tensor,
    bias: *const Tensor,
    strides: *const i64,
    strides_len: i64,
    pads: *const i64,
    pads_len: i64,
    dilations: *const i64,
    dilations_len: i64,
    output_padding: *const i64,
    output_padding_len: i64,
    group: i64,
) -> *mut Tensor {
    let _timer = unsafe {
        timings::start(
            "conv_transpose",
            &[("input", input), ("weight", weight), ("bias", bias)],
        )
    };
    let result = unsafe {
        let geometry = ops::Geometry {
            strides: list(strides, strides_len),
            pads: list(pads, pads_len),
            dilations: list(dilations, dilations_len),
            group,
        };
        ops::conv_transpose(
            &*input,
            &*weight,
            bias.as_ref(),
            geometry,
            list(output_padding, output_padding_len),
        )
    };
    finish("runtime_conv_transpose", result)
}

/// ONNX `LayerNormalization`. `bias` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_layer_norm(
    rt: *mut Runtime,
    input: *const Tensor,
    scale: *const Tensor,
    bias: *const Tensor,
    axis: i64,
    epsilon: f32,
) -> *mut Tensor {
    let _timer = unsafe {
        timings::start(
            "layer_norm",
            &[("input", input), ("scale", scale), ("bias", bias)],
        )
    };
    let result = unsafe { ops::layer_norm(&*input, &*scale, bias.as_ref(), axis, epsilon) };
    finish("runtime_layer_norm", result)
}

/// ONNX `STFT`. `window` and `frame_length` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_stft(
    rt: *mut Runtime,
    signal: *const Tensor,
    frame_step: *const Tensor,
    window: *const Tensor,
    frame_length: *const Tensor,
    onesided: i64,
) -> *mut Tensor {
    let _timer = unsafe {
        timings::start(
            "stft",
            &[
                ("signal", signal),
                ("frame_step", frame_step),
                ("window", window),
                ("frame_length", frame_length),
            ],
        )
    };
    let result = unsafe {
        ops::stft(
            &*signal,
            &*frame_step,
            window.as_ref(),
            frame_length.as_ref(),
            onesided != 0,
        )
    };
    finish("runtime_stft", result)
}

// ---- Quantized ----

/// `com.microsoft.MatMulNBits`: `a` times the block-quantized matrix `b`.
/// `zero_points` and `bias` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_matmul_nbits(
    rt: *mut Runtime,
    a: *const Tensor,
    b: *const Tensor,
    scales: *const Tensor,
    zero_points: *const Tensor,
    bias: *const Tensor,
    k: i64,
    n: i64,
    bits: i64,
    block_size: i64,
) -> *mut Tensor {
    let _timer = unsafe {
        timings::start(
            "matmul_nbits",
            &[
                ("a", a),
                ("b", b),
                ("scales", scales),
                ("zero_points", zero_points),
                ("bias", bias),
            ],
        )
    };
    let how = ops::NBits {
        k,
        n,
        bits,
        block_size,
    };
    let result = unsafe {
        let rt = &*rt;
        let (b, scales, zero_points) = (&*b, &*scales, zero_points.as_ref());
        // Only loaded weights are sure to stay where they are, unchanged, for as
        // long as what is made from them is kept.
        let lasting = [Some(b), Some(scales), zero_points]
            .into_iter()
            .flatten()
            .all(|t| rt.is_weight(t));
        let cache = lasting.then_some(&rt.dequantized);
        ops::matmul_nbits(&*a, b, scales, zero_points, bias.as_ref(), how, cache)
    };
    finish("runtime_matmul_nbits", result)
}

/// `com.microsoft.GatherBlockQuantized`. `zero_points` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn runtime_gather_block_quantized(
    rt: *mut Runtime,
    data: *const Tensor,
    indices: *const Tensor,
    scales: *const Tensor,
    zero_points: *const Tensor,
    bits: i64,
    block_size: i64,
    gather_axis: i64,
    quantize_axis: i64,
) -> *mut Tensor {
    let _timer = unsafe {
        timings::start(
            "gather_block_quantized",
            &[
                ("data", data),
                ("indices", indices),
                ("scales", scales),
                ("zero_points", zero_points),
            ],
        )
    };
    let how = ops::Quantization {
        bits,
        block_size,
        gather_axis,
        quantize_axis,
    };
    let result = unsafe {
        ops::gather_block_quantized(&*data, &*indices, &*scales, zero_points.as_ref(), how)
    };
    finish("runtime_gather_block_quantized", result)
}

#[cfg(test)]
mod tests;
