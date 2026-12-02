use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use safetensors::tensor::TensorView;

#[test]
fn tensors_round_trip_and_are_counted() {
    unsafe {
        let rt = runtime_new();
        let dims = [2i64];
        let data = [1u8, 2, 3, 4];
        let tensor = runtime_tensor_new(rt, dtype::U16, 1, dims.as_ptr(), data.as_ptr(), 4);
        assert_eq!(runtime_tensor_dtype(rt, tensor), dtype::U16);
        assert_eq!(runtime_tensor_rank(rt, tensor), 1);
        let (mut shape, mut read) = ([0i64], [0u8; 4]);
        runtime_tensor_dims(rt, tensor, shape.as_mut_ptr());
        runtime_tensor_read(rt, tensor, read.as_mut_ptr(), 4);
        assert_eq!((shape, read), (dims, data));
        let again = runtime_retain(rt, tensor);
        runtime_release(rt, tensor);
        assert_eq!(runtime_tensor_rank(rt, again), 1);
        runtime_release(rt, again);
        runtime_release(rt, std::ptr::null_mut());
        runtime_destroy(rt);
    }
}

#[test]
fn fetches_loaded_weights() {
    let path = std::env::temp_dir().join(format!("runtime-{}.safetensors", std::process::id()));
    let tensor = TensorView::new(Dtype::U8, vec![1, 3], &[7, 8, 9]).unwrap();
    safetensors::serialize_to_file([("w", tensor)], None, &path).unwrap();
    let mut rt = Runtime::default();
    assert_eq!(rt.load_weights(&path), Ok(1));
    let file = path.file_name().unwrap().to_str().unwrap();
    let weight = rt.weight(file, "w").unwrap();
    assert_eq!(
        (weight.dtype, weight.dims.as_slice(), weight.data.as_slice()),
        (dtype::U8, &[1i64, 3][..], &[7u8, 8, 9][..])
    );
    // Read once.
    assert!(Arc::ptr_eq(&weight, &rt.weight(file, "w").unwrap()));
    assert!(rt.weight(file, "x").is_err());
    assert!(rt.weight("other.safetensors", "w").is_err());
    std::fs::remove_file(path).unwrap();
}

#[test]
fn keeps_what_a_function_makes_until_weights_are_loaded() {
    static MADE: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn make(rt: *mut Runtime, _: *const *mut Tensor, outputs: *mut *mut Tensor) {
        MADE.fetch_add(1, Ordering::Relaxed);
        let (dims, data) = ([1i64], [7u8]);
        unsafe {
            *outputs = runtime_tensor_new(rt, dtype::U8, 1, dims.as_ptr(), data.as_ptr(), 1);
        }
    }
    let path =
        std::env::temp_dir().join(format!("runtime-once-{}.safetensors", std::process::id()));
    let tensor = TensorView::new(Dtype::U8, vec![1], &[1]).unwrap();
    safetensors::serialize_to_file([("w", tensor)], None, &path).unwrap();
    let mut rt = Runtime::default();
    let once = |rt: &mut Runtime| {
        let mut out = std::ptr::null_mut();
        let make: driver::Run = make;
        // SAFETY: `make` writes one result.
        unsafe { runtime_once(rt, make as *const _, &mut out, 1) };
        out
    };
    for loaded in 1..=2 {
        rt.load_weights(&path).unwrap();
        let (first, second) = (once(&mut rt), once(&mut rt));
        assert_eq!(first, second);
        assert_eq!(MADE.load(Ordering::Relaxed), loaded);
        // SAFETY: both are live.
        unsafe {
            assert_eq!((&(*first).data)[..], [7]);
            // It stays where it is, as a weight does.
            assert!(rt.is_weight(&*first));
            runtime_release(&mut rt, first);
            runtime_release(&mut rt, second);
        }
    }
    std::fs::remove_file(path).unwrap();
}

/// Handles that several threads of a test call the runtime with.
#[derive(Clone, Copy)]
struct Handles {
    rt: *mut Runtime,
    a: *const Tensor,
}

// SAFETY: the runtime and tensors may be shared between threads.
unsafe impl Sync for Handles {}

#[test]
fn threads_share_the_runtime() {
    let name = format!("runtime-shared-{}.safetensors", std::process::id());
    let path = std::env::temp_dir().join(&name);
    // 8 matrices of 64 rows of 32 weights in 4 bits, each its own, in blocks of
    // 16, which are kept unpacked.
    let weights: Vec<Vec<u8>> = (0..8)
        .map(|m| {
            (0..64 * 16)
                .map(|i| ((i * 7 + m * 13) % 251) as u8)
                .collect()
        })
        .collect();
    let scales: Vec<u8> = (0..128u8)
        .flat_map(|i| (f32::from(i % 5 + 1) * 0.125).to_le_bytes())
        .collect();
    let names: Vec<String> = (0..8).map(|m| format!("b{m}")).collect();
    let mut tensors: Vec<(&str, TensorView)> = names
        .iter()
        .zip(&weights)
        .map(|(name, data)| {
            let view = TensorView::new(Dtype::U8, vec![64, 2, 8], data).unwrap();
            (name.as_str(), view)
        })
        .collect();
    let view = TensorView::new(Dtype::F32, vec![128], &scales).unwrap();
    tensors.push(("s", view));
    safetensors::serialize_to_file(tensors, None, &path).unwrap();
    let mut runtime = Runtime::default();
    runtime.load_weights(&path).unwrap();
    let values: Vec<u8> = (0..32u8)
        .flat_map(|i| (f32::from(i % 7) - 3.0).to_le_bytes())
        .collect();
    let rt: *mut Runtime = &mut runtime;
    let a = unsafe { runtime_tensor_new(rt, dtype::F32, 1, [32].as_ptr(), values.as_ptr(), 128) };
    let handles = Handles { rt, a };
    let file = std::ffi::CString::new(name).unwrap();
    // The product with one of the weights, fetched and made as a model would.
    let product = |handles: Handles, matrix: usize| unsafe {
        let Handles { rt, a } = handles;
        let b = std::ffi::CString::new(format!("b{matrix}")).unwrap();
        let b = runtime_weight(rt, file.as_ptr(), b.as_ptr());
        let s = runtime_weight(rt, file.as_ptr(), c"s".as_ptr());
        let a = runtime_retain(rt, a);
        let none = std::ptr::null();
        let out = runtime_matmul_nbits(rt, a, b, s, none, none, 32, 64, 4, 16);
        let data = (*out).data.to_vec();
        for tensor in [out, a, b, s] {
            runtime_release(rt, tensor);
        }
        data
    };
    let together: Vec<Mutex<Vec<u8>>> = (0..256).map(|_| Mutex::default()).collect();
    std::thread::scope(|scope| {
        for first in 0..4 {
            let (together, product, handles) = (&together, &product, &handles);
            scope.spawn(move || {
                // All first use the weights at about the same time.
                for at in (first..together.len()).step_by(4) {
                    *lock(&together[at]) = product(*handles, at / 4 % 8);
                }
            });
        }
    });
    assert_eq!(lock(&runtime.weights).read.len(), 9);
    assert_eq!(lock(&runtime.dequantized).len(), 8);
    // As one thread gets them without anything kept.
    runtime.load_weights(&path).unwrap();
    let handles = Handles {
        rt: &mut runtime,
        a,
    };
    for (at, found) in together.iter().enumerate() {
        assert_eq!(*lock(found), product(handles, at / 4 % 8), "{at}");
    }
    unsafe { runtime_release(handles.rt, a) };
    std::fs::remove_file(path).unwrap();
}

#[test]
fn keeps_dequantized_weights_only_for_loaded_ones() {
    let name = format!("runtime-nbits-{}.safetensors", std::process::id());
    let path = std::env::temp_dir().join(&name);
    let one = 1.0f32.to_le_bytes();
    let tensors = [
        (
            "b",
            TensorView::new(Dtype::U8, vec![1, 1, 8], &[0x99; 8]).unwrap(),
        ),
        ("s", TensorView::new(Dtype::F32, vec![1], &one).unwrap()),
    ];
    safetensors::serialize_to_file(tensors, None, &path).unwrap();
    let rt = &mut Runtime::default();
    rt.load_weights(&path).unwrap();
    let b = handle(rt.weight(&name, "b").unwrap());
    let scales = handle(rt.weight(&name, "s").unwrap());
    let values = [1.0f32; 16].map(f32::to_le_bytes);
    let values = values.as_flattened();
    unsafe {
        let a = runtime_tensor_new(rt, dtype::F32, 1, [16].as_ptr(), values.as_ptr(), 64);
        let multiply = |rt: &mut Runtime, scales| {
            let none = std::ptr::null();
            let out = runtime_matmul_nbits(rt, a, b, scales, none, none, 16, 1, 4, 16);
            // Every weight is 9, less the default zero point of 8.
            assert_eq!((&(*out).data)[..], 16.0f32.to_le_bytes());
            runtime_release(rt, out);
        };
        // Scales that are not a weight: nothing is kept.
        let copy = runtime_tensor_new(rt, dtype::F32, 1, [1].as_ptr(), one.as_ptr(), 4);
        multiply(rt, copy);
        assert_eq!(lock(&rt.dequantized).len(), 0);
        multiply(rt, scales);
        multiply(rt, scales);
        assert_eq!(lock(&rt.dequantized).len(), 1);
        // Loading again forgets them.
        rt.load_weights(&path).unwrap();
        assert_eq!(lock(&rt.dequantized).len(), 0);
        for tensor in [a, copy, b, scales] {
            runtime_release(rt, tensor);
        }
    }
    std::fs::remove_file(path).unwrap();
}
