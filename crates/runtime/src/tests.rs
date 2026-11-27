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
    assert!(Rc::ptr_eq(&weight, &rt.weight(file, "w").unwrap()));
    assert!(rt.weight(file, "x").is_err());
    assert!(rt.weight("other.safetensors", "w").is_err());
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
        assert_eq!(rt.dequantized.len(), 0);
        multiply(rt, scales);
        multiply(rt, scales);
        assert_eq!(rt.dequantized.len(), 1);
        // Loading again forgets them.
        rt.load_weights(&path).unwrap();
        assert_eq!(rt.dequantized.len(), 0);
        for tensor in [a, copy, b, scales] {
            runtime_release(rt, tensor);
        }
    }
    std::fs::remove_file(path).unwrap();
}
