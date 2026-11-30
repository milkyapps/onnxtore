use std::ffi::CString;

use safetensors::Dtype;
use safetensors::tensor::TensorView;

use super::*;
use crate::{Runtime, ops, runtime_release, runtime_wgpu_dispatch};

/// The shader the compiler embeds for matrix products.
const SHADER: &str =
    include_str!("../../../../onnxtore/src/mlir/lowerings/runtime2wgsl/matmul.wgsl");
/// The rows and columns one of its workgroups computes.
const TILE: [i64; 2] = [8, 32];

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn floats(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(4)
        .map(|w| f32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect()
}

/// Values between -1 and 1 with no pattern a wrong index would preserve.
fn values(count: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f32::from((state >> 16) as u16) / 32_768.0 - 1.0
        })
        .collect()
}

fn tensor(dims: &[i64], seed: u32) -> Tensor {
    let count = dims.iter().product::<i64>() as usize;
    Tensor {
        dtype: dtype::F32,
        dims: dims.to_vec(),
        data: Rc::new(bytes(&values(count, seed))),
    }
}

/// Calls the runtime as compiled code does. `None` if it declined.
fn dispatch(rt: &mut Runtime, a: &Tensor, b: &Tensor) -> Option<(Vec<i64>, Vec<f32>)> {
    let shader = CString::new(SHADER).unwrap();
    let inputs = [std::ptr::from_ref(a), std::ptr::from_ref(b)];
    unsafe {
        let result = runtime_wgpu_dispatch(
            rt,
            shader.as_ptr(),
            shape_rule::MATRIX_PRODUCT,
            TILE[0],
            TILE[1],
            inputs.as_ptr(),
            2,
        );
        let tensor = result.as_ref()?;
        assert_eq!(tensor.dtype, dtype::F32);
        let copy = (tensor.dims.clone(), floats(&tensor.data));
        runtime_release(rt, result);
        Some(copy)
    }
}

/// That the GPU agrees with the CPU, within what rounding the sums in another
/// order can change.
fn assert_agrees(rt: &mut Runtime, a: &Tensor, b: &Tensor) {
    let what = format!("{:?} x {:?}", a.dims, b.dims);
    let expected = ops::matmul(a, b).unwrap();
    // The product of the magnitudes bounds the error of each element.
    let magnitude = |t: &Tensor| Tensor {
        dtype: t.dtype,
        dims: t.dims.clone(),
        data: Rc::new(bytes(
            &floats(&t.data).iter().map(|v| v.abs()).collect::<Vec<_>>(),
        )),
    };
    let bound = floats(&ops::matmul(&magnitude(a), &magnitude(b)).unwrap().data);
    let (dims, result) = dispatch(rt, a, b).unwrap_or_else(|| panic!("{what}: declined"));
    assert_eq!(dims, expected.dims, "{what}");
    let expected = floats(&expected.data);
    assert_eq!(result.len(), expected.len(), "{what}");
    for (index, ((got, want), bound)) in result.iter().zip(&expected).zip(&bound).enumerate() {
        assert!(
            (got - want).abs() <= 1e-5 * bound,
            "{what}: element {index} is {got}, not {want}"
        );
    }
}

#[test]
fn plans_products_with_a_matrix_on_the_right() {
    let plan_of = |a: &[i64], b: &[i64]| {
        plan(shape_rule::MATRIX_PRODUCT, &[&tensor(a, 1), &tensor(b, 2)]).unwrap()
    };
    assert_eq!(
        plan_of(&[2, 3, 5], &[5, 7]),
        Some(Plan {
            dims: vec![2, 3, 7],
            uniform: [6, 5, 7, 0],
            extent: [6, 7],
        })
    );
    // A vector, a batch on the right, sizes that disagree, and nothing to do.
    for (a, b) in [
        (&[5][..], &[5, 7][..]),
        (&[2, 5], &[2, 5, 7]),
        (&[2, 5], &[5]),
        (&[2, 5], &[4, 7]),
        (&[0, 5], &[5, 7]),
        (&[2, 0], &[0, 7]),
    ] {
        assert_eq!(plan_of(a, b), None, "{a:?} x {b:?}");
    }
    let mut integers = tensor(&[2, 5], 1);
    integers.dtype = dtype::I32;
    let inputs = [&integers, &tensor(&[5, 7], 2)];
    assert_eq!(plan(shape_rule::MATRIX_PRODUCT, &inputs), Ok(None));
    assert!(plan(99, &inputs).is_err());
}

#[test]
#[ignore = "needs a GPU"]
fn multiplies_like_the_cpu() {
    let mut rt = Runtime::default();
    // Around the edges of a workgroup, which covers 8 rows by 32 columns.
    for rows in [1, 7, 8, 9, 25] {
        for columns in [1, 3, 4, 31, 32, 33] {
            assert_agrees(&mut rt, &tensor(&[rows, 5], 1), &tensor(&[5, columns], 2));
        }
    }
    // Leading dimensions are rows, and the sizes of the compiled models.
    assert_agrees(&mut rt, &tensor(&[2, 3, 11, 17], 3), &tensor(&[17, 13], 4));
    assert_agrees(&mut rt, &tensor(&[1, 25, 512], 5), &tensor(&[512, 1024], 6));
}

#[test]
#[ignore = "needs a GPU"]
fn declines_what_the_shader_does_not_cover() {
    let mut rt = Runtime::default();
    let batched = dispatch(&mut rt, &tensor(&[2, 3, 4], 1), &tensor(&[2, 4, 3], 2));
    assert_eq!(batched, None);
    assert_eq!(
        dispatch(&mut rt, &tensor(&[2, 3], 1), &tensor(&[4, 3], 2)),
        None
    );
}

#[test]
#[ignore = "needs a GPU"]
fn uploads_weights_again_once_replaced() {
    let name = format!("runtime-gpu-{}.safetensors", std::process::id());
    let path = std::env::temp_dir().join(&name);
    let mut rt = Runtime::default();
    let a = tensor(&[3, 4], 1);
    // The second file takes the place of the first.
    for seed in [2, 3] {
        let data = bytes(&values(20, seed));
        let view = TensorView::new(Dtype::F32, vec![4, 5], &data).unwrap();
        safetensors::serialize_to_file([("w", view)], None, &path).unwrap();
        rt.load_weights(&path).unwrap();
        let weight = rt.weight(&name, "w").unwrap();
        assert_agrees(&mut rt, &a, &weight);
        // Once more, from the GPU's copy.
        assert_agrees(&mut rt, &a, &weight);
        assert_eq!(rt.accelerator.weights.len(), 1);
    }
    std::fs::remove_file(path).unwrap();
}
