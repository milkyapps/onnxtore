use std::ffi::CString;

use crate::lock;

use safetensors::Dtype;
use safetensors::tensor::TensorView;

use super::*;
use crate::{Runtime, ops, runtime_release, runtime_wgpu_run};

/// The shader the compiler embeds for matrix products.
const SHADER: &str =
    include_str!("../../../../onnxtore/src/mlir/lowerings/runtime2wgsl/matmul.wgsl");

/// A function that is one matrix product of its two arguments, a workgroup
/// covering 8 rows by 32 columns.
const MATMUL: [i64; 11] = [1, 0, 0, 8, 32, 0, 2, 0, 1, 1, 2];

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn floats(data: &[u8]) -> Vec<f32> {
    data.as_chunks::<4>()
        .0
        .iter()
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
        data: Arc::new(bytes_of(&values(count, seed))),
    }
}

/// Calls the runtime as compiled code does. `None` if it declined.
fn product(rt: &mut Runtime, a: &Tensor, b: &Tensor) -> Option<(Vec<i64>, Vec<f32>)> {
    let shader = CString::new(SHADER).unwrap();
    let shaders = [shader.as_ptr()];
    let inputs = [std::ptr::from_ref(a), std::ptr::from_ref(b)];
    let mut output = std::ptr::null_mut();
    unsafe {
        let ran = runtime_wgpu_run(
            rt,
            shaders.as_ptr(),
            1,
            MATMUL.as_ptr(),
            MATMUL.len() as i64,
            inputs.as_ptr(),
            2,
            &mut output,
            1,
        );
        if ran == 0 {
            assert!(output.is_null());
            return None;
        }
        let tensor: &Tensor = &*output;
        assert_eq!(tensor.dtype, dtype::F32);
        let copy = (tensor.dims.clone(), floats(&tensor.data));
        runtime_release(rt, output);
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
        data: Arc::new(bytes_of(
            &floats(&t.data).iter().map(|v| v.abs()).collect::<Vec<_>>(),
        )),
    };
    let bound = floats(&ops::matmul(&magnitude(a), &magnitude(b)).unwrap().data);
    let (dims, result) = product(rt, a, b).unwrap_or_else(|| panic!("{what}: declined"));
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
fn reads_programs() {
    let program = read(&MATMUL, 1, 2).unwrap();
    assert_eq!(
        program,
        Program {
            dispatches: vec![Dispatch {
                shader: 0,
                rule: shape_rule::MATRIX_PRODUCT,
                tile: [8, 32],
                parameters: Vec::new(),
                inputs: vec![0, 1],
            }],
            outputs: vec![2],
        }
    );
    // Cut short, too long, a shader and a value there are none of, an argument
    // returned, an empty tile.
    let changed = |at: usize, to: i64| {
        let mut words = MATMUL.to_vec();
        words[at] = to;
        words
    };
    for bad in [
        MATMUL[..10].to_vec(),
        [&MATMUL[..], &[0]].concat(),
        changed(1, 1),
        changed(7, 2),
        changed(10, 1),
        changed(3, 0),
        changed(0, -1),
        changed(5, -1),
    ] {
        assert!(read(&bad, 1, 2).is_err(), "{bad:?}");
    }
    // Parameters of a rule.
    let words = [1, 0, 2, 8, 32, 3, 32, 8, 16, 1, 0, 1, 1];
    let program = read(&words, 1, 1).unwrap();
    assert_eq!(program.dispatches[0].parameters, [32, 8, 16]);
    assert_eq!(program.dispatches[0].inputs, [0]);
}

#[test]
fn plans_matrix_products() {
    let plan_of =
        |a: &[i64], b: &[i64]| plan(shape_rule::MATRIX_PRODUCT, [8, 32], &[], &[a, b]).unwrap();
    let expected = |dims: &[i64], uniform: [u32; 5], workgroups| {
        Some(Plan {
            dims: dims.to_vec(),
            uniform: [&uniform[..], &[0; 3]].concat(),
            workgroups,
        })
    };
    // One matrix on the right: everything before the columns of `a` is rows.
    assert_eq!(
        plan_of(&[2, 9, 5], &[5, 33]),
        expected(&[2, 9, 33], [18, 5, 33, 0, 0], [2, 3, 1])
    );
    // Batches on both sides, then one shared by all on either.
    assert_eq!(
        plan_of(&[3, 2, 4, 5], &[3, 2, 5, 7]),
        expected(&[3, 2, 4, 7], [4, 5, 7, 20, 35], [1, 1, 6])
    );
    assert_eq!(
        plan_of(&[3, 4, 5], &[1, 5, 7]),
        expected(&[3, 4, 7], [4, 5, 7, 20, 0], [1, 1, 3])
    );
    assert_eq!(
        plan_of(&[4, 5], &[3, 5, 7]),
        expected(&[3, 4, 7], [4, 5, 7, 0, 35], [1, 1, 3])
    );
    // A vector, sizes that disagree, batches that repeat along some dimensions
    // only, and nothing to do.
    for (a, b) in [
        (&[5][..], &[5, 7][..]),
        (&[2, 5], &[5]),
        (&[2, 5], &[4, 7]),
        (&[3, 2, 4], &[2, 4, 7]),
        (&[3, 1, 2, 4], &[1, 2, 4, 7]),
        (&[0, 5], &[5, 7]),
        (&[2, 0], &[0, 7]),
    ] {
        assert_eq!(plan_of(a, b), None, "{a:?} x {b:?}");
    }
}

#[test]
fn plans_elementwise_operations() {
    let plan_of = |inputs: &[&[i64]]| plan(shape_rule::ELEMENTWISE, [1, 64], &[], inputs).unwrap();
    let words = |plan: &Plan, at: usize| plan.uniform[at..at + 3].to_vec();
    // Equal shapes join into one dimension.
    let same = plan_of(&[&[2, 3, 100], &[2, 3, 100]]).unwrap();
    assert_eq!(same.dims, [2, 3, 100]);
    assert_eq!(same.workgroups, [10, 1, 1]);
    assert_eq!(same.uniform[..2], [600, 1]);
    assert_eq!(
        (words(&same, 4), words(&same, 12), words(&same, 20)),
        (vec![600, 0, 0], vec![1, 0, 0], vec![1, 0, 0])
    );
    // The right repeats along the middle, and the left along the inside.
    let both = plan_of(&[&[5, 4, 1], &[1, 3]]).unwrap();
    assert_eq!(both.dims, [5, 4, 3]);
    assert_eq!(both.uniform[..2], [60, 2]);
    assert_eq!(
        (words(&both, 4), words(&both, 12), words(&both, 20)),
        (vec![3, 20, 0], vec![0, 1, 0], vec![1, 0, 0])
    );
    // A single operand, and a scalar.
    assert_eq!(plan_of(&[&[4, 5]]).unwrap().uniform[..2], [20, 1]);
    assert_eq!(plan_of(&[&[], &[]]).unwrap().uniform[..2], [1, 0]);
    // Shapes that do not broadcast, nothing to do, and too many ways of
    // repeating.
    assert_eq!(plan_of(&[&[2, 3], &[2, 4]]), None);
    assert_eq!(plan_of(&[&[0, 3]]), None);
    let alternating =
        |first: i64| -> Vec<i64> { (0..9).map(|i| if i % 2 == first { 2 } else { 1 }).collect() };
    assert_eq!(plan_of(&[&alternating(0), &alternating(1)]), None);
    assert!(plan(99, [1, 1], &[], &[]).is_err());
}

#[test]
fn plans_permutations() {
    let dims: &[i64] = &[2, 3, 4];
    let plan_of = |order: &[u32], inputs: &[&[i64]]| {
        plan(shape_rule::PERMUTE, [1, 64], order, inputs).unwrap()
    };
    let words = |plan: &Plan, at: usize| plan.uniform[at..at + 3].to_vec();
    let swapped = plan_of(&[0, 2, 1], &[dims]).unwrap();
    assert_eq!(swapped.dims, [2, 4, 3]);
    assert_eq!(swapped.uniform[..2], [24, 3]);
    assert_eq!(
        (words(&swapped, 4), words(&swapped, 12)),
        (vec![3, 4, 2], vec![4, 1, 12])
    );
    // Dimensions that stay together are one, as are those of no change at all.
    let rotated = plan_of(&[2, 0, 1], &[dims]).unwrap();
    assert_eq!(rotated.uniform[..2], [24, 2]);
    assert_eq!(
        (words(&rotated, 4), words(&rotated, 12)),
        (vec![6, 4, 0], vec![4, 1, 0])
    );
    assert_eq!(plan_of(&[0, 1, 2], &[dims]).unwrap().uniform[..2], [24, 1]);
    assert_eq!(plan_of(&[], &[dims]).unwrap().dims, [4, 3, 2]);
    for order in [&[0, 1][..], &[0, 0, 1], &[0, 1, 3]] {
        assert_eq!(plan_of(order, &[dims]), None, "{order:?}");
    }
    assert_eq!(plan_of(&[1, 0], &[&[0, 3]]), None);
    assert_eq!(plan_of(&[0], &[dims, dims]), None);
}

#[test]
fn plans_reshapes_from_the_shape_the_host_holds() {
    // One reshape of the first argument to what the second holds, and no shader.
    let words = [1, 0, 5, 1, 1, 1, 0, 2, 0, 1, 1, 2];
    let program = read(&words, 0, 2).unwrap();
    assert!(program.dispatches[0].is_view());
    assert_eq!(program.dispatches[0].on_the_gpu(), [0]);
    // A view with a shader, and a shader rule without one.
    assert!(read(&words, 1, 2).is_err());
    let mut other = words;
    other[2] = 0;
    assert!(read(&other, 0, 2).is_err());

    let shape = |values: &[i64]| Tensor {
        dtype: dtype::I64,
        dims: vec![values.len() as i64],
        data: Arc::new(values.iter().flat_map(|v| v.to_le_bytes()).collect()),
    };
    let input = tensor(&[2, 12], 1);
    let planned = |target: &Tensor| {
        plan_all(&program, &[Some(&input), Some(target)])
            .unwrap()
            .map(|plans| plans[0].dims.clone())
    };
    assert_eq!(planned(&shape(&[0, 3, -1])), Some(vec![2, 3, 4]));
    // A shape that does not fit, and one that is not of `i64`.
    assert_eq!(planned(&shape(&[5, -1])), None);
    assert_eq!(planned(&tensor(&[2], 2)), None);
}

#[test]
fn plans_means_along_the_axis_the_host_holds() {
    // One mean of the first argument along what the second holds, keeping it.
    let words = [1, 0, 6, 1, 64, 1, 1, 2, 0, 1, 1, 2];
    let program = read(&words, 1, 2).unwrap();
    assert!(!program.dispatches[0].is_view());
    assert_eq!(program.dispatches[0].on_the_gpu(), [0]);

    let axes = |values: &[i64]| Tensor {
        dtype: dtype::I64,
        dims: vec![values.len() as i64],
        data: Arc::new(values.iter().flat_map(|v| v.to_le_bytes()).collect()),
    };
    let dims: &[i64] = &[3, 5, 70];
    let planned = |keepdims: u32, along: &[i64]| mean([1, 64], &[keepdims], dims, &axes(along));
    let kept = planned(1, &[-1]).unwrap();
    assert_eq!(kept.dims, [3, 5, 1]);
    assert_eq!(kept.uniform, [15, 70, 1, 0]);
    assert_eq!(kept.workgroups, [1, 1, 1]);
    let dropped = planned(0, &[1]).unwrap();
    assert_eq!(dropped.dims, [3, 70]);
    assert_eq!(dropped.uniform, [210, 5, 70, 0]);
    assert_eq!(dropped.workgroups, [4, 1, 1]);
    for along in [&[3][..], &[-4], &[], &[0, 1]] {
        assert_eq!(planned(1, along), None, "{along:?}");
    }
    // The axis must be an argument of `i64`.
    let input = tensor(&[3, 4], 1);
    let planned = plan_all(&program, &[Some(&input), Some(&input)]).unwrap();
    assert_eq!(planned, None);
}

#[test]
fn plans_softmax() {
    let plan_of =
        |axis: &[u32], inputs: &[&[i64]]| plan(shape_rule::SOFTMAX, [1, 64], axis, inputs).unwrap();
    let dims: &[i64] = &[3, 5, 7];
    let expected = |uniform: [u32; 3]| {
        Some(Plan {
            dims: dims.to_vec(),
            uniform: [&uniform[..], &[0]].concat(),
            workgroups: [1, 1, 1],
        })
    };
    assert_eq!(plan_of(&[0], &[dims]), expected([35, 3, 35]));
    assert_eq!(plan_of(&[1], &[dims]), expected([21, 5, 7]));
    assert_eq!(plan_of(&[2], &[dims]), expected([15, 7, 1]));
    let long: &[i64] = &[100, 2];
    assert_eq!(plan_of(&[1], &[long]).unwrap().workgroups, [2, 1, 1]);
    // No such axis, nothing to do, and the wrong counts of parameters and
    // inputs.
    assert_eq!(plan_of(&[3], &[dims]), None);
    assert_eq!(plan_of(&[0], &[&[3, 0]]), None);
    assert_eq!(plan_of(&[], &[dims]), None);
    assert_eq!(plan_of(&[0], &[dims, dims]), None);
}

#[test]
fn plans_quantized_products() {
    // K = 64 in blocks of 16, N = 40: the zero points take 2 bytes a column.
    let a: &[i64] = &[2, 9, 64];
    let weights: &[i64] = &[40, 4, 8];
    let scales: &[i64] = &[160];
    let zeros: &[i64] = &[80];
    let plan_of = |parameters: &[u32], inputs: &[&[i64]]| {
        plan(shape_rule::QUANTIZED_PRODUCT, [8, 32], parameters, inputs).unwrap()
    };
    let expected = Some(Plan {
        dims: vec![2, 9, 40],
        uniform: vec![18, 64, 40, 4, 2, 2, 0, 0],
        workgroups: [2, 3, 1],
    });
    let parameters = [64, 40, 16];
    assert_eq!(plan_of(&parameters, &[a, weights, scales, zeros]), expected);
    assert_eq!(plan_of(&parameters, &[a, weights, scales]), expected);
    // Operands that disagree with the parameters or each other.
    for inputs in [
        [&[2, 9, 32][..], weights, scales, zeros],
        [a, &[40, 4, 16], scales, zeros],
        [a, weights, &[159], zeros],
        [a, weights, scales, &[160]],
        [&[0, 64], weights, scales, zeros],
    ] {
        assert_eq!(plan_of(&parameters, &inputs), None, "{inputs:?}");
    }
    // Blocks too small, not a power of two, or not dividing K.
    for parameters in [[64, 40, 8], [64, 40, 48], [72, 40, 16], [64, 40, 0]] {
        assert_eq!(plan_of(&parameters, &[a, weights, scales]), None);
    }
    assert_eq!(plan_of(&[64, 40], &[a, weights, scales]), None);
    assert_eq!(plan_of(&parameters, &[a, weights]), None);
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
    // Batches, and one matrix shared by all of them on either side.
    let batched = |a: &[i64], b: &[i64], rt: &mut Runtime| {
        assert_agrees(rt, &tensor(a, 7), &tensor(b, 8));
    };
    batched(&[1, 16, 25, 64], &[1, 16, 64, 25], &mut rt);
    batched(&[2, 3, 9, 5], &[2, 3, 5, 33], &mut rt);
    batched(&[3, 9, 5], &[1, 5, 7], &mut rt);
    batched(&[9, 5], &[3, 5, 7], &mut rt);
}

#[test]
#[ignore = "needs a GPU"]
fn declines_what_the_shader_does_not_cover() {
    let mut rt = Runtime::default();
    for (a, b) in [(&[3, 2, 4][..], &[2, 4, 3][..]), (&[2, 3], &[4, 3])] {
        assert_eq!(product(&mut rt, &tensor(a, 1), &tensor(b, 2)), None);
    }
    let mut integers = tensor(&[2, 3], 1);
    integers.dtype = dtype::I32;
    assert_eq!(product(&mut rt, &integers, &tensor(&[3, 2], 2)), None);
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
        let data = bytes_of(&values(20, seed));
        let view = TensorView::new(Dtype::F32, vec![4, 5], &data).unwrap();
        safetensors::serialize_to_file([("w", view)], None, &path).unwrap();
        rt.load_weights(&path).unwrap();
        let weight = rt.weight(&name, "w").unwrap();
        assert_agrees(&mut rt, &a, &weight);
        // Once more, from the GPU's copy.
        assert_agrees(&mut rt, &a, &weight);
        assert_eq!(lock(&rt.accelerator).weights.len(), 1);
    }
    std::fs::remove_file(path).unwrap();
}
