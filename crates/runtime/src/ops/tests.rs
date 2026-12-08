use std::sync::Mutex;

use super::*;
use crate::pool;

fn tensor(dtype: i32, dims: &[i64], data: Vec<u8>) -> Tensor {
    Tensor {
        dtype,
        dims: dims.to_vec(),
        data: Arc::new(data),
    }
}

fn ints(dims: &[i64], values: &[i64]) -> Tensor {
    let data = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    tensor(dtype::I64, dims, data)
}

/// `update_slice` of random tensors of up to four dimensions, against writing
/// each element of the update at its own position.
#[test]
fn update_slice_writes_each_element_where_it_starts() {
    let mut state = 1u64;
    let mut below = move |limit: i64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as i64 % limit
    };
    let (mut written, mut empty) = (0, 0);
    for case in 0..2000 {
        let rank = below(5) as usize;
        let dims: Vec<i64> = (0..rank).map(|_| 1 + below(5)).collect();
        // From nothing up to all of a dimension.
        let part: Vec<i64> = dims.iter().map(|&d| below(d + 1)).collect();
        let starts: Vec<i64> = dims
            .iter()
            .zip(&part)
            .map(|(&d, &p)| below(d - p + 1))
            .collect();
        let count = |dims: &[i64]| dims.iter().product::<i64>();
        let of: Vec<i64> = (0..count(&dims)).collect();
        let new: Vec<i64> = (0..count(&part)).map(|i| -1 - i).collect();

        let mut expected = of.clone();
        for (number, &value) in new.iter().enumerate() {
            let (mut rest, mut at, mut step) = (number as i64, 0, 1);
            for d in (0..rank).rev() {
                at += (starts[d] + rest % part[d]) * step;
                rest /= part[d];
                step *= dims[d];
            }
            expected[at as usize] = value;
        }
        written += new.len();
        empty += usize::from(new.is_empty());

        let what = format!("case {case}: {part:?} into {dims:?} from {starts:?}");
        let axes = [rank as i64];
        let from = ints(&axes, &starts);
        // Elements of eight bytes, and of four.
        let result = update_slice(&ints(&dims, &of), &ints(&part, &new), &from).unwrap();
        assert_eq!(result.dims, dims, "{what}");
        assert_eq!(integers(&result).unwrap(), expected, "{what}");
        let floats = |values: &[i64]| -> Vec<f32> { values.iter().map(|&v| v as f32).collect() };
        let result = update_slice(
            &floats_tensor(&dims, &floats(&of)),
            &floats_tensor(&part, &floats(&new)),
            &from,
        )
        .unwrap();
        let (words, _) = result.data.as_chunks();
        let found: Vec<f32> = words.iter().map(|w| f32::from_le_bytes(*w)).collect();
        assert_eq!(found, floats(&expected), "{what}");
    }
    // The cases cover both writing and writing nothing.
    assert!(written > 2000 && empty > 100, "{written} {empty}");
}

#[test]
fn update_slice_refuses_what_does_not_fit() {
    let into = ints(&[2, 3], &[0; 6]);
    let one = ints(&[1, 2], &[7, 8]);
    let from = |starts: &[i64]| ints(&[starts.len() as i64], starts);
    assert!(update_slice(&into, &one, &from(&[1, 1])).is_ok());
    // Past an end, before a start, and starts too few or too many.
    for starts in [
        &[2, 0][..],
        &[0, 2],
        &[-1, 0],
        &[0, i64::MAX],
        &[0],
        &[0, 0, 0],
    ] {
        assert!(
            update_slice(&into, &one, &from(starts)).is_err(),
            "{starts:?}"
        );
    }
    // Larger than what it goes into, another rank, another element type, and
    // starts that are not integers.
    let zero = from(&[0, 0]);
    assert!(update_slice(&into, &ints(&[3, 1], &[0; 3]), &zero).is_err());
    assert!(update_slice(&into, &ints(&[2], &[1, 2]), &zero).is_err());
    assert!(update_slice(&into, &floats_tensor(&[1, 2], &[1.0, 2.0]), &zero).is_err());
    assert!(update_slice(&into, &one, &floats_tensor(&[2], &[0.0, 0.0])).is_err());
}

fn floats_tensor(dims: &[i64], values: &[f32]) -> Tensor {
    let data = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    tensor(dtype::F32, dims, data)
}

fn read_floats(tensor: &Tensor) -> Vec<f32> {
    tensor
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

#[test]
fn shape_slices_and_clamps() {
    let input = tensor(dtype::U8, &[2, 3, 4], vec![0; 24]);
    let take = |start, end| integers(&shape(&input, start, end).unwrap()).unwrap();
    assert_eq!(take(0, i64::MAX), [2, 3, 4]);
    assert_eq!(take(-2, i64::MAX), [3, 4]);
    assert_eq!(take(-9, 1), [2]);
    assert!(take(2, 1).is_empty());
}

#[test]
fn unsqueeze_inserts_dimensions() {
    let input = tensor(dtype::U8, &[2, 3], (0..6).collect());
    let out = unsqueeze_dims(&input, &ints(&[2], &[0, -1])).unwrap();
    assert_eq!(out.dims, [1, 2, 3, 1]);
    assert!(Arc::ptr_eq(&out.data, &input.data));
    assert!(unsqueeze_dims(&input, &ints(&[2], &[0, -4])).is_err());
    assert!(unsqueeze_dims(&input, &ints(&[1], &[3])).is_err());
}

#[test]
fn take_gathers_along_an_axis() {
    let input = tensor(dtype::U8, &[2, 3], (0..6).collect());
    let out = take(&input, &ints(&[2], &[2, -3]), 1).unwrap();
    assert_eq!(out.dims, [2, 2]);
    assert_eq!(*out.data, [2, 0, 5, 3]);
    // A scalar index removes the axis.
    let out = take(&input, &ints(&[], &[1]), 0).unwrap();
    assert_eq!(
        (out.dims.as_slice(), out.data.as_slice()),
        (&[3i64][..], &[3, 4, 5][..])
    );
    assert!(take(&input, &ints(&[1], &[3]), 1).is_err());
}

#[test]
fn gathers_and_dequantizes() {
    let how = Quantization {
        bits: 4,
        block_size: 16,
        gather_axis: 0,
        quantize_axis: 1,
    };
    // Two rows of 32 values (two blocks each). Row 1 packs 1, 2 in each byte.
    let mut bytes = vec![0x00; 16];
    bytes.extend([0x21; 16]);
    let data = tensor(dtype::U8, &[2, 16], bytes);
    let scales = floats_tensor(&[2, 2], &[1.0, 1.0, 10.0, 100.0]);
    // One byte per row holds both blocks' zero points: row 1 has 0 then 1.
    let zeros = tensor(dtype::U8, &[2, 1], vec![0x00, 0x10]);
    let indices = ints(&[2], &[1, 7]);
    let out = gather_block_quantized(&data, &indices, &scales, Some(&zeros), how).unwrap();
    assert_eq!(out.dims, [2, 32]);
    let values = read_floats(&out);
    assert_eq!(values[..2], [10.0, 20.0]);
    assert_eq!(values[16..18], [0.0, 100.0]);
    // Index 7 is out of range.
    assert_eq!(values[32..], [0.0; 32]);
    // Without zero points they are half the range.
    let out = gather_block_quantized(&data, &ints(&[1], &[0]), &scales, None, how).unwrap();
    assert_eq!(read_floats(&out), [-8.0; 32]);
    let wrong = floats_tensor(&[2, 3], &[0.0; 6]);
    assert!(gather_block_quantized(&data, &indices, &wrong, None, how).is_err());
}

#[test]
fn add_broadcasts() {
    let a = floats_tensor(&[2, 1], &[10.0, 20.0]);
    let b = floats_tensor(&[3], &[1.0, 2.0, 3.0]);
    let out = add(&a, &b).unwrap();
    assert_eq!(out.dims, [2, 3]);
    assert_eq!(read_floats(&out), [11.0, 12.0, 13.0, 21.0, 22.0, 23.0]);
    assert!(add(&b, &floats_tensor(&[2], &[0.0; 2])).is_err());
    assert!(add(&b, &ints(&[3], &[1, 2, 3])).is_err());
}

#[test]
fn squeeze_removes_dimensions_of_size_one() {
    let input = tensor(dtype::U8, &[1, 2, 1], vec![3, 4]);
    assert_eq!(squeeze_dims(&input, None).unwrap().dims, [2]);
    let out = squeeze_dims(&input, Some(&ints(&[1], &[-1]))).unwrap();
    assert_eq!(out.dims, [1, 2]);
    assert!(squeeze_dims(&input, Some(&ints(&[1], &[1]))).is_err());
}

#[test]
fn slice_steps_and_clamps() {
    let input = tensor(dtype::U8, &[2, 4], (0..8).collect());
    let one = |v: i64| ints(&[1], &[v]);
    let out = slice(
        &input,
        &one(1),
        &one(i64::MAX),
        Some(&one(1)),
        Some(&one(2)),
    )
    .unwrap();
    assert_eq!(
        (out.dims.as_slice(), out.data.as_slice()),
        (&[2i64, 2][..], &[1, 3, 5, 7][..])
    );
    // Backwards over the whole axis.
    let out = slice(
        &input,
        &one(-1),
        &one(i64::MIN),
        Some(&one(-1)),
        Some(&one(-1)),
    )
    .unwrap();
    assert_eq!(*out.data, [3, 2, 1, 0, 7, 6, 5, 4]);
    // Without axes, the leading ones; an empty range.
    let out = slice(&input, &one(5), &one(9), None, None).unwrap();
    assert_eq!(out.dims, [0, 4]);
    assert!(slice(&input, &one(0), &one(1), None, Some(&one(0))).is_err());
}

/// `permute` of random tensors, in every element size, against placing each
/// element where the order says.
#[test]
fn permute_places_each_element_where_the_order_says() {
    let mut state = 7u64;
    let mut below = move |limit: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize % limit
    };
    let mut transposed = 0;
    for case in 0..600 {
        let rank = 2 + below(3);
        // Past the sides of a tile, in some cases.
        let side = if case % 3 == 0 { 40 } else { 6 };
        let dims: Vec<i64> = (0..rank).map(|_| 1 + below(side) as i64).collect();
        let mut order: Vec<usize> = (0..rank).collect();
        for at in (1..rank).rev() {
            order.swap(at, below(at + 1));
        }
        let kind = [dtype::U8, dtype::F16, dtype::F32, dtype::I64][case % 4];
        let size = element_size(kind).unwrap();
        let count = dims.iter().product::<i64>() as usize;
        let data: Vec<u8> = (0..count * size)
            .map(|i| (i / size * 7 + i % size) as u8)
            .collect();
        let input = Tensor {
            dtype: kind,
            dims: dims.clone(),
            data: Arc::new(data.clone()),
        };
        let order_ints: Vec<i64> = order.iter().map(|&d| d as i64).collect();
        let out = permute(&input, &order_ints).unwrap();
        let steps: Vec<usize> = (0..rank)
            .map(|d| dims[d + 1..].iter().product::<i64>() as usize)
            .collect();
        let new_dims: Vec<usize> = order.iter().map(|&d| dims[d] as usize).collect();
        assert_eq!(
            out.dims,
            new_dims.iter().map(|&d| d as i64).collect::<Vec<_>>()
        );
        for position in 0..count {
            let mut rest = position;
            let mut from = 0;
            for d in (0..rank).rev() {
                from += rest % new_dims[d] * steps[order[d]];
                rest /= new_dims[d];
            }
            assert_eq!(
                out.data[position * size..][..size],
                data[from * size..][..size],
                "{dims:?} by {order:?}, element {position}"
            );
        }
        transposed += usize::from(order[rank - 2] == rank - 1 && dims[rank - 1] > 1);
    }
    // Enough of them move the last dimension, which the tiles do.
    assert!(transposed > 40, "{transposed}");
}

/// Convolutions let split into as many parts as there are threads, against
/// themselves whole.
#[test]
fn splitting_convolutions_changes_no_bit() {
    // Values whose sums depend on the order they are taken in.
    let values = |dims: &[i64], seed: f32| {
        let count = dims.iter().product::<i64>();
        let values: Vec<f32> = (0..count).map(|i| (i as f32 * 0.7 + seed).sin()).collect();
        floats_tensor(dims, &values)
    };
    let split = |make: &dyn Fn() -> Tensor| {
        let whole = make();
        pool::split_next(1);
        let split = make();
        pool::split_next(0);
        assert_eq!(split.dims, whole.dims);
        assert!(split.data == whole.data, "{:?}", whole.dims);
    };
    // Groups, channels of each in and out, then the spatial sizes, of the input
    // and the kernel, and the stride and the padding of each.
    type Case<'a> = ([i64; 3], &'a [i64], &'a [i64], i64, i64);
    let cases: [Case; 11] = [
        // Few channels out, one more than the parts hold, and many.
        ([1, 3, 1], &[300], &[3], 1, 1),
        ([1, 3, 25], &[300], &[3], 1, 1),
        ([1, 5, 49], &[200], &[7], 1, 0),
        ([1, 8, 130], &[90], &[3], 2, 1),
        // A kernel of one element, which reads the input as it is.
        ([1, 16, 97], &[333], &[1], 1, 0),
        // Depthwise, and groups of several channels.
        ([64, 1, 1], &[200], &[7], 1, 3),
        ([4, 3, 50], &[100], &[3], 1, 1),
        ([2, 6, 60], &[50], &[5], 3, 2),
        // Longer than a block of positions.
        ([1, 64, 53], &[9000], &[3], 1, 1),
        // Two spatial dimensions.
        ([1, 3, 55], &[40, 30], &[3, 3], 1, 1),
        ([3, 2, 20], &[20, 20], &[3, 3], 2, 0),
    ];
    for ([group, inputs, outputs], sizes, kernel, stride, pad) in cases {
        for batch in [1, 3] {
            let rank = sizes.len();
            let input = values(&[&[batch, group * inputs], sizes].concat(), 1.0);
            let strides = vec![stride; rank];
            let pads = vec![pad; 2 * rank];
            let dilations = vec![1; rank];
            let geometry = Geometry {
                strides: &strides,
                pads: &pads,
                dilations: &dilations,
                group,
            };
            let weight = values(&[&[group * outputs, inputs], kernel].concat(), 2.0);
            let bias = values(&[group * outputs], 3.0);
            split(&|| conv(&input, &weight, Some(&bias), geometry).unwrap());
            // A transposed one holds its weights by channel of the input.
            let weight = values(&[&[group * inputs, outputs], kernel].concat(), 4.0);
            let output_padding = vec![stride - 1; rank];
            split(&|| {
                conv_transpose(&input, &weight, Some(&bias), geometry, &output_padding).unwrap()
            });
        }
    }
}

/// Blocks of 32, which AArch64 multiplies without keeping them unpacked, with a
/// few rows and with many.
#[test]
fn multiplies_by_quantized_weights_in_longer_blocks() {
    // One output: weights 1, 2, then 1, 2 ... over K = 32, scale 0.5.
    let how = NBits {
        k: 32,
        n: 1,
        bits: 4,
        block_size: 32,
    };
    let b = tensor(dtype::U8, &[1, 1, 16], vec![0x21; 16]);
    let scales = floats_tensor(&[1], &[0.5]);
    let packed = tensor(dtype::U8, &[1, 1], vec![2]);
    let given = floats_tensor(&[1], &[1.0]);
    let bias = floats_tensor(&[1], &[100.0]);
    for rows in [1, 3, 20] {
        let a = floats_tensor(&[rows, 32], &vec![1.0; rows as usize * 32]);
        let found = |zeros: Option<&Tensor>, bias: Option<&Tensor>| {
            let cache = Mutex::new(Dequantized::default());
            let out = matmul_nbits(&a, &b, &scales, zeros, bias, how, Some(&cache)).unwrap();
            assert_eq!(out.dims, [rows, 1]);
            let kept = cache.lock().unwrap().len();
            assert_eq!(kept, usize::from(!cfg!(target_arch = "aarch64")));
            read_floats(&out)
        };
        let each = |value: f32| vec![value; rows as usize];
        // The weights add up to 48, and the default zero point is 8.
        assert_eq!(found(None, None), each(-104.0));
        assert_eq!(found(Some(&packed), Some(&bias)), each(92.0));
        assert_eq!(found(Some(&given), None), each(8.0));
    }
}

#[test]
fn multiplies_by_quantized_weights() {
    // One output: weights 1, 2, then 1, 2 ... over K = 16, zero point 0,
    // scale 0.5.
    let how = NBits {
        k: 16,
        n: 1,
        bits: 4,
        block_size: 16,
    };
    let a = floats_tensor(&[2, 1, 16], &[1.0; 32]);
    let b = tensor(dtype::U8, &[1, 1, 8], vec![0x21; 8]);
    let scales = floats_tensor(&[1], &[0.5]);
    let zeros = tensor(dtype::U8, &[1, 1], vec![0]);
    let bias = floats_tensor(&[1], &[100.0]);
    let out = matmul_nbits(&a, &b, &scales, Some(&zeros), Some(&bias), how, None).unwrap();
    assert_eq!(out.dims, [2, 1, 1]);
    assert_eq!(read_floats(&out), [112.0, 112.0]);
    // The default zero point of 4 bit weights is 8.
    let out = matmul_nbits(&a, &b, &scales, None, None, how, None).unwrap();
    assert_eq!(read_floats(&out), [-52.0, -52.0]);
    // The same with the weights kept from one call to the next.
    let cache = Mutex::new(Dequantized::default());
    for _ in 0..2 {
        let out = matmul_nbits(&a, &b, &scales, None, None, how, Some(&cache)).unwrap();
        assert_eq!(read_floats(&out), [-52.0, -52.0]);
    }
    assert_eq!(cache.lock().unwrap().len(), 1);
    let short = floats_tensor(&[15], &[0.0; 15]);
    assert!(matmul_nbits(&short, &b, &scales, None, None, how, None).is_err());
}

#[test]
fn multiplies_and_divides() {
    let a = ints(&[3], &[7, -7, 8]);
    let b = ints(&[1], &[2]);
    assert_eq!(integers(&mul(&a, &b).unwrap()).unwrap(), [14, -14, 16]);
    assert_eq!(integers(&div(&a, &b).unwrap()).unwrap(), [3, -3, 4]);
    assert!(div(&a, &ints(&[1], &[0])).is_err());
    let out = div(&floats_tensor(&[1], &[1.0]), &floats_tensor(&[1], &[0.0])).unwrap();
    assert_eq!(read_floats(&out), [f32::INFINITY]);
}

#[test]
fn sigmoid_of_zero_is_a_half() {
    let out = sigmoid(&floats_tensor(&[3], &[0.0, 100.0, -200.0])).unwrap();
    assert_eq!(read_floats(&out), [0.5, 1.0, 0.0]);
    assert!(sigmoid(&ints(&[1], &[0])).is_err());
}

#[test]
fn cat_joins_along_an_axis() {
    let a = tensor(dtype::U8, &[2, 1], vec![1, 3]);
    let b = tensor(dtype::U8, &[2, 2], vec![10, 11, 30, 31]);
    let out = cat(&[&a, &b], -1).unwrap();
    assert_eq!(out.dims, [2, 3]);
    assert_eq!(*out.data, [1, 10, 11, 3, 30, 31]);
    assert!(cat(&[&a, &b], 0).is_err());
    assert!(cat(&[], 0).is_err());
}

#[test]
fn range_excludes_the_limit() {
    let make = |a, b, c| range(&ints(&[], &[a]), &ints(&[], &[b]), &ints(&[], &[c]));
    let values = |a, b, c| integers(&make(a, b, c).unwrap()).unwrap();
    assert_eq!(values(0, 5, 2), [0, 2, 4]);
    assert_eq!(values(5, 0, -2), [5, 3, 1]);
    assert_eq!(values(0, 4, 2), [0, 2]);
    assert!(values(3, 0, 1).is_empty());
    assert!(make(0, 1, 0).is_err());
    assert!(make(i64::MIN, i64::MAX, 1).is_err());
}

#[test]
fn casts_between_types() {
    let input = floats_tensor(&[4], &[-2.7, 0.0, 1.9, f32::NAN]);
    let ints_out = cast(&input, dtype::I64).unwrap();
    assert_eq!(integers(&ints_out).unwrap(), [-2, 0, 1, 0]);
    assert_eq!(*cast(&input, dtype::BOOL).unwrap().data, [1, 0, 1, 1]);
    // Integers drop their high bits.
    let narrow = cast(&ints(&[2], &[257, -1]), dtype::U8).unwrap();
    assert_eq!(*narrow.data, [1, 255]);
}

#[test]
fn clamps_to_optional_bounds() {
    let input = floats_tensor(&[3], &[-5.0, 0.5, 5.0]);
    let (low, high) = (floats_tensor(&[], &[-1.0]), floats_tensor(&[], &[1.0]));
    let out = clamp(&input, Some(&low), Some(&high)).unwrap();
    assert_eq!(read_floats(&out), [-1.0, 0.5, 1.0]);
    let out = clamp(&input, None, Some(&high)).unwrap();
    assert_eq!(read_floats(&out), [-5.0, 0.5, 1.0]);
    assert!(clamp(&input, Some(&ints(&[], &[0])), None).is_err());
}

#[test]
fn pads_in_every_mode() {
    let input = tensor(dtype::U8, &[3], vec![1, 2, 3]);
    let run = |before, after, mode| {
        let pads = ints(&[2], &[before, after]);
        pad(&input, &pads, None, None, mode).unwrap().data.to_vec()
    };
    use crate::pad_mode::{CONSTANT, EDGE, REFLECT, WRAP};
    assert_eq!(run(1, 2, CONSTANT), [0, 1, 2, 3, 0, 0]);
    assert_eq!(run(2, 1, EDGE), [1, 1, 1, 2, 3, 3]);
    assert_eq!(run(3, 3, REFLECT), [2, 3, 2, 1, 2, 3, 2, 1, 2]);
    assert_eq!(run(1, 1, WRAP), [3, 1, 2, 3, 1]);
    assert_eq!(run(-1, 1, CONSTANT), [2, 3, 0]);
}

#[test]
fn convolves_with_padding_on_one_side() {
    let input = floats_tensor(&[1, 1, 3], &[1.0, 2.0, 3.0]);
    let weight = floats_tensor(&[1, 1, 2], &[1.0, 10.0]);
    let bias = floats_tensor(&[1], &[0.5]);
    let geometry = Geometry {
        strides: &[1],
        pads: &[1, 0],
        dilations: &[1],
        group: 1,
    };
    let out = conv(&input, &weight, Some(&bias), geometry).unwrap();
    assert_eq!(out.dims, [1, 1, 3]);
    assert_eq!(read_floats(&out), [10.5, 21.5, 32.5]);
    let too_small = Geometry {
        pads: &[0, 0],
        dilations: &[4],
        ..geometry
    };
    assert!(conv(&input, &weight, None, too_small).is_err());
}

#[test]
fn reshape_infers_and_keeps_dimensions() {
    let input = tensor(dtype::U8, &[2, 3, 4], vec![0; 24]);
    let to = |dims: &[i64]| reshape(&input, &ints(&[dims.len() as i64], dims), false);
    assert_eq!(to(&[0, -1]).unwrap().dims, [2, 12]);
    assert_eq!(to(&[4, 6]).unwrap().dims, [4, 6]);
    assert!(Arc::ptr_eq(&to(&[24]).unwrap().data, &input.data));
    assert!(to(&[5, -1]).is_err());
    assert!(to(&[-1, -1]).is_err());
}

#[test]
fn expand_repeats_and_permute_reorders() {
    let input = tensor(dtype::U8, &[2, 1], vec![1, 2]);
    let out = expand(&input, &ints(&[2], &[1, 3])).unwrap();
    assert_eq!(out.dims, [2, 3]);
    assert_eq!(*out.data, [1, 1, 1, 2, 2, 2]);
    let turned = permute(&out, &[]).unwrap();
    assert_eq!(turned.dims, [3, 2]);
    assert_eq!(*turned.data, [1, 2, 1, 2, 1, 2]);
    assert!(permute(&out, &[0, 0]).is_err());
    assert!(expand(&out, &ints(&[1], &[2])).is_err());
}

#[test]
fn elu_bends_negative_values() {
    let out = elu(&floats_tensor(&[2], &[2.0, -100.0]), 0.5).unwrap();
    assert_eq!(read_floats(&out), [2.0, -0.5]);
}

#[test]
fn stft_of_a_constant_is_all_in_the_first_bin() {
    let signal = floats_tensor(&[1, 6], &[1.0; 6]);
    let step = ints(&[1], &[2]);
    let length = ints(&[], &[4]);
    let out = stft(&signal, &step, None, Some(&length), true).unwrap();
    assert_eq!(out.dims, [1, 2, 3, 2]);
    let frame = [4.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    assert_eq!(read_floats(&out), [frame, frame].concat());
    let long = ints(&[], &[7]);
    assert!(stft(&signal, &step, None, Some(&long), true).is_err());
}

#[test]
fn unary_math() {
    let input = floats_tensor(&[2], &[4.0, -4.0]);
    let run =
        |op: fn(&Tensor) -> std::result::Result<Tensor, String>| read_floats(&op(&input).unwrap());
    assert_eq!(run(neg), [-4.0, 4.0]);
    assert_eq!(run(relu), [4.0, 0.0]);
    assert_eq!(run(recip), [0.25, -0.25]);
    assert_eq!(run(sqrt)[0], 2.0);
    assert!(run(log)[1].is_nan());
    assert_eq!(integers(&neg(&ints(&[1], &[3])).unwrap()).unwrap(), [-3]);
    assert!(sqrt(&ints(&[1], &[3])).is_err());
}

#[test]
fn powers_take_any_exponent_type() {
    let base = floats_tensor(&[2], &[2.0, 3.0]);
    let out = powf(&base, &ints(&[], &[2])).unwrap();
    assert_eq!(read_floats(&out), [4.0, 9.0]);
    let out = powf(&ints(&[1], &[3]), &floats_tensor(&[], &[2.0])).unwrap();
    assert_eq!(integers(&out).unwrap(), [9]);
}

#[test]
fn compares_and_selects() {
    let a = floats_tensor(&[3], &[1.0, 2.0, f32::NAN]);
    let two = floats_tensor(&[], &[2.0]);
    assert_eq!(*lower(&a, &two).unwrap().data, [1, 0, 0]);
    assert_eq!(*lower_equal(&a, &two).unwrap().data, [1, 1, 0]);
    let same = equal(&a, &two).unwrap();
    assert_eq!(*same.data, [0, 1, 0]);
    let both = bool_and(&same, &lower_equal(&a, &two).unwrap()).unwrap();
    assert_eq!(*both.data, [0, 1, 0]);
    let largest = read_floats(&max_pair(&a, &two).unwrap());
    assert_eq!(largest[..2], [2.0, 2.0]);
    assert!(largest[2].is_nan());
    let picked = select(&same, &floats_tensor(&[], &[7.0]), &a).unwrap();
    assert_eq!(read_floats(&picked)[..2], [1.0, 7.0]);
    assert!(select(&a, &a, &a).is_err());
}

#[test]
fn matrix_products_broadcast_and_promote_vectors() {
    let a = floats_tensor(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let b = floats_tensor(&[2, 1, 2, 1], &[1.0, 10.0, 100.0, 1000.0]);
    let out = matmul(&a, &b).unwrap();
    assert_eq!(out.dims, [2, 1, 2, 1]);
    assert_eq!(read_floats(&out), [21.0, 43.0, 2100.0, 4300.0]);
    let v = floats_tensor(&[2], &[1.0, 10.0]);
    assert_eq!(read_floats(&matmul(&v, &a).unwrap()), [31.0, 42.0]);
    let dot = matmul(&v, &v).unwrap();
    assert!(dot.dims.is_empty());
    assert_eq!(read_floats(&dot), [101.0]);
    // No inner terms sum to zero.
    let (left, right) = (floats_tensor(&[1, 0], &[]), floats_tensor(&[0, 2], &[]));
    assert_eq!(read_floats(&matmul(&left, &right).unwrap()), [0.0, 0.0]);
    assert!(matmul(&a, &floats_tensor(&[3], &[0.0; 3])).is_err());
}

#[test]
fn softmax_along_an_axis() {
    let input = floats_tensor(&[2, 2], &[1000.0, 1000.0, 0.0, f32::NEG_INFINITY]);
    let rows = softmax(&input, 1).unwrap();
    assert_eq!(read_floats(&rows), [0.5, 0.5, 1.0, 0.0]);
    let columns = softmax(&input, 0).unwrap();
    assert_eq!(read_floats(&columns), [1.0, 1.0, 0.0, 0.0]);
    assert!(softmax(&input, 2).is_err());
}

#[test]
fn means_over_axes() {
    let input = floats_tensor(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let along = |axis| ints(&[1], &[axis]);
    let rows = mean_dim(&input, Some(&along(-1)), true, false).unwrap();
    assert_eq!(rows.dims, [2, 1]);
    assert_eq!(read_floats(&rows), [2.0, 5.0]);
    let columns = mean_dim(&input, Some(&along(0)), false, false).unwrap();
    assert_eq!(columns.dims, [3]);
    assert_eq!(read_floats(&columns), [2.5, 3.5, 4.5]);
    let all = mean_dim(&input, None, false, false).unwrap();
    assert!(all.dims.is_empty());
    assert_eq!(read_floats(&all), [3.5]);
    assert_eq!(mean_dim(&input, None, true, true).unwrap().dims, [2, 3]);
    let nothing = mean_dim(&floats_tensor(&[0], &[]), None, false, false).unwrap();
    assert!(read_floats(&nothing)[0].is_nan());
}

#[test]
fn fills_a_shape() {
    let out = full(&ints(&[2], &[2, 2]), dtype::U8, &[7]).unwrap();
    assert_eq!(
        (out.dims.as_slice(), out.data.as_slice()),
        (&[2i64, 2][..], &[7; 4][..])
    );
    assert!(full(&ints(&[1], &[-1]), dtype::U8, &[0]).is_err());
    assert!(full(&ints(&[1], &[1]), dtype::F32, &[0]).is_err());
}

#[test]
fn gathers_tuples_of_indices() {
    let input = tensor(dtype::U8, &[2, 2, 2], (0..8).collect());
    let out = gather_nd(&input, &ints(&[2, 2], &[0, 1, -1, 0]), 0).unwrap();
    assert_eq!(out.dims, [2, 2]);
    assert_eq!(*out.data, [2, 3, 4, 5]);
    // One tuple for each of the two batches.
    let out = gather_nd(&input, &ints(&[2, 1], &[1, 0]), 1).unwrap();
    assert_eq!(out.dims, [2, 2]);
    assert_eq!(*out.data, [2, 3, 4, 5]);
    assert!(gather_nd(&input, &ints(&[1, 1], &[2]), 0).is_err());
}

#[test]
fn scatters_updates() {
    let input = tensor(dtype::U8, &[3, 2], vec![0; 6]);
    let updates = tensor(dtype::U8, &[2, 2], vec![1, 2, 3, 4]);
    let indices = ints(&[2, 1], &[2, -3]);
    let out = scatter_nd(&input, &indices, &updates, crate::reduction::NONE).unwrap();
    assert_eq!(*out.data, [3, 4, 0, 0, 1, 2]);
    assert!(scatter_nd(&input, &indices, &updates, crate::reduction::ADD).is_err());
    assert!(scatter_nd(&input, &ints(&[1, 1], &[0]), &updates, 0).is_err());
}

#[test]
fn transposed_convolution_spreads_and_crops() {
    let input = floats_tensor(&[1, 1, 2], &[1.0, 2.0]);
    let weight = floats_tensor(&[1, 1, 3], &[1.0, 10.0, 100.0]);
    let bias = floats_tensor(&[1], &[0.5]);
    let run = |pads: &[i64], extra: i64| {
        let geometry = Geometry {
            strides: &[2],
            pads,
            dilations: &[1],
            group: 1,
        };
        conv_transpose(&input, &weight, Some(&bias), geometry, &[extra])
    };
    let whole = read_floats(&run(&[0, 0], 0).unwrap());
    assert_eq!(whole, [1.5, 10.5, 102.5, 20.5, 200.5]);
    // Cropped on one side, and extended past the end on the other.
    let moved = read_floats(&run(&[2, 0], 1).unwrap());
    assert_eq!(moved, [102.5, 20.5, 200.5, 0.5]);
    assert!(run(&[0, 0], 2).is_err());
    assert!(run(&[3, 2], 0).is_err());
}

#[test]
fn transposed_convolution_accepts_realistic_sizes() {
    let input = floats_tensor(&[1, 64, 1000], &vec![0.0; 64_000]);
    let weight = floats_tensor(&[64, 32, 4], &vec![0.0; 8192]);
    let geometry = Geometry {
        strides: &[2],
        pads: &[0, 0],
        dilations: &[1],
        group: 1,
    };
    let out = conv_transpose(&input, &weight, None, geometry, &[0]).unwrap();
    assert_eq!(out.dims, [1, 32, 2002]);
}

#[test]
fn layer_norm_centers_each_group() {
    let input = floats_tensor(&[2, 2], &[1.0, 3.0, 10.0, 30.0]);
    let scale = floats_tensor(&[2], &[2.0, 2.0]);
    let bias = floats_tensor(&[2], &[1.0, 1.0]);
    let out = layer_norm(&input, &scale, Some(&bias), -1, 0.0).unwrap();
    assert_eq!(read_floats(&out), [-1.0, 3.0, -1.0, 3.0]);
    let wrong = floats_tensor(&[3], &[1.0; 3]);
    assert!(layer_norm(&input, &wrong, None, -1, 1e-5).is_err());
}

#[test]
fn gelu_passes_large_values_and_stops_negative_ones() {
    use crate::gelu::{NONE, TANH};
    let input = floats_tensor(&[3], &[0.0, 20.0, -20.0]);
    for mode in [NONE, TANH] {
        let out = read_floats(&gelu(&input, mode).unwrap());
        assert_eq!(out[..2], [0.0, 20.0]);
        assert!(out[2].abs() < 1e-30);
    }
    assert!(gelu(&input, 9).is_err());
    assert!(gelu(&ints(&[1], &[0]), NONE).is_err());
}

#[test]
fn sums_over_axes() {
    let input = floats_tensor(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let out = sum_dim(&input, Some(&ints(&[1], &[0])), false, false).unwrap();
    assert_eq!(read_floats(&out), [4.0, 6.0]);
    let nothing = sum_dim(&floats_tensor(&[0], &[]), None, false, false).unwrap();
    assert_eq!(read_floats(&nothing), [0.0]);
}

#[test]
fn repeats_and_splits() {
    let input = tensor(dtype::U8, &[2, 2], vec![1, 2, 3, 4]);
    let tiled = repeat(&input, &ints(&[2], &[2, 2])).unwrap();
    assert_eq!(tiled.dims, [4, 4]);
    assert_eq!(
        *tiled.data,
        [1, 2, 1, 2, 3, 4, 3, 4, 1, 2, 1, 2, 3, 4, 3, 4]
    );
    assert!(repeat(&input, &ints(&[1], &[2])).is_err());

    let five = tensor(dtype::U8, &[1, 5], (0..5).collect());
    let parts = split(&five, None, 1, 3).unwrap();
    let data: Vec<&[u8]> = parts.iter().map(|p| p.data.as_slice()).collect();
    assert_eq!(data, [&[0u8, 1][..], &[2, 3], &[4]]);
    let parts = split(&input, Some(&ints(&[2], &[1, 1])), -1, 2).unwrap();
    assert_eq!(*parts[1].data, [2, 4]);
    assert!(split(&five, None, 1, 4).is_err());
}

#[test]
fn argmin_finds_the_first_or_last_smallest() {
    let input = floats_tensor(&[2, 3], &[2.0, 1.0, 1.0, 5.0, 6.0, 4.0]);
    let run = |axis, keep, last| argmin(&input, axis, keep, last).unwrap();
    assert_eq!(integers(&run(1, false, false)).unwrap(), [1, 2]);
    assert_eq!(integers(&run(-1, false, true)).unwrap(), [2, 2]);
    let columns = run(0, true, false);
    assert_eq!(columns.dims, [1, 3]);
    assert_eq!(integers(&columns).unwrap(), [0, 0, 0]);
    assert!(argmin(&floats_tensor(&[0], &[]), 0, false, false).is_err());
}
