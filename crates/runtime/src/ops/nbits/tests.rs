use super::*;

/// Which zero points a case has.
#[derive(Clone, Copy, Debug)]
enum Kind {
    Same,
    Floats,
    Packed,
}

/// Random bytes, from a seed.
fn bytes(count: usize, seed: u64) -> Vec<u8> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as u8
        })
        .collect()
}

fn floats(values: impl Iterator<Item = f32>) -> Vec<u8> {
    values.flat_map(f32::to_le_bytes).collect()
}

/// A few rows, those unpacked, and either side of where one becomes the other,
/// against the sums in `f64` of weights unpacked one by one, whole and split.
#[test]
fn multiplies_as_the_definition() {
    let sizes: [[usize; 3]; 8] = [
        // Rows of the weights, columns, and block.
        [32, 1, 32],
        [64, 3, 32],
        [96, 4, 32],
        [100, 5, 32],
        [33, 13, 32],
        [256, 103, 64],
        [200, 98, 128],
        [1024, 301, 32],
    ];
    let mut seed = 1;
    for [inner, wide, block] in sizes {
        let blocks = inner.div_ceil(block);
        for kind in [Kind::Same, Kind::Floats, Kind::Packed] {
            seed += 1;
            let values = bytes(wide * blocks * block / 2, seed);
            let scales = floats((0..wide * blocks).map(|i| 0.01 + (i % 7) as f32 * 0.003));
            let given = floats((0..wide * blocks).map(|i| (i % 11) as f32 * 0.7));
            let packed = bytes(wide * blocks.div_ceil(2), seed + 100);
            let zeros = match kind {
                Kind::Same => Zeros::Same(8.0),
                Kind::Floats => Zeros::Floats(&given),
                Kind::Packed => Zeros::Packed(&packed),
            };
            let weights = Weights {
                rows: inner,
                columns: wide,
                block,
                values: &values,
                scales: &scales,
                zeros,
            };
            // The matrix, as the format says.
            let weight = |row: usize, column: usize| {
                let at = column * blocks + row / block;
                let nibble =
                    |bytes: &[u8], at: usize| f64::from(bytes[at / 2] >> (4 * (at % 2)) & 15);
                let zero = match kind {
                    Kind::Same => 8.0,
                    Kind::Floats => f64::from(float(&given, at)),
                    Kind::Packed => {
                        let first = column * blocks.div_ceil(2);
                        nibble(&packed[first..], row / block)
                    }
                };
                let value = nibble(&values, at * block + row % block);
                (value - zero) * f64::from(float(&scales, at))
            };
            for rows in [1, 2, 3, UNPACKED_FROM - 1, UNPACKED_FROM, 60] {
                let a: Vec<f32> = (0..rows * inner).map(|i| (i as f32 * 0.7).sin()).collect();
                let whole = multiply(&a, rows, &weights);
                let mut expected = vec![0.0f64; rows * wide];
                let mut largest = 0.0f64;
                for row in 0..rows {
                    for column in 0..wide {
                        let terms =
                            (0..inner).map(|k| f64::from(a[row * inner + k]) * weight(k, column));
                        let value: f64 = terms.sum();
                        expected[row * wide + column] = value;
                        largest = largest.max(value.abs());
                    }
                }
                for (at, (&found, &expected)) in whole.iter().zip(&expected).enumerate() {
                    assert!(
                        (f64::from(found) - expected).abs() <= 1e-5 * largest,
                        "{rows} x {inner} x {wide}, {kind:?}, at {at}: {found} for {expected}"
                    );
                }
                pool::split_next(1);
                let split = multiply(&a, rows, &weights);
                pool::split_next(0);
                let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(
                    bits(&split),
                    bits(&whole),
                    "{rows} x {inner} x {wide}, {kind:?}"
                );
            }
        }
    }
}
