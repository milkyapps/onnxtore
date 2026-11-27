//! Matrix products, convolutions, normalization, the Fourier transform and the
//! quantized operators.

use crate::data::long;
use crate::scenario::{Op, Scenarios, Work};

pub fn register(list: &mut Scenarios) {
    matmul(list);
    matmul_nbits(list);
    gather_block_quantized(list);
    conv(list);
    conv_transpose(list);
    layer_norm(list);
    stft(list);
}

fn matmul(list: &mut Scenarios) {
    // The operands, and the multiply-accumulates of their product.
    let products: [(&str, &'static [i64], &'static [i64], u64); 6] = [
        (
            "decode scores 1x16x1x128 x 1x16x128x257",
            &[1, 16, 1, 128],
            &[1, 16, 128, 257],
            16 * 128 * 257,
        ),
        (
            "decode values 1x16x1x257 x 1x16x257x128",
            &[1, 16, 1, 257],
            &[1, 16, 257, 128],
            16 * 257 * 128,
        ),
        (
            "prefill scores 1x16x128x128 x 1x16x128x128",
            &[1, 16, 128, 128],
            &[1, 16, 128, 128],
            16 * 128 * 128 * 128,
        ),
        (
            "decoder attention 1x8x25x64 x 1x8x64x25",
            &[1, 8, 25, 64],
            &[1, 8, 64, 25],
            8 * 25 * 64 * 25,
        ),
        (
            "decoder linear 1x25x512 x 512x1024",
            &[1, 25, 512],
            &[512, 1024],
            25 * 512 * 1024,
        ),
        (
            "encoder codebook search 1x13x258 x 1x258x2048",
            &[1, 13, 258],
            &[1, 258, 2048],
            13 * 258 * 2048,
        ),
    ];
    for (name, a, b, macs) in products {
        list.add(Op::Matmul, name, Work::Macs(macs), move |g| {
            vec![g.floats(a), g.floats(b)]
        });
    }
}

/// The talker's linear layers: 4 bit weights in blocks of 32.
fn matmul_nbits(list: &mut Scenarios) {
    const BLOCK: i64 = 32;
    const BITS: i64 = 4;
    let layers = [
        ("attention query", 1024, 2048),
        ("attention key", 1024, 1024),
        ("attention output", 2048, 1024),
        ("mlp up", 1024, 3072),
        ("mlp down", 3072, 1024),
    ];
    for (phase, rows) in [("decode", 1), ("prefill", 128)] {
        for (layer, k, n) in layers {
            let name = format!("{phase} {layer} 1x{rows}x{k} to {n}");
            let work = Work::Macs((rows * k * n) as u64);
            let op = Op::MatmulNbits {
                k,
                n,
                bits: BITS,
                block: BLOCK,
            };
            list.add(op, name, work, move |g| {
                let blocks = k / BLOCK;
                vec![
                    g.floats(&[1, rows, k]),
                    g.bytes(&[n, blocks, BLOCK * BITS / 8]),
                    g.uniform(&[n * blocks], 1e-3, 0.1),
                    g.bytes(&[n * blocks * BITS / 8]),
                ]
            });
        }
    }
}

/// The embedding tables: 4 bit rows in blocks of 32.
fn gather_block_quantized(list: &mut Scenarios) {
    const BLOCK: i64 = 32;
    // The table's rows, the values in each, and the ids looked up.
    let lookups = [
        ("decode code embedding", 2048, 1024, 1),
        ("prefill codec embedding", 3072, 1024, 128),
        ("text embedding, 16 tokens", 151_936, 2048, 16),
    ];
    for (name, rows, values, ids) in lookups {
        let work = Work::Elements((ids * values) as u64);
        let op = Op::GatherBlockQuantized {
            bits: 4,
            block: BLOCK,
        };
        list.add(op, name, work, move |g| {
            let blocks = values / BLOCK;
            vec![
                g.bytes(&[rows, values / 2]),
                g.indices(&[1, ids], rows as u64),
                g.uniform(&[rows, blocks], 1e-3, 0.1),
                g.bytes(&[rows, blocks / 2]),
            ]
        });
    }
}

/// The audio models' convolutions, all one dimensional.
fn conv(list: &mut Scenarios) {
    // name, [channels, length, filters], [kernel, stride, pad before, dilation]
    let convolutions: [(&str, [i64; 3], [i64; 4]); 9] = [
        ("speaker first 128->512 k5", [128, 285, 512], [5, 1, 0, 1]),
        ("speaker dilated 64->64 k3 d4", [64, 289, 64], [3, 1, 0, 4]),
        (
            "speaker pointwise 512->512 k1",
            [512, 281, 512],
            [1, 1, 0, 1],
        ),
        (
            "speaker squeeze 512->128 k1, 1 frame",
            [512, 1, 128],
            [1, 1, 0, 1],
        ),
        ("encoder first 1->64 k7", [1, 24000, 64], [7, 1, 6, 1]),
        (
            "encoder downsample 64->128 k8 s4",
            [64, 24000, 128],
            [8, 4, 4, 1],
        ),
        (
            "encoder downsample 512->1024 k16 s8",
            [512, 200, 1024],
            [16, 8, 8, 1],
        ),
        (
            "decoder pointwise 768->768 k1",
            [768, 800, 768],
            [1, 1, 0, 1],
        ),
        ("decoder pointwise 96->96 k1", [96, 48000, 96], [1, 1, 0, 1]),
    ];
    for (name, [channels, length, filters], [kernel, stride, pad, dilation]) in convolutions {
        let out = (length + pad - dilation * (kernel - 1) - 1) / stride + 1;
        let macs = filters * channels * kernel * out;
        let op = Op::Conv {
            stride,
            pads: [pad, 0],
            dilation,
        };
        list.add(op, name, Work::Macs(macs as u64), move |g| {
            vec![
                g.floats(&[1, channels, length]),
                g.uniform(&[filters, channels, kernel], -0.1, 0.1),
                g.uniform(&[filters], -0.1, 0.1),
            ]
        });
    }
}

/// The audio decoder's upsampling layers.
fn conv_transpose(list: &mut Scenarios) {
    // Channels in and out, input length, kernel and stride.
    let layers: [[i64; 5]; 6] = [
        [1024, 1024, 25, 2, 2],
        [1024, 1024, 50, 2, 2],
        [1536, 768, 100, 16, 8],
        [768, 384, 800, 10, 5],
        [384, 192, 4000, 8, 4],
        [192, 96, 16000, 6, 3],
    ];
    for [channels, filters, length, kernel, stride] in layers {
        let name = format!("decoder {channels}->{filters} x{length} k{kernel} s{stride}");
        let macs = channels * filters * kernel * length;
        let op = Op::ConvTranspose { stride };
        list.add(op, name, Work::Macs(macs as u64), move |g| {
            vec![
                g.floats(&[1, channels, length]),
                g.uniform(&[channels, filters, kernel], -0.1, 0.1),
                g.uniform(&[filters], -0.1, 0.1),
            ]
        });
    }
}

fn layer_norm(list: &mut Scenarios) {
    for (name, frames, width) in [
        ("decoder transformer 1x25x512", 25, 512),
        ("decoder upsample 1x100x1024", 100, 1024),
    ] {
        let dims = [1, frames, width];
        let op = Op::LayerNorm { epsilon: 1e-5 };
        list.add(op, name, Work::of(&dims), move |g| {
            vec![g.floats(&dims), g.floats(&[width]), g.floats(&[width])]
        });
    }
}

/// The speaker encoder's spectrogram: 1024 sample frames, 256 apart.
fn stft(list: &mut Scenarios) {
    const SIZE: i64 = 1024;
    const STEP: i64 = 256;
    for (name, seconds) in [("speaker 3 s of audio", 3), ("speaker 10 s of audio", 10)] {
        // At 24 kHz, padded by 384 at both ends.
        let length = seconds * 24_000 + 768;
        let frames = (length - SIZE) / STEP + 1;
        // Throughput counts the samples transformed.
        let work = Work::Elements((frames * SIZE) as u64);
        let op = Op::Stft {
            step: STEP as usize,
            size: SIZE as usize,
        };
        list.add(op, name, work, move |g| {
            // `signal`, `frame_step`, `window`, `frame_length`.
            vec![
                g.uniform(&[1, length, 1], -1.0, 1.0),
                long(STEP),
                g.uniform(&[SIZE], 0.0, 1.0),
                long(SIZE),
            ]
        });
    }
}
