//! Element-wise operations, activations and reductions.

use runtime::dtype;

use crate::data::{Data, Gen, float, long, longs, vector};
use crate::scenario::{Op, Scenarios, Work};

type Make = fn(&mut Gen, &[i64]) -> Data;

const FLOATS: Make = |g, dims| g.floats(dims);
const POSITIVE: Make = |g, dims| g.positive(dims);
const LONGS: Make = |g, dims| g.indices(dims, 384);
const BOOLS: Make = |g, dims| g.bools(dims);

fn unary(list: &mut Scenarios, op: Op, name: &str, make: Make, dims: &'static [i64]) {
    list.add(op, name, Work::of(dims), move |g| vec![make(g, dims)]);
}

/// Both operands are made by `make`; `out` is the shape they broadcast to.
fn binary(list: &mut Scenarios, op: Op, name: &str, make: Make, shapes: [&'static [i64]; 3]) {
    let [a, b, out] = shapes;
    list.add(op, name, Work::of(out), move |g| {
        vec![make(g, a), make(g, b)]
    });
}

pub fn register(list: &mut Scenarios) {
    arithmetic(list);
    functions(list);
    comparisons(list);
    casts(list);
    activations(list);
    reductions(list);
}

fn arithmetic(list: &mut Scenarios) {
    let add: [(&str, [&'static [i64]; 3]); 4] = [
        (
            "decode residual 1x1x1024",
            [&[1, 1, 1024], &[1, 1, 1024], &[1, 1, 1024]],
        ),
        (
            "prefill residual 1x128x1024",
            [&[1, 128, 1024], &[1, 128, 1024], &[1, 128, 1024]],
        ),
        (
            "prefill attention mask 1x16x128x128 + 1x1x128x128",
            [&[1, 16, 128, 128], &[1, 1, 128, 128], &[1, 16, 128, 128]],
        ),
        (
            "norm epsilon 1x128x1 + scalar",
            [&[1, 128, 1], &[], &[1, 128, 1]],
        ),
    ];
    for (name, shapes) in add {
        binary(list, Op::Add, name, FLOATS, shapes);
    }
    binary(
        list,
        Op::Add,
        "shape arithmetic, scalar i64",
        LONGS,
        [&[], &[], &[]],
    );

    binary(
        list,
        Op::Sub,
        "codebook residual 1x256x13",
        FLOATS,
        [&[1, 256, 13], &[1, 256, 13], &[1, 256, 13]],
    );
    binary(
        list,
        Op::Sub,
        "speaker statistics 1x1536x281 - 1x1536x1",
        FLOATS,
        [&[1, 1536, 281], &[1, 1536, 1], &[1, 1536, 281]],
    );

    let mul: [(&str, [&'static [i64]; 3]); 5] = [
        (
            "decode norm weight 1024 x 1x1x1024",
            [&[1024], &[1, 1, 1024], &[1, 1, 1024]],
        ),
        (
            "prefill norm weight 1024 x 1x128x1024",
            [&[1024], &[1, 128, 1024], &[1, 128, 1024]],
        ),
        (
            "prefill gate 1x128x3072",
            [&[1, 128, 3072], &[1, 128, 3072], &[1, 128, 3072]],
        ),
        (
            "prefill rotary 1x16x128x128 x 1x1x128x128",
            [&[1, 16, 128, 128], &[1, 1, 128, 128], &[1, 16, 128, 128]],
        ),
        (
            "decoder snake 1x96x48000",
            [&[1, 96, 48000], &[1, 96, 48000], &[1, 96, 48000]],
        ),
    ];
    for (name, shapes) in mul {
        binary(list, Op::Mul, name, FLOATS, shapes);
    }

    binary(
        list,
        Op::Div,
        "codebook normalize 2048x256 / 2048x1",
        POSITIVE,
        [&[2048, 256], &[2048, 1], &[2048, 256]],
    );
    binary(
        list,
        Op::Div,
        "shape arithmetic, scalar i64",
        |_, dims| longs(dims, &[7]),
        [&[], &[], &[]],
    );

    let squares: [(&str, &'static [i64]); 3] = [
        ("decode square 1x1x1024", &[1, 1, 1024]),
        ("prefill square 1x128x1024", &[1, 128, 1024]),
        ("decoder square 1x96x48000", &[1, 96, 48000]),
    ];
    for (name, dims) in squares {
        list.add(Op::Powf, name, Work::of(dims), move |g| {
            vec![g.floats(dims), float(2.0)]
        });
    }

    binary(
        list,
        Op::MaxPair,
        "position mask 128x1 and 128",
        LONGS,
        [&[128, 1], &[128], &[128, 128]],
    );
}

fn functions(list: &mut Scenarios) {
    unary(
        list,
        Op::Neg,
        "decode rotary half 1x16x1x64",
        FLOATS,
        &[1, 16, 1, 64],
    );
    unary(
        list,
        Op::Neg,
        "prefill rotary half 1x16x128x64",
        FLOATS,
        &[1, 16, 128, 64],
    );

    let norms: [(&str, &'static [i64]); 2] = [
        ("decode norm 1x1x1", &[1, 1, 1]),
        ("prefill norm 1x128x1", &[1, 128, 1]),
    ];
    for (name, dims) in norms {
        unary(list, Op::Recip, name, POSITIVE, dims);
        unary(list, Op::Sqrt, name, POSITIVE, dims);
    }
    unary(
        list,
        Op::Sqrt,
        "codebook distances 1x13x2048",
        POSITIVE,
        &[1, 13, 2048],
    );

    unary(
        list,
        Op::Log,
        "speaker mel spectrogram 1x128x281",
        POSITIVE,
        &[1, 128, 281],
    );

    unary(
        list,
        Op::Sin,
        "decoder snake 1x768x800",
        FLOATS,
        &[1, 768, 800],
    );
    unary(
        list,
        Op::Sin,
        "decoder snake 1x96x48000",
        FLOATS,
        &[1, 96, 48000],
    );
    for op in [Op::Sin, Op::Cos] {
        unary(
            list,
            op,
            "prefill rotary angles 3x1x128x128",
            FLOATS,
            &[3, 1, 128, 128],
        );
    }
}

fn comparisons(list: &mut Scenarios) {
    list.add(
        Op::Equal,
        "speaker silence 1x1x281",
        Work::Elements(281),
        |g| vec![g.floats(&[1, 1, 281]), float(0.0)],
    );
    binary(
        list,
        Op::Lower,
        "speaker length mask 1x281 < 1x1",
        FLOATS,
        [&[1, 281], &[1, 1], &[1, 281]],
    );
    binary(
        list,
        Op::LowerEqual,
        "prefill causal mask 128 <= 128x1",
        LONGS,
        [&[128], &[128, 1], &[128, 128]],
    );
    binary(
        list,
        Op::BoolAnd,
        "prefill mask 128x128 and 1x1x128",
        BOOLS,
        [&[128, 128], &[1, 1, 128], &[1, 128, 128]],
    );

    list.add(
        Op::Select,
        "speaker masked fill 1x1536x281",
        Work::Elements(1536 * 281),
        |g| vec![g.bools(&[1, 1, 281]), float(0.0), g.floats(&[1, 1536, 281])],
    );
    list.add(
        Op::Select,
        "prefill attention mask 1x1x128x128",
        Work::Elements(128 * 128),
        |g| vec![g.bools(&[1, 1, 128, 128]), float(0.0), float(f32::MIN)],
    );

    list.add(
        Op::Clamp,
        "codebook norm floor 1x13x2048",
        Work::Elements(13 * 2048),
        |g| vec![g.floats(&[1, 13, 2048]), float(1e-5)],
    );
    list.add(
        Op::Clamp,
        "decoder audio 1x1x48000, both bounds",
        Work::Elements(48000),
        |g| vec![g.floats(&[1, 1, 48000]), float(-1.0), float(1.0)],
    );
    list.add(
        Op::Clamp,
        "decoder codes 1x25x16 i64",
        Work::Elements(400),
        |g| vec![g.indices(&[1, 25, 16], 2048), long(0)],
    );
}

fn casts(list: &mut Scenarios) {
    let casts: [(&str, Make, &'static [i64], i32); 4] = [
        (
            "prefill positions 3x128x1x1 i64 to f32",
            LONGS,
            &[3, 128, 1, 1],
            dtype::F32,
        ),
        (
            "prefill mask 1x128 bool to f32",
            BOOLS,
            &[1, 128],
            dtype::F32,
        ),
        ("speaker mask 281 f32 to bool", FLOATS, &[281], dtype::BOOL),
        (
            "prefill mask 128x128 i64 to bool",
            LONGS,
            &[128, 128],
            dtype::BOOL,
        ),
    ];
    for (name, make, dims, to) in casts {
        unary(list, Op::Cast { to }, name, make, dims);
    }
}

fn activations(list: &mut Scenarios) {
    let activations: [(Op, &str, &'static [i64]); 8] = [
        (Op::Relu, "speaker 1x64x281", &[1, 64, 281]),
        (Op::Relu, "speaker 1x512x281", &[1, 512, 281]),
        (Op::Relu, "speaker 1x1536x281", &[1, 1536, 281]),
        (Op::Sigmoid, "decode silu 1x1x3072", &[1, 1, 3072]),
        (Op::Sigmoid, "prefill silu 1x128x3072", &[1, 128, 3072]),
        (Op::Sigmoid, "decoder 1x25x1024", &[1, 25, 1024]),
        (Op::Sigmoid, "speaker squeeze-excite 1x512x1", &[1, 512, 1]),
        (Op::Tanh, "speaker pooling 1x128x281", &[1, 128, 281]),
    ];
    for (op, name, dims) in activations {
        unary(list, op, name, FLOATS, dims);
    }

    let elu: [(&str, &'static [i64]); 2] = [
        ("encoder 1x512x200", &[1, 512, 200]),
        ("encoder 1x64x24000", &[1, 64, 24000]),
    ];
    for (name, dims) in elu {
        unary(list, Op::Elu { alpha: 1.0 }, name, FLOATS, dims);
    }

    let gelu: [(&str, &'static [i64]); 2] = [
        ("decoder mlp 1x25x2048", &[1, 25, 2048]),
        ("decoder upsample 1x100x4096", &[1, 100, 4096]),
    ];
    for (name, dims) in gelu {
        unary(list, Op::Gelu, name, FLOATS, dims);
    }

    let softmax: [(&str, &'static [i64], i64); 4] = [
        ("decode attention 1x16x1x257", &[1, 16, 1, 257], -1),
        ("prefill attention 1x16x128x128", &[1, 16, 128, 128], -1),
        ("decoder attention 1x16x25x25", &[1, 16, 25, 25], -1),
        ("speaker pooling 1x1536x281", &[1, 1536, 281], 2),
    ];
    for (name, dims, axis) in softmax {
        unary(list, Op::Softmax { axis }, name, FLOATS, dims);
    }
}

fn reductions(list: &mut Scenarios) {
    const MEAN: bool = false;
    const SUM: bool = true;
    // Whether it sums, the scenario, the input's shape, the axis and `keepdims`.
    // Throughput counts the elements read.
    let reductions: [(bool, &str, &'static [i64], i64, bool); 8] = [
        (MEAN, "decode rms norm 1x1x1024", &[1, 1, 1024], -1, true),
        (
            MEAN,
            "prefill rms norm 1x128x1024",
            &[1, 128, 1024],
            -1,
            true,
        ),
        (
            MEAN,
            "prefill head norm 1x128x16x128",
            &[1, 128, 16, 128],
            -1,
            true,
        ),
        (MEAN, "speaker over time 1x512x281", &[1, 512, 281], 2, true),
        (SUM, "encoder norm 1x13x256", &[1, 13, 256], -1, true),
        (SUM, "codebook norm 1x2048x256", &[1, 2048, 256], -1, true),
        (
            SUM,
            "speaker over time 1x1536x281",
            &[1, 1536, 281],
            2,
            false,
        ),
        (
            SUM,
            "speaker spectrum 1x513x281x2, last",
            &[1, 513, 281, 2],
            -1,
            false,
        ),
    ];
    for (sums, name, dims, axis, keep) in reductions {
        let op = if sums {
            Op::SumDim { axis, keep }
        } else {
            Op::MeanDim { axis, keep }
        };
        list.add(op, name, Work::of(dims), move |g| {
            vec![g.floats(dims), vector(&[axis])]
        });
    }

    list.add(
        Op::Argmin { axis: -1 },
        "codebook search 13x2048",
        Work::Elements(13 * 2048),
        |g| vec![g.floats(&[13, 2048])],
    );
}
