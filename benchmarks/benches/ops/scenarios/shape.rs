//! Shape manipulation and indexing.

use runtime::pad_mode;

use crate::data::{count, float, long, longs, vector};
use crate::scenario::{Op, Scenarios, Work};

pub fn register(list: &mut Scenarios) {
    metadata(list);
    permute(list);
    broadcast(list);
    slice(list);
    pad(list);
    join(list);
    indexing(list);
    generators(list);
}

/// Operations that share the data: their cost does not grow with it.
fn metadata(list: &mut Scenarios) {
    list.add(
        Op::Shape { start: 2, end: 3 },
        "decode sequence length",
        Work::Call,
        |g| vec![g.floats(&[1, 8, 1, 128])],
    );
    list.add(
        Op::Shape {
            start: 0,
            end: i64::MAX,
        },
        "all of 1x128x64",
        Work::Call,
        |g| vec![g.floats(&[1, 128, 64])],
    );

    let reshapes: [(&str, &'static [i64], &'static [i64]); 2] = [
        (
            "prefill split heads 1x128x1024",
            &[1, 128, 1024],
            &[1, 128, 8, 128],
        ),
        (
            "decode merge key heads 1x8x2x257x128",
            &[1, 8, 2, 257, 128],
            &[1, 16, 257, 128],
        ),
    ];
    for (name, from, to) in reshapes {
        list.add(Op::Reshape, name, Work::Call, move |g| {
            vec![g.floats(from), vector(to)]
        });
    }

    list.add(Op::Squeeze { axis: 1 }, "codes 1x1x25", Work::Call, |g| {
        vec![g.indices(&[1, 1, 25], 2048), vector(&[1])]
    });
    list.add(
        Op::Unsqueeze { axis: 2 },
        "key cache 1x8x257x128",
        Work::Call,
        |g| vec![g.floats(&[1, 8, 257, 128]), vector(&[2])],
    );
}

fn permute(list: &mut Scenarios) {
    let permutations: [(&str, &'static [i64], &'static [i64]); 7] = [
        (
            "decode heads first 1x1x8x128",
            &[1, 1, 8, 128],
            &[0, 2, 1, 3],
        ),
        (
            "prefill heads first 1x128x16x128",
            &[1, 128, 16, 128],
            &[0, 2, 1, 3],
        ),
        (
            "prefill heads merge 1x16x128x128",
            &[1, 16, 128, 128],
            &[0, 2, 1, 3],
        ),
        (
            "decode transpose keys 1x16x257x128",
            &[1, 16, 257, 128],
            &[0, 1, 3, 2],
        ),
        (
            "decoder heads first 1x25x16x64",
            &[1, 25, 16, 64],
            &[0, 2, 1, 3],
        ),
        ("encoder 1x256x13", &[1, 256, 13], &[0, 2, 1]),
        ("codebook 1x2048x258", &[1, 2048, 258], &[0, 2, 1]),
    ];
    for (name, dims, order) in permutations {
        list.add(Op::Permute { order }, name, Work::of(dims), move |g| {
            vec![g.floats(dims)]
        });
    }
}

fn broadcast(list: &mut Scenarios) {
    let expansions: [(&str, &'static [i64], &'static [i64]); 3] = [
        (
            "decode key heads 1x8x1x257x128",
            &[1, 8, 1, 257, 128],
            &[1, 8, 2, 257, 128],
        ),
        (
            "prefill key heads 1x8x1x128x128",
            &[1, 8, 1, 128, 128],
            &[1, 8, 2, 128, 128],
        ),
        ("prefill positions 1x128 to 3x128", &[1, 128], &[3, 128]),
    ];
    for (name, from, to) in expansions {
        list.add(Op::Expand, name, Work::of(to), move |g| {
            vec![g.floats(from), vector(to)]
        });
    }

    list.add(
        Op::Repeat,
        "speaker statistics 1x1536x1 by 281",
        Work::Elements(1536 * 281),
        |g| vec![g.floats(&[1, 1536, 1]), vector(&[1, 1, 281])],
    );
}

fn slice(list: &mut Scenarios) {
    // The input, the axis, and how many elements to keep from its start.
    let slices: [(&str, &'static [i64], i64, i64); 5] = [
        ("decode rotary half 1x16x1x128", &[1, 16, 1, 128], -1, 64),
        (
            "prefill rotary half 1x16x128x128",
            &[1, 16, 128, 128],
            -1,
            64,
        ),
        ("prefill causal mask 1x1x384x384", &[1, 1, 384, 384], 2, 128),
        ("decoder trim 1x96x48003", &[1, 96, 48003], 2, 48000),
        ("position ids 128", &[128], 0, 20),
    ];
    for (name, dims, axis, keep) in slices {
        let at = if axis < 0 {
            axis + dims.len() as i64
        } else {
            axis
        } as usize;
        let mut out = dims.to_vec();
        out[at] = keep;
        let op = Op::Slice {
            axis,
            start: 0,
            end: keep,
        };
        list.add(op, name, Work::of(&out), move |g| {
            vec![
                g.floats(dims),
                vector(&[0]),
                vector(&[keep]),
                vector(&[axis]),
                vector(&[1]),
            ]
        });
    }
}

fn pad(list: &mut Scenarios) {
    // Padding of the last of three dimensions, on both sides.
    let pads: [(&str, [i64; 3], i64, i64, i32); 4] = [
        (
            "speaker dilated conv 1x64x281, reflect 4",
            [1, 64, 281],
            4,
            4,
            pad_mode::REFLECT,
        ),
        (
            "speaker conv 1x512x281, reflect 2",
            [1, 512, 281],
            2,
            2,
            pad_mode::REFLECT,
        ),
        (
            "speaker audio 1x1x72000, reflect 384",
            [1, 1, 72000],
            384,
            384,
            pad_mode::REFLECT,
        ),
        (
            "encoder 1x512x25, edge 3",
            [1, 512, 25],
            0,
            3,
            pad_mode::EDGE,
        ),
    ];
    for (name, dims, before, after, mode) in pads {
        let out = [dims[0], dims[1], dims[2] + before + after];
        let op = Op::Pad {
            mode,
            before,
            after,
        };
        list.add(op, name, Work::of(&out), move |g| {
            vec![g.floats(&dims), vector(&[0, 0, before, 0, 0, after])]
        });
    }
}

fn join(list: &mut Scenarios) {
    const BANDS: &[i64] = &[1, 64, 281];
    const ONE: &[i64] = &[1];
    let joins: [(&str, &'static [&'static [i64]], i64); 5] = [
        (
            "decode append to key cache 256+1",
            &[&[1, 8, 256, 128], &[1, 8, 1, 128]],
            -2,
        ),
        (
            "prefill start key cache 0+128",
            &[&[1, 8, 0, 128], &[1, 8, 128, 128]],
            -2,
        ),
        (
            "prefill rotary halves 1x16x128x64",
            &[&[1, 16, 128, 64], &[1, 16, 128, 64]],
            -1,
        ),
        ("speaker res2net 8 x 1x64x281", &[BANDS; 8], 1),
        ("shape of 4 elements", &[ONE; 4], 0),
    ];
    for (name, shapes, axis) in joins {
        let elements = shapes.iter().map(|s| count(s)).sum();
        list.add(Op::Cat { axis }, name, Work::Elements(elements), move |g| {
            shapes.iter().map(|s| g.floats(s)).collect()
        });
    }

    list.add(
        Op::Split { axis: 1, parts: 8 },
        "speaker res2net 1x512x281 into 8",
        Work::Elements(512 * 281),
        |g| vec![g.floats(&[1, 512, 281])],
    );
}

fn indexing(list: &mut Scenarios) {
    let lookups: [(&str, [i64; 2]); 2] = [
        ("encoder codebook, 13 ids", [1, 13]),
        ("decoder codebook, 25 ids", [1, 25]),
    ];
    for (name, ids) in lookups {
        let work = Work::Elements(count(&ids) * 256);
        list.add(Op::Take { axis: 0 }, name, work, move |g| {
            vec![g.floats(&[2048, 256]), g.indices(&ids, 2048)]
        });
    }
    list.add(
        Op::Take { axis: 0 },
        "pick one codebook of 1x13x2048",
        Work::Elements(13 * 2048),
        |g| vec![g.floats(&[1, 13, 2048]), long(0)],
    );
    list.add(
        Op::Take { axis: 1 },
        "one code group of 128x16, axis 1",
        Work::Elements(128),
        |g| vec![g.indices(&[128, 16], 2048), long(3)],
    );
    list.add(
        Op::Take { axis: 0 },
        "sequence length from shape",
        Work::Call,
        |_| vec![vector(&[1, 128, 1024]), long(1)],
    );

    list.add(
        Op::GatherNd,
        "prefill mask lookup, 384 pairs",
        Work::Elements(384),
        |g| {
            let pairs: Vec<i64> = (0..384).flat_map(|i| [i % 128, i]).collect();
            vec![g.bools(&[128, 384]), longs(&[1, 384, 2], &pairs)]
        },
    );

    list.add(
        Op::ScatterNd,
        "prefill rotary sections, 20 rows into 64x128x1",
        Work::Elements(64 * 128),
        |g| {
            let rows: Vec<i64> = (0..20).map(|i| i * 3 + 1).collect();
            vec![
                g.floats(&[64, 128, 1]),
                longs(&[20, 1], &rows),
                g.floats(&[20, 128, 1]),
            ]
        },
    );
}

fn generators(list: &mut Scenarios) {
    list.add(
        Op::Range,
        "prefill positions, 384 i64",
        Work::Elements(384),
        |_| vec![long(0), long(384), long(1)],
    );
    list.add(
        Op::Range,
        "rotary exponents, 64 f32",
        Work::Elements(64),
        |_| vec![float(0.0), float(128.0), float(2.0)],
    );

    let fills: [(&str, [i64; 2]); 2] = [
        ("code predictor 1x16", [1, 16]),
        ("prefill 128x384", [128, 384]),
    ];
    for (name, dims) in fills {
        // The operand of `full` is the shape; the value is an attribute.
        list.add(Op::Full { value: 0.0 }, name, Work::of(&dims), move |_| {
            vec![vector(&dims)]
        });
    }
}
