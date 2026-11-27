//! The runtime's lifecycle, tensor access, ownership, constants and weights.

use runtime::{dtype, element_size};

use crate::data::{Data, count};
use crate::scenario::{Op, Scenarios, Work};

pub fn register(list: &mut Scenarios) {
    list.add(Op::Lifecycle, "new + destroy", Work::Call, |_| vec![]);
    list.add(Op::Retain, "retain + release", Work::Call, |g| {
        vec![g.floats(&[1, 128, 1024])]
    });

    let inputs: [(&str, i32, &[i64]); 3] = [
        ("attention mask 1x384 i64", dtype::I64, &[1, 384]),
        ("prefill embeddings 1x128x1024", dtype::F32, &[1, 128, 1024]),
        ("speaker audio 1x72000", dtype::F32, &[1, 72000]),
    ];
    copies(list, Op::TensorNew, inputs);

    let outputs: [(&str, &[i64]); 3] = [
        ("decode logits 1x1x3072", &[1, 1, 3072]),
        ("prefill hidden states 1x128x1024", &[1, 128, 1024]),
        ("decoder audio 1x1x48000", &[1, 1, 48000]),
    ];
    for (name, dims) in outputs {
        let work = Work::Bytes(count(dims) * 4);
        list.add(Op::TensorRead, name, work, |g| vec![g.floats(dims)]);
    }

    for op in [Op::TensorDtype, Op::TensorRank, Op::TensorDims] {
        list.add(op, "4d tensor", Work::Call, |g| {
            vec![g.floats(&[1, 8, 257, 128])]
        });
    }

    let constants: [(&str, i32, &[i64]); 3] = [
        ("shape element 1xi64", dtype::I64, &[1]),
        ("rotary frequencies 1x64xf32", dtype::F32, &[1, 64]),
        ("mel filters 128x513xf32", dtype::F32, &[128, 513]),
    ];
    copies(list, Op::Constant, constants);

    // The talker's file holds some 600 tensors; only its index is read.
    let (tensors, size) = (600, 4096);
    list.add(
        Op::LoadWeights { tensors, size },
        "index of 600 tensors",
        Work::Call,
        |_| vec![],
    );
    list.add(
        Op::CachedWeight { tensors, size },
        "cached",
        Work::Call,
        |_| vec![],
    );
    // Loading again forgets what was read, so this reads from disk (or the
    // operating system's cache of it) every time.
    for (name, size) in [
        ("zero points 49 KB", 49_152),
        ("quantized matrix 1.5 MB", 3072 * 32 * 16),
    ] {
        list.add(
            Op::FirstWeight { size },
            format!("load + first read, {name}"),
            Work::Bytes(size as u64),
            |_| vec![],
        );
    }
}

/// Making a tensor from host memory.
fn copies(list: &mut Scenarios, op: Op, cases: [(&'static str, i32, &'static [i64]); 3]) {
    for (name, kind, dims) in cases {
        let work = Work::Bytes(count(dims) * element_size(kind).unwrap() as u64);
        list.add(op, name, work, move |_| vec![Data::zeros(kind, dims)]);
    }
}
