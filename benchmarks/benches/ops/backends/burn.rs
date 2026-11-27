//! Burn's tensor API, on its CPU backend, without its `simd` and `rayon`
//! features. Tensors are made once; each call clones the handles, so Burn
//! cannot reuse an operand's memory for a result, as the runtime cannot either.

use burn::tensor::activation;
use burn::tensor::module::{conv_transpose1d, conv1d, layer_norm};
use burn::tensor::ops::{ConvOptions, ConvTransposeOptions, PadMode};
use burn::tensor::{Bool, BoolStore, DType, Device, IndexingUpdateOp, Int, TensorData};
use burn_signal::{StftOptions, stft};
use runtime::{dtype, pad_mode};

use super::{Backend, Prepared, Result, unsupported};
use crate::data::{Data, count};
use crate::scenario::{Op, Scenario};

/// Runs `$body` with the constant `$d` set to `$rank`.
macro_rules! ranked {
    ($rank:expr, $d:ident => $body:expr) => {
        match $rank {
            1 => {
                const $d: usize = 1;
                $body
            }
            2 => {
                const $d: usize = 2;
                $body
            }
            3 => {
                const $d: usize = 3;
                $body
            }
            4 => {
                const $d: usize = 4;
                $body
            }
            5 => {
                const $d: usize = 5;
                $body
            }
            other => Err(format!("rank {other}")),
        }
    };
}

fn element(code: i32) -> Result<DType> {
    Ok(match code {
        dtype::F32 => DType::F32,
        dtype::I64 => DType::I64,
        dtype::U8 => DType::U8,
        dtype::BOOL => DType::Bool(BoolStore::Native),
        other => return Err(format!("element type {other}")),
    })
}

fn tensor_data(data: &Data, shape: Vec<usize>) -> Result<TensorData> {
    Ok(TensorData::from_bytes_vec(
        data.bytes.clone(),
        shape,
        element(data.dtype)?,
    ))
}

/// The dimensions of `data` as `D` of them, adding leading ones.
fn shape<const D: usize>(data: &Data) -> [usize; D] {
    let missing = D - data.dims.len();
    std::array::from_fn(|i| {
        if i < missing {
            1
        } else {
            data.dims[i - missing] as usize
        }
    })
}

fn float<const D: usize>(data: &Data) -> Result<burn::Tensor<D>> {
    let content = tensor_data(data, shape::<D>(data).to_vec())?;
    Ok(burn::Tensor::from_data(
        content,
        (&Device::flex(), DType::F32),
    ))
}

fn int<const D: usize>(data: &Data) -> Result<burn::Tensor<D, Int>> {
    let content = tensor_data(data, shape::<D>(data).to_vec())?;
    Ok(burn::Tensor::from_data(
        content,
        (&Device::flex(), DType::I64),
    ))
}

fn boolean<const D: usize>(data: &Data) -> Result<burn::Tensor<D, Bool>> {
    let content = tensor_data(data, shape::<D>(data).to_vec())?;
    Ok(burn::Tensor::from_data(content, &Device::flex()))
}

/// Burn's data in the runtime's terms.
fn read(data: TensorData) -> Result<Data> {
    let code = match data.dtype() {
        DType::F32 => dtype::F32,
        DType::F64 => dtype::F64,
        DType::I64 => dtype::I64,
        DType::I32 => dtype::I32,
        DType::U32 => dtype::U32,
        DType::U8 => dtype::U8,
        DType::Bool(BoolStore::Native | BoolStore::U8) => dtype::BOOL,
        DType::Bool(BoolStore::U32) => dtype::U32,
        other => return Err(format!("cannot read {other:?}")),
    };
    let dims: Vec<i64> = data.shape().iter().map(|d| *d as i64).collect();
    Ok(Data::new(code, &dims, data.as_bytes().to_vec()))
}

/// Results are compared with the shape the runtime gave, as Burn cannot hold
/// scalars and the ranks here are padded.
fn reshaped(mut out: Data, expected: &[Data], i: usize) -> Data {
    if let Some(like) = expected.get(i)
        && count(&like.dims) == count(&out.dims)
        && trimmed(&like.dims) == trimmed(&out.dims)
    {
        out.dims = like.dims.clone();
    }
    out
}

/// The dimensions without the leading ones.
fn trimmed(dims: &[i64]) -> &[i64] {
    let ones = dims.iter().take_while(|d| **d == 1).count();
    &dims[ones..]
}

/// An operation with one result, left in Burn's memory.
macro_rules! one {
    ($expected:ident, $run:expr) => {{
        let expected = $expected.to_vec();
        Prepared::new(
            move || Ok($run),
            move |out| Ok(vec![reshaped(read(out.into_data())?, &expected, 0)]),
        )
    }};
}

/// An operation that may answer with a view, which is copied into contiguous
/// memory as the runtime's result is.
macro_rules! materialized {
    ($expected:ident, $run:expr) => {{
        let expected = $expected.to_vec();
        Prepared::new(
            move || Ok($run.into_data()),
            move |out| Ok(vec![reshaped(read(out)?, &expected, 0)]),
        )
    }};
}

/// The rank both operands broadcast in.
fn common(data: &[Data]) -> usize {
    data.iter().map(|d| d.dims.len()).max().unwrap_or(0).max(1)
}

macro_rules! floats {
    ($data:ident, $expected:ident, $a:ident, $run:expr) => {
        ranked!(common($data), D => {
            let $a = float::<D>(&$data[0])?;
            Ok(one!($expected, { let $a = $a.clone(); $run }))
        })
    };
    ($data:ident, $expected:ident, $a:ident, $b:ident, $run:expr) => {
        ranked!(common($data), D => {
            let ($a, $b) = (float::<D>(&$data[0])?, float::<D>(&$data[1])?);
            Ok(one!($expected, { let ($a, $b) = ($a.clone(), $b.clone()); $run }))
        })
    };
}

macro_rules! ints {
    ($data:ident, $expected:ident, $a:ident, $b:ident, $run:expr) => {
        ranked!(common($data), D => {
            let ($a, $b) = (int::<D>(&$data[0])?, int::<D>(&$data[1])?);
            Ok(one!($expected, { let ($a, $b) = ($a.clone(), $b.clone()); $run }))
        })
    };
}

pub struct Burn;

impl Backend for Burn {
    fn name(&self) -> &'static str {
        "burn"
    }

    fn prepare(&self, scenario: &Scenario, data: &[Data], expected: &[Data]) -> Result<Prepared> {
        let integers = data.first().is_some_and(|d| d.dtype == dtype::I64);
        // The shape of the first result.
        let out: Vec<usize> = expected
            .first()
            .map(|d| d.dims.iter().map(|d| *d as usize).collect())
            .unwrap_or_default();
        let device = Device::flex();

        match scenario.op {
            Op::TensorNew | Op::Constant => {
                let source = data[0].clone();
                if integers {
                    ranked!(common(data), D => Ok(one!(expected, int::<D>(&source)?)))
                } else {
                    ranked!(common(data), D => Ok(one!(expected, float::<D>(&source)?)))
                }
            }
            Op::TensorRead => ranked!(common(data), D => {
                let a = float::<D>(&data[0])?;
                Ok(materialized!(expected, a.clone()))
            }),

            Op::Add if integers => ints!(data, expected, a, b, a + b),
            Op::Add => floats!(data, expected, a, b, a + b),
            Op::Sub => floats!(data, expected, a, b, a - b),
            Op::Mul => floats!(data, expected, a, b, a * b),
            Op::Div if integers => ints!(data, expected, a, b, a / b),
            Op::Div => floats!(data, expected, a, b, a / b),
            Op::Powf => {
                let by = f64::from(data[1].f32s()[0]);
                floats!(data, expected, a, a.powf_scalar(by))
            }
            Op::MaxPair => ints!(data, expected, a, b, a.max_pair(b)),
            Op::Neg => floats!(data, expected, a, -a),
            Op::Recip => floats!(data, expected, a, a.recip()),
            Op::Sqrt => floats!(data, expected, a, a.sqrt()),
            Op::Log => floats!(data, expected, a, a.log()),
            Op::Sin => floats!(data, expected, a, a.sin()),
            Op::Cos => floats!(data, expected, a, a.cos()),
            Op::Equal => floats!(data, expected, a, b, a.equal(b)),
            Op::Lower => floats!(data, expected, a, b, a.lower(b)),
            Op::LowerEqual => ints!(data, expected, a, b, a.lower_equal(b)),
            Op::BoolAnd => ranked!(common(data), D => {
                let (a, b) = (boolean::<D>(&data[0])?, boolean::<D>(&data[1])?);
                Ok(one!(expected, a.clone().bool_and(b.clone())))
            }),
            Op::Select => ranked!(out.len(), D => {
                let target: [usize; D] = out.clone().try_into().map_err(|_| "rank")?;
                let condition = boolean::<D>(&data[0])?;
                let on_true = float::<D>(&data[1])?;
                let on_false = float::<D>(&data[2])?;
                Ok(one!(expected, on_false.clone().expand(target).mask_where(
                    condition.clone().expand(target),
                    on_true.clone().expand(target),
                )))
            }),
            Op::Clamp if integers => ranked!(common(&data[..1]), D => {
                let a = int::<D>(&data[0])?;
                let low = data[1].i64s()[0];
                Ok(one!(expected, a.clone().clamp_min(low)))
            }),
            Op::Clamp => {
                let low = data[1].f32s()[0];
                match data.get(2).map(|d| d.f32s()[0]) {
                    Some(high) => ranked!(common(&data[..1]), D => {
                        let a = float::<D>(&data[0])?;
                        Ok(one!(expected, a.clone().clamp(low, high)))
                    }),
                    None => ranked!(common(&data[..1]), D => {
                        let a = float::<D>(&data[0])?;
                        Ok(one!(expected, a.clone().clamp_min(low)))
                    }),
                }
            }
            Op::Cast { to } => ranked!(common(data), D => match (data[0].dtype, to) {
                (dtype::I64, dtype::F32) => {
                    let a = int::<D>(&data[0])?;
                    Ok(one!(expected, a.clone().float()))
                }
                (dtype::BOOL, dtype::F32) => {
                    let a = boolean::<D>(&data[0])?;
                    Ok(one!(expected, a.clone().float()))
                }
                (dtype::F32, dtype::BOOL) => {
                    let a = float::<D>(&data[0])?;
                    Ok(one!(expected, a.clone().not_equal_scalar(0.0)))
                }
                (dtype::I64, dtype::BOOL) => {
                    let a = int::<D>(&data[0])?;
                    Ok(one!(expected, a.clone().not_equal_scalar(0)))
                }
                _ => unsupported(),
            }),

            Op::Relu => floats!(data, expected, a, activation::relu(a)),
            Op::Sigmoid => floats!(data, expected, a, activation::sigmoid(a)),
            Op::Tanh => floats!(data, expected, a, activation::tanh(a)),
            Op::Elu { alpha } => floats!(data, expected, a, activation::elu(a, alpha.into())),
            Op::Gelu => floats!(data, expected, a, activation::gelu(a)),
            Op::Softmax { axis } => {
                floats!(data, expected, a, activation::softmax(a, axis as isize))
            }

            Op::MeanDim { axis, .. } | Op::SumDim { axis, .. } => {
                let sums = matches!(scenario.op, Op::SumDim { .. });
                ranked!(data[0].dims.len(), D => {
                    let a = float::<D>(&data[0])?;
                    let along = axis as isize;
                    // The dimension stays; it is dropped, if asked, by comparing
                    // with the expected shape, which costs nothing either way.
                    let expected = expected.to_vec();
                    Ok(Prepared::new(
                        move || Ok(if sums {
                            a.clone().sum_dim(along)
                        } else {
                            a.clone().mean_dim(along)
                        }),
                        move |result| {
                            let mut result = read(result.into_data())?;
                            if count(&result.dims) == count(&expected[0].dims) {
                                result.dims = expected[0].dims.clone();
                            }
                            Ok(vec![result])
                        },
                    ))
                })
            }
            Op::Argmin { axis } => ranked!(data[0].dims.len(), D => {
                let a = float::<D>(&data[0])?;
                let expected = expected.to_vec();
                Ok(Prepared::new(
                    move || Ok(a.clone().argmin(axis as isize)),
                    move |result| {
                        let mut result = read(result.into_data())?;
                        if count(&result.dims) == count(&expected[0].dims) {
                            result.dims = expected[0].dims.clone();
                        }
                        Ok(vec![result])
                    },
                ))
            }),

            Op::Shape { start, end } => ranked!(data[0].dims.len(), D => {
                let a = float::<D>(&data[0])?;
                let from = start as usize;
                let to = (end.min(D as i64)) as usize;
                Ok(one!(expected, {
                    let dims = a.dims();
                    let part: Vec<i64> = dims[from..to].iter().map(|d| *d as i64).collect();
                    let length = part.len();
                    burn::Tensor::<1, Int>::from_data(
                        TensorData::new(part, [length]),
                        (&device, DType::I64),
                    )
                }))
            }),
            Op::Reshape | Op::Squeeze { .. } | Op::Unsqueeze { .. } => {
                ranked!(data[0].dims.len(), D => {
                    let a = float::<D>(&data[0])?;
                    ranked!(out.len(), E => {
                        let target: [usize; E] = out.clone().try_into().map_err(|_| "rank")?;
                        let a = a.clone();
                        Ok(match scenario.op {
                            Op::Squeeze { axis } => one!(
                                expected,
                                a.clone().squeeze_dim::<E>(axis as isize)
                            ),
                            Op::Unsqueeze { axis } => one!(
                                expected,
                                a.clone().unsqueeze_dim::<E>(axis as isize)
                            ),
                            _ => one!(expected, a.clone().reshape(target)),
                        })
                    })
                })
            }
            Op::Permute { order } => ranked!(data[0].dims.len(), D => {
                let a = float::<D>(&data[0])?;
                let order: [isize; D] = std::array::from_fn(|i| order[i] as isize);
                Ok(materialized!(expected, a.clone().permute(order)))
            }),
            Op::Expand => ranked!(data[0].dims.len(), D => {
                let a = float::<D>(&data[0])?;
                ranked!(out.len(), E => {
                    let target: [usize; E] = out.clone().try_into().map_err(|_| "rank")?;
                    let a = a.clone();
                    Ok(materialized!(expected, a.clone().expand::<E, _>(target)))
                })
            }),
            Op::Repeat => ranked!(data[0].dims.len(), D => {
                let a = float::<D>(&data[0])?;
                let times = data[1].usizes();
                Ok(materialized!(expected, a.clone().repeat(&times)))
            }),
            Op::Slice { axis, start, end } => ranked!(data[0].dims.len(), D => {
                let a = float::<D>(&data[0])?;
                let (start, length) = (start as usize, (end - start) as usize);
                Ok(materialized!(
                    expected,
                    a.clone().narrow(axis as isize, start, length)
                ))
            }),
            Op::Pad {
                mode,
                before,
                after,
            } => {
                let mode = match mode {
                    pad_mode::REFLECT => PadMode::Reflect,
                    pad_mode::EDGE => PadMode::Edge,
                    _ => return unsupported(),
                };
                let a = float::<3>(&data[0])?;
                let pairs = [(0, 0), (0, 0), (before as usize, after as usize)];
                Ok(one!(expected, a.clone().pad(pairs, mode)))
            }
            Op::Cat { axis } if integers => ranked!(common(data), D => {
                let parts = data.iter().map(int::<D>).collect::<Result<Vec<_>>>()?;
                Ok(one!(expected, burn::Tensor::cat(parts.clone(), axis as isize)))
            }),
            Op::Cat { axis } => ranked!(common(data), D => {
                let parts = data.iter().map(float::<D>).collect::<Result<Vec<_>>>()?;
                Ok(one!(expected, burn::Tensor::cat(parts.clone(), axis as isize)))
            }),
            Op::Split { axis, parts } => {
                let a = float::<3>(&data[0])?;
                let expected = expected.to_vec();
                Ok(Prepared::new(
                    move || {
                        Ok(a.clone()
                            .chunk(parts, axis as isize)
                            .into_iter()
                            .map(|part| part.into_data())
                            .collect::<Vec<_>>())
                    },
                    move |results| {
                        results
                            .into_iter()
                            .enumerate()
                            .map(|(i, part)| Ok(reshaped(read(part)?, &expected, i)))
                            .collect()
                    },
                ))
            }

            Op::Take { axis } => {
                // The indices flattened, as `select` takes them.
                let mut ids = data[1].clone();
                ids.dims = vec![count(&ids.dims) as i64];
                let ids = int::<1>(&ids)?;
                ranked!(data[0].dims.len(), D => {
                    // Scalar results are kept as one element.
                    let target = if out.is_empty() { vec![1] } else { out.clone() };
                    if integers {
                        let a = int::<D>(&data[0])?;
                        ranked!(target.len(), E => {
                            let target: [usize; E] =
                                target.clone().try_into().map_err(|_| "rank")?;
                            let (a, ids) = (a.clone(), ids.clone());
                            Ok(one!(expected, a
                                .clone()
                                .select(axis as isize, ids.clone())
                                .reshape(target)))
                        })
                    } else {
                        let a = float::<D>(&data[0])?;
                        ranked!(target.len(), E => {
                            let target: [usize; E] =
                                target.clone().try_into().map_err(|_| "rank")?;
                            let (a, ids) = (a.clone(), ids.clone());
                            Ok(one!(expected, a
                                .clone()
                                .select(axis as isize, ids.clone())
                                .reshape(target)))
                        })
                    }
                })
            }
            Op::GatherNd => {
                let a = boolean::<2>(&data[0])?;
                let ids = int::<3>(&data[1])?;
                Ok(one!(expected, a.clone().gather_nd::<3, 2>(ids.clone())))
            }
            Op::ScatterNd => {
                let a = float::<3>(&data[0])?;
                let ids = int::<2>(&data[1])?;
                let updates = float::<3>(&data[2])?;
                Ok(one!(
                    expected,
                    a.clone().scatter_nd::<2, 3>(
                        ids.clone(),
                        updates.clone(),
                        IndexingUpdateOp::Assign,
                    )
                ))
            }
            Op::Range if integers => {
                let (start, limit) = (data[0].i64s()[0], data[1].i64s()[0]);
                let step = data[2].i64s()[0] as usize;
                Ok(one!(
                    expected,
                    burn::Tensor::<1, Int>::arange_step(start..limit, step, (&device, DType::I64),)
                ))
            }
            Op::Range => {
                // Burn only counts in integers.
                let [start, limit, step] = [0, 1, 2].map(|i| data[i].f32s()[0]);
                let length = ((limit - start) / step).ceil() as i64;
                Ok(one!(
                    expected,
                    burn::Tensor::<1, Int>::arange_step(0..length, 1, (&device, DType::I64),)
                        .float()
                        .mul_scalar(step)
                        .add_scalar(start)
                ))
            }
            Op::Full { value } => {
                let dims = data[0].usizes();
                ranked!(dims.len(), D => {
                    let dims: [usize; D] = dims.clone().try_into().map_err(|_| "rank")?;
                    Ok(one!(expected, burn::Tensor::<D>::full(
                        dims,
                        value,
                        (&device, DType::F32),
                    )))
                })
            }

            Op::Matmul => floats!(data, expected, a, b, a.matmul(b)),
            Op::Conv {
                stride,
                pads,
                dilation,
            } => {
                let a = float::<3>(&data[0])?;
                let weight = float::<3>(&data[1])?;
                let bias = float::<1>(&data[2])?;
                Ok(one!(
                    expected,
                    conv1d(
                        a.clone(),
                        weight.clone(),
                        Some(bias.clone()),
                        ConvOptions::new_with_padding(
                            [stride as usize],
                            [(pads[0] as usize, pads[1] as usize)],
                            [dilation as usize],
                            1,
                        ),
                    )
                ))
            }
            Op::ConvTranspose { stride } => {
                let a = float::<3>(&data[0])?;
                let weight = float::<3>(&data[1])?;
                let bias = float::<1>(&data[2])?;
                Ok(one!(
                    expected,
                    conv_transpose1d(
                        a.clone(),
                        weight.clone(),
                        Some(bias.clone()),
                        ConvTransposeOptions::new([stride as usize], [0], [0], [1], 1),
                    )
                ))
            }
            Op::LayerNorm { epsilon } => {
                let a = float::<3>(&data[0])?;
                let scale = float::<1>(&data[1])?;
                let bias = float::<1>(&data[2])?;
                Ok(one!(
                    expected,
                    layer_norm(a.clone(), scale.clone(), Some(bias.clone()), epsilon.into(),)
                ))
            }
            Op::Stft { step, size } => {
                let mut signal = data[0].clone();
                signal.dims.truncate(2);
                let signal = float::<2>(&signal)?;
                let window = float::<1>(&data[2])?;
                let mut options = StftOptions::new(size);
                options.hop_length = step;
                options.center = false;
                Ok(one!(
                    expected,
                    stft(signal.clone(), Some(window.clone()), options,)
                ))
            }

            _ => unsupported(),
        }
    }
}
