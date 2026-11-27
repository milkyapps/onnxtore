//! Candle, on the CPU. Candle answers many shape operations with views; those
//! are copied into contiguous memory, as the runtime's results are.

use candle_core::{DType, Device, Result as CandleResult, Tensor};
use candle_nn::ops;
use runtime::{dtype, pad_mode};

use super::{Backend, Prepared, Result, unsupported};
use crate::data::{Data, count};
use crate::scenario::{Op, Scenario};

fn fail(error: candle_core::Error) -> String {
    // Without the backtrace, which would fill the report.
    error.to_string().lines().next().unwrap_or_default().into()
}

fn tensor(data: &Data) -> CandleResult<Tensor> {
    let shape: Vec<usize> = data.dims.iter().map(|d| *d as usize).collect();
    match data.dtype {
        dtype::F32 => Tensor::from_vec(data.f32s(), shape, &Device::Cpu),
        dtype::I64 => Tensor::from_vec(data.i64s(), shape, &Device::Cpu),
        // Candle's comparisons give bytes, so booleans are bytes.
        dtype::U8 | dtype::BOOL => Tensor::from_vec(data.bytes.clone(), shape, &Device::Cpu),
        other => Err(candle_core::Error::Msg(format!("element type {other}"))),
    }
}

fn read(out: &Tensor) -> Result<Data> {
    let dims: Vec<i64> = out.dims().iter().map(|d| *d as i64).collect();
    let flat = out.flatten_all().map_err(fail)?;
    macro_rules! values {
        ($type:ty, $code:expr) => {{
            let values = flat.to_vec1::<$type>().map_err(fail)?;
            let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            Data::new($code, &dims, bytes)
        }};
    }
    Ok(match out.dtype() {
        DType::F32 => values!(f32, dtype::F32),
        DType::I64 => values!(i64, dtype::I64),
        DType::U32 => values!(u32, dtype::U32),
        DType::U8 => values!(u8, dtype::U8),
        other => return Err(format!("cannot read {other:?}")),
    })
}

/// An operation with one result.
fn one(run: impl Fn() -> CandleResult<Tensor> + 'static) -> Prepared {
    Prepared::new(move || run().map_err(fail), |out| Ok(vec![read(&out)?]))
}

pub struct Candle;

impl Backend for Candle {
    fn name(&self) -> &'static str {
        "candle"
    }

    fn prepare(&self, scenario: &Scenario, data: &[Data], expected: &[Data]) -> Result<Prepared> {
        // The shape of the first result.
        let out: Vec<usize> = expected
            .first()
            .map(|d| d.dims.iter().map(|d| *d as usize).collect())
            .unwrap_or_default();

        if let Op::TensorNew | Op::Constant = scenario.op {
            let source = data[0].clone();
            let shape: Vec<usize> = source.dims.iter().map(|d| *d as usize).collect();
            // The values are converted once, so only the copy is measured.
            return Ok(match source.dtype {
                dtype::I64 => {
                    let values = source.i64s();
                    one(move || Tensor::from_slice(&values, shape.clone(), &Device::Cpu))
                }
                _ => {
                    let values = source.f32s();
                    one(move || Tensor::from_slice(&values, shape.clone(), &Device::Cpu))
                }
            });
        }

        let inputs = data
            .iter()
            .map(tensor)
            .collect::<CandleResult<Vec<_>>>()
            .map_err(fail)?;
        let first = move |inputs: &[Tensor]| inputs[0].clone();
        macro_rules! unary {
            ($a:ident, $run:expr) => {{
                let $a = first(&inputs);
                one(move || $run)
            }};
        }
        macro_rules! binary {
            ($a:ident, $b:ident, $run:expr) => {{
                let ($a, $b) = (inputs[0].clone(), inputs[1].clone());
                one(move || $run)
            }};
        }

        Ok(match scenario.op {
            Op::TensorRead => {
                let a = first(&inputs);
                Prepared::new(
                    move || {
                        a.flatten_all()
                            .and_then(|a| a.to_vec1::<f32>())
                            .map_err(fail)
                    },
                    {
                        let like = data[0].clone();
                        move |values: Vec<f32>| {
                            let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                            Ok(vec![Data::new(like.dtype, &like.dims, bytes)])
                        }
                    },
                )
            }

            Op::Add => binary!(a, b, a.broadcast_add(&b)),
            Op::Sub => binary!(a, b, a.broadcast_sub(&b)),
            Op::Mul => binary!(a, b, a.broadcast_mul(&b)),
            Op::Div => binary!(a, b, a.broadcast_div(&b)),
            Op::Powf => {
                let by = f64::from(data[1].f32s()[0]);
                unary!(a, a.powf(by))
            }
            Op::MaxPair => binary!(a, b, a.broadcast_maximum(&b)),
            Op::Neg => unary!(a, a.neg()),
            Op::Recip => unary!(a, a.recip()),
            Op::Sqrt => unary!(a, a.sqrt()),
            Op::Log => unary!(a, a.log()),
            Op::Sin => unary!(a, a.sin()),
            Op::Cos => unary!(a, a.cos()),
            Op::Equal => binary!(a, b, a.broadcast_eq(&b)),
            Op::Lower => binary!(a, b, a.broadcast_lt(&b)),
            Op::LowerEqual => binary!(a, b, a.broadcast_le(&b)),
            Op::BoolAnd => binary!(a, b, a.broadcast_mul(&b)),
            Op::Select => {
                let (c, a, b) = (inputs[0].clone(), inputs[1].clone(), inputs[2].clone());
                one(move || {
                    let shape = out.clone();
                    c.broadcast_as(shape.clone())?.contiguous()?.where_cond(
                        &a.broadcast_as(shape.clone())?.contiguous()?,
                        &b.broadcast_as(shape)?.contiguous()?,
                    )
                })
            }
            Op::Clamp if data[0].dtype == dtype::I64 => {
                // Candle clamps integers against a tensor, made once here.
                let low = Tensor::full(data[1].i64s()[0], inputs[0].shape(), &Device::Cpu)
                    .map_err(fail)?;
                unary!(a, a.maximum(&low))
            }
            Op::Clamp => {
                let low = f64::from(data[1].f32s()[0]);
                let high = data.get(2).map_or(f64::INFINITY, |d| d.f32s()[0].into());
                unary!(a, a.clamp(low, high))
            }
            Op::Cast { to } => match to {
                dtype::F32 => unary!(a, a.to_dtype(DType::F32)),
                dtype::BOOL => {
                    let zero = Tensor::zeros((), inputs[0].dtype(), &Device::Cpu).map_err(fail)?;
                    unary!(a, a.broadcast_ne(&zero))
                }
                _ => return unsupported(),
            },

            Op::Relu => unary!(a, a.relu()),
            Op::Sigmoid => unary!(a, ops::sigmoid(&a)),
            Op::Tanh => unary!(a, a.tanh()),
            Op::Elu { alpha } => unary!(a, a.elu(alpha.into())),
            Op::Gelu => unary!(a, a.gelu_erf()),
            Op::Softmax { axis } => {
                let along = inputs[0].normalize_axis(axis).map_err(fail)?;
                unary!(a, ops::softmax(&a, along))
            }

            Op::MeanDim { axis, keep } | Op::SumDim { axis, keep } => {
                let along = inputs[0].normalize_axis(axis).map_err(fail)?;
                let sums = matches!(scenario.op, Op::SumDim { .. });
                unary!(
                    a,
                    match (sums, keep) {
                        (true, true) => a.sum_keepdim(along),
                        (true, false) => a.sum(along),
                        (false, true) => a.mean_keepdim(along),
                        (false, false) => a.mean(along),
                    }
                )
            }
            Op::Argmin { axis } => {
                let along = inputs[0].normalize_axis(axis).map_err(fail)?;
                unary!(a, a.argmin(along))
            }

            Op::Shape { start, end } => {
                let from = start as usize;
                let to = end.min(data[0].dims.len() as i64) as usize;
                unary!(a, {
                    let part: Vec<i64> = a.dims()[from..to].iter().map(|d| *d as i64).collect();
                    let length = part.len();
                    Tensor::from_vec(part, length, &Device::Cpu)
                })
            }
            Op::Reshape => unary!(a, a.reshape(out.clone())),
            Op::Squeeze { axis } => unary!(a, a.squeeze(axis as usize)),
            Op::Unsqueeze { axis } => unary!(a, a.unsqueeze(axis as usize)),
            Op::Permute { order } => {
                let order: Vec<usize> = order.iter().map(|d| *d as usize).collect();
                unary!(a, a.permute(order.clone())?.contiguous())
            }
            Op::Expand => unary!(a, a.broadcast_as(out.clone())?.contiguous()),
            Op::Repeat => {
                let times = data[1].usizes();
                unary!(a, a.repeat(times.clone()))
            }
            Op::Slice { axis, start, end } => {
                let along = inputs[0].normalize_axis(axis).map_err(fail)?;
                let (start, length) = (start as usize, (end - start) as usize);
                unary!(a, a.narrow(along, start, length)?.contiguous())
            }
            Op::Pad {
                mode: pad_mode::EDGE,
                before,
                after,
            } => unary!(a, a.pad_with_same(2, before as usize, after as usize)),
            Op::Pad { .. } => return unsupported(),
            Op::Cat { axis } => {
                let along = inputs[0].normalize_axis(axis).map_err(fail)?;
                one(move || Tensor::cat(&inputs, along))
            }
            Op::Split { axis, parts } => {
                let a = first(&inputs);
                Prepared::new(
                    move || {
                        a.chunk(parts, axis as usize)
                            .and_then(|out| {
                                out.iter()
                                    .map(Tensor::contiguous)
                                    .collect::<CandleResult<Vec<_>>>()
                            })
                            .map_err(fail)
                    },
                    |out| out.iter().map(read).collect(),
                )
            }

            Op::Take { axis } => {
                let along = axis as usize;
                let ids = inputs[1]
                    .reshape(count(&data[1].dims) as usize)
                    .map_err(fail)?;
                let a = first(&inputs);
                one(move || a.index_select(&ids, along)?.reshape(out.clone()))
            }
            Op::Range if data[0].dtype == dtype::I64 => {
                let [start, limit, step] = [0, 1, 2].map(|i| data[i].i64s()[0]);
                one(move || Tensor::arange_step(start, limit, step, &Device::Cpu))
            }
            Op::Range => {
                let [start, limit, step] = [0, 1, 2].map(|i| data[i].f32s()[0]);
                one(move || Tensor::arange_step(start, limit, step, &Device::Cpu))
            }
            Op::Full { value } => {
                let dims = data[0].usizes();
                one(move || Tensor::full(value, dims.clone(), &Device::Cpu))
            }

            Op::Matmul => binary!(a, b, a.broadcast_matmul(&b)),
            Op::Conv {
                stride,
                pads,
                dilation,
            } => {
                let (a, weight) = (inputs[0].clone(), inputs[1].clone());
                let bias = inputs[2]
                    .reshape((1, data[2].dims[0] as usize, 1))
                    .map_err(fail)?;
                let (before, after) = (pads[0] as usize, pads[1] as usize);
                one(move || {
                    // Candle only pads both ends alike.
                    let (a, padding) = if before == after {
                        (a.clone(), before)
                    } else {
                        (a.pad_with_zeros(2, before, after)?, 0)
                    };
                    a.conv1d(&weight, padding, stride as usize, dilation as usize, 1)?
                        .broadcast_add(&bias)
                })
            }
            Op::ConvTranspose { stride } => {
                let (a, weight) = (inputs[0].clone(), inputs[1].clone());
                let bias = inputs[2]
                    .reshape((1, data[2].dims[0] as usize, 1))
                    .map_err(fail)?;
                one(move || {
                    a.conv_transpose1d(&weight, 0, 0, stride as usize, 1, 1)?
                        .broadcast_add(&bias)
                })
            }
            Op::LayerNorm { epsilon } => {
                let (a, scale, bias) = (inputs[0].clone(), inputs[1].clone(), inputs[2].clone());
                one(move || ops::layer_norm(&a, &scale, &bias, epsilon))
            }

            _ => return unsupported(),
        })
    }
}
