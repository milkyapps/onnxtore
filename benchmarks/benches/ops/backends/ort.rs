//! ONNX Runtime, through `ort`: each scenario is a model of one node.

use std::cell::RefCell;
use std::rc::Rc;

use ort::environment::Environment;
use ort::session::{Session, SessionInputValue, SessionInputs};
use ort::value::{DynValue, Tensor, TensorElementType, ValueType};
use runtime::dtype;

use super::{Backend, Prepared, Result, onnx, unsupported};
use crate::data::Data;
use crate::scenario::{Op, Scenario};

fn fail<E: std::fmt::Display>(error: E) -> String {
    error.to_string()
}

fn tensor(data: &Data) -> Result<DynValue> {
    let shape = data.dims.clone();
    Ok(match data.dtype {
        dtype::F32 => Tensor::from_array((shape, data.f32s()))
            .map_err(fail)?
            .into_dyn(),
        dtype::I64 => Tensor::from_array((shape, data.i64s()))
            .map_err(fail)?
            .into_dyn(),
        dtype::U8 => Tensor::from_array((shape, data.bytes.clone()))
            .map_err(fail)?
            .into_dyn(),
        dtype::BOOL => {
            let values: Vec<bool> = data.bytes.iter().map(|b| *b != 0).collect();
            Tensor::from_array((shape, values))
                .map_err(fail)?
                .into_dyn()
        }
        other => return Err(format!("element type {other}")),
    })
}

fn read(value: &DynValue) -> Result<Data> {
    let ValueType::Tensor { ty, .. } = value.dtype() else {
        return Err("a result that is not a tensor".into());
    };
    macro_rules! values {
        ($type:ty, $code:expr, $bytes:expr) => {{
            let (shape, values) = value.try_extract_tensor::<$type>().map_err(fail)?;
            let dims: Vec<i64> = shape.iter().copied().collect();
            Data::new($code, &dims, values.iter().flat_map($bytes).collect())
        }};
    }
    Ok(match ty {
        TensorElementType::Float32 => values!(f32, dtype::F32, |v| v.to_le_bytes()),
        TensorElementType::Int64 => values!(i64, dtype::I64, |v| v.to_le_bytes()),
        TensorElementType::Uint8 => values!(u8, dtype::U8, |v| v.to_le_bytes()),
        TensorElementType::Bool => values!(bool, dtype::BOOL, |v| [u8::from(*v)]),
        other => return Err(format!("cannot read {other:?}")),
    })
}

pub struct Ort {
    environment: Result<Environment>,
    threads: usize,
}

impl Ort {
    pub fn new(threads: usize) -> Self {
        let environment = ort::init().with_telemetry(false).build().map_err(fail);
        Self {
            environment,
            threads,
        }
    }

    fn session(&self, model: &[u8]) -> Result<Session> {
        let environment = self.environment.as_ref().map_err(Clone::clone)?;
        let mut builder = Session::builder(environment)
            .map_err(fail)?
            .with_intra_threads(self.threads)
            .map_err(fail)?
            .with_inter_threads(1)
            .map_err(fail)?;
        builder.commit_from_memory(model).map_err(fail)
    }
}

impl Backend for Ort {
    fn name(&self) -> &'static str {
        "ort"
    }

    fn prepare(&self, scenario: &Scenario, data: &[Data], expected: &[Data]) -> Result<Prepared> {
        match scenario.op {
            Op::TensorNew | Op::Constant => {
                let source = data[0].clone();
                // The values are converted once, so only the copy is measured.
                return Ok(match source.dtype {
                    dtype::I64 => {
                        let values = source.i64s();
                        Prepared::new(
                            move || {
                                Tensor::from_array((source.dims.clone(), values.clone()))
                                    .map(Tensor::into_dyn)
                                    .map_err(fail)
                            },
                            |out| Ok(vec![read(&out)?]),
                        )
                    }
                    _ => {
                        let values = source.f32s();
                        Prepared::new(
                            move || {
                                Tensor::from_array((source.dims.clone(), values.clone()))
                                    .map(Tensor::into_dyn)
                                    .map_err(fail)
                            },
                            |out| Ok(vec![read(&out)?]),
                        )
                    }
                });
            }
            Op::TensorRead => {
                let value = tensor(&data[0])?;
                let like = data[0].clone();
                let buffer = Rc::new(RefCell::new(vec![0.0f32; like.bytes.len() / 4]));
                let filled = buffer.clone();
                return Ok(Prepared::new(
                    move || {
                        let (_, values) = value.try_extract_tensor::<f32>().map_err(fail)?;
                        filled.borrow_mut().copy_from_slice(values);
                        Ok(())
                    },
                    move |()| {
                        let bytes = buffer
                            .borrow()
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect();
                        Ok(vec![Data::new(like.dtype, &like.dims, bytes)])
                    },
                ));
            }
            _ => {}
        }
        if expected.is_empty() {
            return unsupported();
        }

        let model = onnx::build(scenario.op, data, expected)?;
        let session = Rc::new(RefCell::new(self.session(&model.bytes)?));
        let inputs = model
            .inputs
            .iter()
            .map(|i| tensor(&data[*i]).map(SessionInputValue::from))
            .collect::<Result<Vec<_>>>()?;
        let inputs = Rc::new(inputs);
        let outputs = expected.len();

        // The results borrow the session, so they are dropped here, and read by
        // running once more.
        let run = {
            let (session, inputs) = (session.clone(), inputs.clone());
            move || {
                let mut session = session.borrow_mut();
                let results = session
                    .run(SessionInputs::<0>::from(&inputs[..]))
                    .map_err(fail)?;
                std::hint::black_box(results.len());
                Ok(())
            }
        };
        let read_all = move |()| {
            let mut session = session.borrow_mut();
            let mut results = session
                .run(SessionInputs::<0>::from(&inputs[..]))
                .map_err(fail)?;
            (0..outputs)
                .map(|i| {
                    let value = results
                        .remove(format!("o{i}"))
                        .ok_or("a result is missing")?;
                    read(&value)
                })
                .collect()
        };
        Ok(Prepared::new(run, read_all))
    }
}
