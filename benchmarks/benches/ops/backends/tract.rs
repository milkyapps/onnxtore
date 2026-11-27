//! tract: each scenario is an ONNX model of one node, optimized by tract.

use std::cell::RefCell;
use std::rc::Rc;

use runtime::dtype;
use tract_onnx::prelude::*;

use super::{Backend, Prepared, Result, onnx, unsupported};
use crate::data::Data;
use crate::scenario::{Op, Scenario};

fn fail<E: std::fmt::Display>(error: E) -> String {
    // The first line: tract's errors carry long chains of context.
    format!("{error:#}")
        .lines()
        .next()
        .unwrap_or_default()
        .chars()
        .take(200)
        .collect()
}

fn element(code: i32) -> Result<DatumType> {
    Ok(match code {
        dtype::F32 => DatumType::F32,
        dtype::I64 => DatumType::I64,
        dtype::U8 => DatumType::U8,
        dtype::BOOL => DatumType::Bool,
        other => return Err(format!("element type {other}")),
    })
}

fn tensor(data: &Data) -> Result<Tensor> {
    let shape: Vec<usize> = data.dims.iter().map(|d| *d as usize).collect();
    // SAFETY: booleans are held as bytes that are 0 or 1, and the other types
    // take any bytes.
    unsafe { Tensor::from_raw_dt(element(data.dtype)?, &shape, &data.bytes) }.map_err(fail)
}

fn read(out: &Tensor) -> Result<Data> {
    let code = match out.datum_type() {
        DatumType::F32 => dtype::F32,
        DatumType::I64 => dtype::I64,
        DatumType::U8 => dtype::U8,
        DatumType::Bool => dtype::BOOL,
        other => return Err(format!("cannot read {other:?}")),
    };
    let dims: Vec<i64> = out.shape().iter().map(|d| *d as i64).collect();
    Ok(Data::new(code, &dims, out.as_bytes().to_vec()))
}

pub struct Tract;

impl Backend for Tract {
    fn name(&self) -> &'static str {
        "tract"
    }

    fn prepare(&self, scenario: &Scenario, data: &[Data], expected: &[Data]) -> Result<Prepared> {
        match scenario.op {
            Op::TensorNew | Op::Constant => {
                let source = data[0].clone();
                return Ok(Prepared::new(
                    move || tensor(&source),
                    |out| Ok(vec![read(&out)?]),
                ));
            }
            Op::TensorRead => {
                let value = tensor(&data[0])?;
                let like = data[0].clone();
                let buffer = Rc::new(RefCell::new(vec![0u8; like.bytes.len()]));
                let filled = buffer.clone();
                return Ok(Prepared::new(
                    move || {
                        filled.borrow_mut().copy_from_slice(value.as_bytes());
                        Ok(())
                    },
                    move |()| {
                        let bytes = buffer.borrow().clone();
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
        let plan = tract_onnx::onnx()
            .model_for_read(&mut &model.bytes[..])
            .map_err(fail)?
            .into_optimized()
            .map_err(fail)?
            .into_runnable()
            .map_err(fail)?;
        let inputs = model
            .inputs
            .iter()
            .map(|i| tensor(&data[*i]).map(TValue::from))
            .collect::<Result<TVec<_>>>()?;
        let state = RefCell::new(plan.spawn().map_err(fail)?);
        Ok(Prepared::new(
            move || state.borrow_mut().run(inputs.clone()).map_err(fail),
            |out: TVec<TValue>| out.iter().map(|value| read(value)).collect(),
        ))
    }
}
