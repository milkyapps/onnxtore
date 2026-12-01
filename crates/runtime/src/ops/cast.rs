//! ONNX `Cast` and `Clip`.

use std::sync::Arc;

use half::{bf16, f16};

use super::Result;
use crate::{Tensor, dtype, element_size};

/// Any element, held without loss.
enum Value {
    /// Integers and booleans.
    Int(i128),
    Float(f64),
}

fn read(kind: i32, bytes: &[u8]) -> Result<Value> {
    macro_rules! get {
        ($type:ty) => {
            <$type>::from_le_bytes(bytes.try_into().unwrap())
        };
    }
    Ok(match kind {
        dtype::F32 => Value::Float(get!(f32).into()),
        dtype::F64 => Value::Float(get!(f64)),
        dtype::F16 => Value::Float(get!(f16).into()),
        dtype::BF16 => Value::Float(get!(bf16).into()),
        dtype::BOOL => Value::Int(i128::from(bytes[0] != 0)),
        dtype::I8 => Value::Int(get!(i8).into()),
        dtype::I16 => Value::Int(get!(i16).into()),
        dtype::I32 => Value::Int(get!(i32).into()),
        dtype::I64 => Value::Int(get!(i64).into()),
        dtype::U8 => Value::Int(get!(u8).into()),
        dtype::U16 => Value::Int(get!(u16).into()),
        dtype::U32 => Value::Int(get!(u32).into()),
        dtype::U64 => Value::Int(get!(u64).into()),
        other => return Err(format!("unknown element type {other}")),
    })
}

fn write(kind: i32, value: Value, out: &mut Vec<u8>) -> Result<()> {
    // Between integers the high bits are dropped. A float too large for an
    // integer, which ONNX leaves undefined, saturates.
    macro_rules! number {
        ($type:ty) => {
            out.extend_from_slice(
                &match value {
                    Value::Int(i) => i as $type,
                    Value::Float(f) => f as $type,
                }
                .to_le_bytes(),
            )
        };
    }
    macro_rules! half {
        ($type:ty) => {{
            let wide = match value {
                Value::Int(i) => i as f64,
                Value::Float(f) => f,
            };
            out.extend_from_slice(&<$type>::from_f64(wide).to_le_bytes())
        }};
    }
    match kind {
        dtype::F32 => number!(f32),
        dtype::F64 => number!(f64),
        dtype::F16 => half!(f16),
        dtype::BF16 => half!(bf16),
        dtype::BOOL => out.push(u8::from(match value {
            Value::Int(i) => i != 0,
            Value::Float(f) => f != 0.0,
        })),
        dtype::I8 => number!(i8),
        dtype::I16 => number!(i16),
        dtype::I32 => number!(i32),
        dtype::I64 => number!(i64),
        dtype::U8 => number!(u8),
        dtype::U16 => number!(u16),
        dtype::U32 => number!(u32),
        dtype::U64 => number!(u64),
        other => return Err(format!("unknown element type {other}")),
    }
    Ok(())
}

/// ONNX `Cast`.
pub fn cast(input: &Tensor, to: i32) -> Result<Tensor> {
    let from = element_size(input.dtype).ok_or("unknown element type")?;
    let size = element_size(to).ok_or("unknown target type")?;
    let data = if to == input.dtype {
        input.data.clone()
    } else {
        let mut out = Vec::with_capacity(input.data.len() / from * size);
        for element in input.data.chunks_exact(from) {
            write(to, read(input.dtype, element)?, &mut out)?;
        }
        Arc::new(out)
    };
    Ok(Tensor {
        dtype: to,
        dims: input.dims.clone(),
        data,
    })
}

/// ONNX `Clip`: `min(max(input, low), high)`. `NaN` stays `NaN`.
pub fn clamp(input: &Tensor, low: Option<&Tensor>, high: Option<&Tensor>) -> Result<Tensor> {
    let kind = input.dtype;
    let size = element_size(kind).ok_or("unknown element type")?;
    let scalar = |bound: Option<&Tensor>| match bound {
        None => Ok(None),
        Some(t) if t.dtype == kind && t.data.len() == size => Ok(Some(t.data.clone())),
        Some(_) => Err("bounds must be scalars of the input's type".to_string()),
    };
    let (low, high) = (scalar(low)?, scalar(high)?);
    macro_rules! with {
        ($type:ty) => {{
            let value = |b: &[u8]| <$type>::from_le_bytes(b.try_into().unwrap());
            let low = low.as_deref().map(|b| value(b));
            let high = high.as_deref().map(|b| value(b));
            input
                .data
                .chunks_exact(size)
                .flat_map(|element| {
                    let mut x = value(element);
                    if let Some(low) = low
                        && x < low
                    {
                        x = low;
                    }
                    if let Some(high) = high
                        && high < x
                    {
                        x = high;
                    }
                    x.to_le_bytes()
                })
                .collect::<Vec<u8>>()
        }};
    }
    let data = match kind {
        dtype::F32 => with!(f32),
        dtype::F64 => with!(f64),
        dtype::F16 => with!(f16),
        dtype::BF16 => with!(bf16),
        dtype::I8 => with!(i8),
        dtype::I16 => with!(i16),
        dtype::I32 => with!(i32),
        dtype::I64 => with!(i64),
        dtype::U8 => with!(u8),
        dtype::U16 => with!(u16),
        dtype::U32 => with!(u32),
        dtype::U64 => with!(u64),
        other => return Err(format!("cannot clamp element type {other}")),
    };
    Ok(Tensor {
        dtype: kind,
        dims: input.dims.clone(),
        data: Arc::new(data),
    })
}
