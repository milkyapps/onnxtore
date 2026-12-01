//! Element-wise operators, with numpy style broadcasting. Half precision floats
//! are computed in `f32`.

use std::sync::Arc;

use half::{bf16, f16};

use super::reshape::broadcast_to;
use super::{Result, broadcast_dims, broadcast_strides, cast, length};
use crate::{Tensor, dtype, element_size};

fn same_type(a: &Tensor, b: &Tensor) -> Result<()> {
    if a.dtype != b.dtype {
        return Err(format!("element types {} and {} differ", a.dtype, b.dtype));
    }
    Ok(())
}

/// Applies `op` to every pair of elements after broadcasting. `a` has `A` byte
/// elements, `b` has `B`, and the result has `O` byte elements of type `result`.
fn zip_broadcast<const A: usize, const B: usize, const O: usize>(
    a: &Tensor,
    b: &Tensor,
    result: i32,
    op: impl Fn([u8; A], [u8; B]) -> [u8; O],
) -> Result<Tensor> {
    let dims = broadcast_dims(&a.dims, &b.dims)?;
    let (left, _) = a.data.as_chunks::<A>();
    let (right, _) = b.data.as_chunks::<B>();
    let count = length(&dims);
    let mut data = Vec::with_capacity(count * O);
    if a.dims == b.dims {
        for (x, y) in left.iter().zip(right) {
            data.extend_from_slice(&op(*x, *y));
        }
    } else {
        let left_strides = broadcast_strides(&a.dims, &dims);
        let right_strides = broadcast_strides(&b.dims, &dims);
        let mut index = vec![0; dims.len()];
        let (mut i, mut j) = (0, 0);
        for _ in 0..count {
            data.extend_from_slice(&op(left[i], right[j]));
            // Advance the multi-index, last dimension first.
            for d in (0..dims.len()).rev() {
                index[d] += 1;
                i += left_strides[d];
                j += right_strides[d];
                if index[d] < dims[d] {
                    break;
                }
                index[d] = 0;
                i -= left_strides[d] * dims[d] as usize;
                j -= right_strides[d] * dims[d] as usize;
            }
        }
    }
    Ok(Tensor {
        dtype: result,
        dims,
        data: Arc::new(data),
    })
}

/// An element-wise arithmetic operator with broadcasting. Half precision floats
/// are computed in `f32`.
macro_rules! arithmetic {
    ($(#[$doc:meta])* $name:ident, $op:tt, $integer:ident) => {
        $(#[$doc])*
        pub fn $name(a: &Tensor, b: &Tensor) -> Result<Tensor> {
            same_type(a, b)?;
            macro_rules! with {
                ($type:ty, $apply:expr) => {
                    zip_broadcast(a, b, a.dtype, |x, y| {
                        let apply: fn($type, $type) -> $type = $apply;
                        apply(<$type>::from_le_bytes(x), <$type>::from_le_bytes(y)).to_le_bytes()
                    })
                };
            }
            match a.dtype {
                dtype::F32 => with!(f32, |x, y| x $op y),
                dtype::F64 => with!(f64, |x, y| x $op y),
                dtype::F16 => with!(f16, |x, y| f16::from_f32(x.to_f32() $op y.to_f32())),
                dtype::BF16 => with!(bf16, |x, y| bf16::from_f32(x.to_f32() $op y.to_f32())),
                dtype::I8 => with!(i8, i8::$integer),
                dtype::I16 => with!(i16, i16::$integer),
                dtype::I32 => with!(i32, i32::$integer),
                dtype::I64 => with!(i64, i64::$integer),
                dtype::U8 => with!(u8, u8::$integer),
                dtype::U16 => with!(u16, u16::$integer),
                dtype::U32 => with!(u32, u32::$integer),
                dtype::U64 => with!(u64, u64::$integer),
                other => Err(format!("no arithmetic for element type {other}")),
            }
        }
    };
}

arithmetic!(
    /// ONNX `Add`. Integers wrap on overflow.
    add, +, wrapping_add
);
arithmetic!(
    /// ONNX `Sub`. Integers wrap on overflow.
    sub, -, wrapping_sub
);
arithmetic!(
    /// ONNX `Mul`. Integers wrap on overflow.
    mul, *, wrapping_mul
);
arithmetic!(
    /// The quotient, with integers truncated toward zero. Not for integers
    /// divided by zero: use [`div`].
    quotient, /, wrapping_div
);

/// ONNX `Div`. Dividing an integer by zero is an error.
pub fn div(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let integer = !matches!(b.dtype, dtype::F32 | dtype::F64 | dtype::F16 | dtype::BF16);
    let empty = broadcast_dims(&a.dims, &b.dims)?.contains(&0);
    if let Some(size) = element_size(b.dtype)
        && integer
        && !empty
        && b.data.chunks_exact(size).any(|v| v.iter().all(|b| *b == 0))
    {
        return Err("integer division by zero".into());
    }
    quotient(a, b)
}

/// Applies a function to every element of a float tensor, computing half
/// precision in `f32`.
macro_rules! map_floats {
    ($input:ident, |$x:ident| $apply:expr) => {{
        macro_rules! with {
            ($type:ty, $widen:expr, $narrow:expr) => {{
                let (values, _) = $input.data.as_chunks();
                values
                    .iter()
                    .flat_map(|v| {
                        let $x = $widen(<$type>::from_le_bytes(*v));
                        $narrow($apply).to_le_bytes()
                    })
                    .collect::<Vec<u8>>()
            }};
        }
        let data = match $input.dtype {
            dtype::F32 => with!(f32, std::convert::identity, std::convert::identity),
            dtype::F64 => with!(f64, std::convert::identity, std::convert::identity),
            dtype::F16 => with!(f16, f16::to_f32, f16::from_f32),
            dtype::BF16 => with!(bf16, bf16::to_f32, bf16::from_f32),
            other => return Err(format!("expected floats, found element type {other}")),
        };
        Ok(Tensor {
            dtype: $input.dtype,
            dims: $input.dims.clone(),
            data: Arc::new(data),
        })
    }};
}

/// ONNX `Sigmoid`.
pub fn sigmoid(input: &Tensor) -> Result<Tensor> {
    map_floats!(input, |x| 1.0 / (1.0 + (-x).exp()))
}

/// `value` times `factor`, in the precision of `value`.
fn scaled<T: From<f32> + std::ops::Mul<T, Output = T>>(value: T, factor: f32) -> T {
    value * T::from(factor)
}

/// ONNX `Elu`: `x`, or `alpha * (exp(x) - 1)` where `x` is negative.
pub fn elu(input: &Tensor, alpha: f32) -> Result<Tensor> {
    map_floats!(input, |x| if x < 0.0 {
        scaled(x.exp_m1(), alpha)
    } else {
        x
    })
}

/// ONNX `Sqrt`.
pub fn sqrt(input: &Tensor) -> Result<Tensor> {
    map_floats!(input, |x| x.sqrt())
}

/// ONNX `Log`, the natural logarithm.
pub fn log(input: &Tensor) -> Result<Tensor> {
    map_floats!(input, |x| x.ln())
}

/// ONNX `Sin`.
pub fn sin(input: &Tensor) -> Result<Tensor> {
    map_floats!(input, |x| x.sin())
}

/// ONNX `Cos`.
pub fn cos(input: &Tensor) -> Result<Tensor> {
    map_floats!(input, |x| x.cos())
}

/// ONNX `Tanh`.
pub fn tanh(input: &Tensor) -> Result<Tensor> {
    map_floats!(input, |x| x.tanh())
}

/// ONNX `Reciprocal`.
pub fn recip(input: &Tensor) -> Result<Tensor> {
    map_floats!(input, |x| x.recip())
}

/// Applies a function to every element of a signed integer tensor.
macro_rules! map_signed {
    ($input:ident, |$x:ident| $apply:expr) => {{
        macro_rules! with {
            ($type:ty) => {{
                let (values, _) = $input.data.as_chunks();
                values
                    .iter()
                    .flat_map(|v| {
                        let $x = <$type>::from_le_bytes(*v);
                        $apply.to_le_bytes()
                    })
                    .collect::<Vec<u8>>()
            }};
        }
        let data = match $input.dtype {
            dtype::I8 => with!(i8),
            dtype::I16 => with!(i16),
            dtype::I32 => with!(i32),
            dtype::I64 => with!(i64),
            other => return Err(format!("not defined for element type {other}")),
        };
        Ok(Tensor {
            dtype: $input.dtype,
            dims: $input.dims.clone(),
            data: Arc::new(data),
        })
    }};
}

fn is_float(kind: i32) -> bool {
    matches!(kind, dtype::F32 | dtype::F64 | dtype::F16 | dtype::BF16)
}

/// ONNX `Neg`. The smallest integer stays as it is.
pub fn neg(input: &Tensor) -> Result<Tensor> {
    if is_float(input.dtype) {
        map_floats!(input, |x| -x)
    } else {
        map_signed!(input, |x| x.wrapping_neg())
    }
}

/// ONNX `Relu`: negative values become zero, `NaN` stays.
pub fn relu(input: &Tensor) -> Result<Tensor> {
    match input.dtype {
        // Unsigned values are never negative.
        dtype::U8 | dtype::U16 | dtype::U32 | dtype::U64 => Ok(Tensor {
            dtype: input.dtype,
            dims: input.dims.clone(),
            data: input.data.clone(),
        }),
        kind if is_float(kind) => map_floats!(input, |x| if x < 0.0 { 0.0 } else { x }),
        _ => map_signed!(input, |x| x.max(0)),
    }
}

/// ONNX `Pow`: `base` to the power of `exponent`, which may have another type.
/// The result has the type of `base`; out of range integers saturate.
pub fn powf(base: &Tensor, exponent: &Tensor) -> Result<Tensor> {
    // `f32` and `f16` exponents keep a single precision computation; any other
    // exponent is used in double precision.
    let single = matches!(exponent.dtype, dtype::F32 | dtype::F16 | dtype::BF16);
    let exponent = cast(exponent, dtype::F64)?;
    macro_rules! with {
        ($type:ty, $power:expr) => {
            zip_broadcast(base, &exponent, base.dtype, |x, y| {
                let power: fn($type, f64, bool) -> $type = $power;
                power(<$type>::from_le_bytes(x), f64::from_le_bytes(y), single).to_le_bytes()
            })
        };
    }
    macro_rules! integer {
        ($type:ty) => {
            with!($type, |x, y, _| (x as f64).powf(y) as $type)
        };
    }
    fn narrow(x: f32, y: f64, single: bool) -> f32 {
        if single {
            x.powf(y as f32)
        } else {
            f64::from(x).powf(y) as f32
        }
    }
    match base.dtype {
        dtype::F32 => with!(f32, narrow),
        dtype::F64 => with!(f64, |x, y, _| x.powf(y)),
        dtype::F16 => with!(f16, |x, y, s| f16::from_f32(narrow(x.to_f32(), y, s))),
        dtype::BF16 => with!(bf16, |x, y, s| bf16::from_f32(narrow(x.to_f32(), y, s))),
        dtype::I8 => integer!(i8),
        dtype::I16 => integer!(i16),
        dtype::I32 => integer!(i32),
        dtype::I64 => integer!(i64),
        dtype::U8 => integer!(u8),
        dtype::U16 => integer!(u16),
        dtype::U32 => integer!(u32),
        dtype::U64 => integer!(u64),
        other => Err(format!("no power of element type {other}")),
    }
}

/// An element-wise comparison of two tensors of one type, giving booleans.
macro_rules! comparison {
    ($(#[$doc:meta])* $name:ident, $op:tt) => {
        $(#[$doc])*
        pub fn $name(a: &Tensor, b: &Tensor) -> Result<Tensor> {
            same_type(a, b)?;
            macro_rules! with {
                ($type:ty) => {
                    zip_broadcast(a, b, dtype::BOOL, |x, y| {
                        [u8::from(<$type>::from_le_bytes(x) $op <$type>::from_le_bytes(y))]
                    })
                };
            }
            match a.dtype {
                dtype::F32 => with!(f32),
                dtype::F64 => with!(f64),
                dtype::F16 => with!(f16),
                dtype::BF16 => with!(bf16),
                dtype::I8 => with!(i8),
                dtype::I16 => with!(i16),
                dtype::I32 => with!(i32),
                dtype::I64 => with!(i64),
                dtype::U8 | dtype::BOOL => with!(u8),
                dtype::U16 => with!(u16),
                dtype::U32 => with!(u32),
                dtype::U64 => with!(u64),
                other => Err(format!("cannot compare element type {other}")),
            }
        }
    };
}

comparison!(
    /// ONNX `Equal`.
    equal, ==
);
comparison!(
    /// ONNX `Less`.
    lower, <
);
comparison!(
    /// ONNX `LessOrEqual`.
    lower_equal, <=
);

/// ONNX `And`.
pub fn bool_and(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if a.dtype != dtype::BOOL || b.dtype != dtype::BOOL {
        return Err("expected booleans".into());
    }
    zip_broadcast(a, b, dtype::BOOL, |x: [u8; 1], y: [u8; 1]| {
        [u8::from(x[0] != 0 && y[0] != 0)]
    })
}

/// ONNX `Max` of two tensors. `NaN` in either gives `NaN`.
pub fn max_pair(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    same_type(a, b)?;
    macro_rules! with {
        ($type:ty, $larger:expr) => {
            zip_broadcast(a, b, a.dtype, |x, y| {
                let larger: fn($type, $type) -> $type = $larger;
                larger(<$type>::from_le_bytes(x), <$type>::from_le_bytes(y)).to_le_bytes()
            })
        };
    }
    macro_rules! float {
        ($type:ty) => {
            // Comparisons with `NaN` are false, so it is picked from either side.
            with!($type, |x, y| if x.is_nan() || x > y { x } else { y })
        };
    }
    match a.dtype {
        dtype::F32 => float!(f32),
        dtype::F64 => float!(f64),
        dtype::F16 => float!(f16),
        dtype::BF16 => float!(bf16),
        dtype::I8 => with!(i8, Ord::max),
        dtype::I16 => with!(i16, Ord::max),
        dtype::I32 => with!(i32, Ord::max),
        dtype::I64 => with!(i64, Ord::max),
        dtype::U8 => with!(u8, Ord::max),
        dtype::U16 => with!(u16, Ord::max),
        dtype::U32 => with!(u32, Ord::max),
        dtype::U64 => with!(u64, Ord::max),
        other => Err(format!("no maximum for element type {other}")),
    }
}

/// ONNX `Where`: `on_true` where `condition` holds, else `on_false`, all three
/// broadcast together.
pub fn select(condition: &Tensor, on_true: &Tensor, on_false: &Tensor) -> Result<Tensor> {
    if condition.dtype != dtype::BOOL {
        return Err("the condition must be boolean".into());
    }
    same_type(on_true, on_false)?;
    let size = element_size(on_true.dtype).ok_or("unknown element type")?;
    let dims = broadcast_dims(
        &broadcast_dims(&condition.dims, &on_true.dims)?,
        &on_false.dims,
    )?;
    let flags = broadcast_to(condition, 1, &dims);
    let yes = broadcast_to(on_true, size, &dims);
    let no = broadcast_to(on_false, size, &dims);
    let mut data = Vec::with_capacity(length(&dims) * size);
    for (i, flag) in flags.iter().enumerate() {
        let from = if *flag != 0 { &yes } else { &no };
        data.extend_from_slice(&from[i * size..(i + 1) * size]);
    }
    Ok(Tensor {
        dtype: on_true.dtype,
        dims,
        data: Arc::new(data),
    })
}
