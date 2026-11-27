//! Tensors that belong to no library: every backend loads the same bytes.

use runtime::{dtype, element_size};

/// A tensor in host memory.
#[derive(Clone)]
pub struct Data {
    /// An element type code of the runtime, which is ONNX's.
    pub dtype: i32,
    pub dims: Vec<i64>,
    /// Little-endian, row-major, one byte per boolean.
    pub bytes: Vec<u8>,
}

impl Data {
    pub fn new(dtype: i32, dims: &[i64], bytes: Vec<u8>) -> Self {
        let size = element_size(dtype).expect("a known element type");
        assert_eq!(bytes.len(), count(dims) as usize * size);
        Self {
            dtype,
            dims: dims.to_vec(),
            bytes,
        }
    }

    pub fn zeros(dtype: i32, dims: &[i64]) -> Self {
        let size = element_size(dtype).expect("a known element type");
        Self::new(dtype, dims, vec![0; count(dims) as usize * size])
    }

    pub fn f32s(&self) -> Vec<f32> {
        assert_eq!(self.dtype, dtype::F32);
        let (values, _) = self.bytes.as_chunks();
        values.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }

    pub fn i64s(&self) -> Vec<i64> {
        assert_eq!(self.dtype, dtype::I64);
        let (values, _) = self.bytes.as_chunks();
        values.iter().map(|b| i64::from_le_bytes(*b)).collect()
    }

    pub fn usizes(&self) -> Vec<usize> {
        self.i64s().into_iter().map(|v| v as usize).collect()
    }

    /// Every element as a number, to compare results.
    pub fn numbers(&self) -> Result<Vec<f64>, String> {
        macro_rules! read {
            ($type:ty) => {
                self.bytes
                    .chunks_exact(size_of::<$type>())
                    .map(|b| <$type>::from_le_bytes(b.try_into().unwrap()) as f64)
                    .collect()
            };
        }
        Ok(match self.dtype {
            dtype::F32 => read!(f32),
            dtype::F64 => read!(f64),
            dtype::I64 => read!(i64),
            dtype::I32 => read!(i32),
            dtype::U32 => read!(u32),
            dtype::U64 => read!(u64),
            dtype::U8 | dtype::BOOL => read!(u8),
            dtype::I8 => read!(i8),
            other => return Err(format!("cannot compare element type {other}")),
        })
    }
}

pub fn count(dims: &[i64]) -> u64 {
    dims.iter().map(|d| *d as u64).product()
}

pub fn float(value: f32) -> Data {
    Data::new(dtype::F32, &[], value.to_le_bytes().to_vec())
}

pub fn longs(dims: &[i64], values: &[i64]) -> Data {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    Data::new(dtype::I64, dims, bytes)
}

/// A scalar `i64`.
pub fn long(value: i64) -> Data {
    longs(&[], &[value])
}

/// A vector of `i64`, as shapes, axes and slice bounds are.
pub fn vector(values: &[i64]) -> Data {
    longs(&[values.len() as i64], values)
}

/// Pseudo-random tensors (SplitMix64). A scenario always gets the same ones,
/// whatever else runs.
pub struct Gen(u64);

impl Gen {
    pub fn new(name: &str) -> Self {
        // FNV-1a.
        Self(name.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        }))
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    /// `f32` values spread evenly over `low..high`.
    pub fn uniform(&mut self, dims: &[i64], low: f32, high: f32) -> Data {
        let bytes = (0..count(dims))
            .flat_map(|_| {
                let unit = (self.next() >> 40) as f32 / (1u64 << 24) as f32;
                (low + unit * (high - low)).to_le_bytes()
            })
            .collect();
        Data::new(dtype::F32, dims, bytes)
    }

    /// Activations: `f32` in `-3..3`.
    pub fn floats(&mut self, dims: &[i64]) -> Data {
        self.uniform(dims, -3.0, 3.0)
    }

    /// Strictly positive `f32`, for roots, logarithms and divisors.
    pub fn positive(&mut self, dims: &[i64]) -> Data {
        self.uniform(dims, 1e-3, 4.0)
    }

    /// Random `i64` values in `0..below`, such as token ids.
    pub fn indices(&mut self, dims: &[i64], below: u64) -> Data {
        let values: Vec<i64> = (0..count(dims))
            .map(|_| (self.next() % below) as i64)
            .collect();
        longs(dims, &values)
    }

    pub fn bools(&mut self, dims: &[i64]) -> Data {
        let bytes = (0..count(dims)).map(|_| (self.next() & 1) as u8).collect();
        Data::new(dtype::BOOL, dims, bytes)
    }

    /// Random bytes, such as packed quantized weights.
    pub fn bytes(&mut self, dims: &[i64]) -> Data {
        let bytes = (0..count(dims))
            .map(|_| (self.next() >> 56) as u8)
            .collect();
        Data::new(dtype::U8, dims, bytes)
    }
}
