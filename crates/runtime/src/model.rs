//! Calling compiled models from Rust, for drivers that run more than one.

use std::sync::Arc;

use crate::driver::Run;
use crate::{Runtime, Tensor, dtype, timings};

/// A tensor shared between a driver and the models it calls.
pub type Value = Arc<Tensor>;

impl Tensor {
    /// An `f32` tensor. Panics if the values do not fill the shape.
    pub fn from_f32(dims: &[i64], values: &[f32]) -> Value {
        let data = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        Self::new_value(dtype::F32, dims, data, 4)
    }

    /// An `i64` tensor. Panics if the values do not fill the shape.
    pub fn from_i64(dims: &[i64], values: &[i64]) -> Value {
        let data = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        Self::new_value(dtype::I64, dims, data, 8)
    }

    fn new_value(dtype: i32, dims: &[i64], data: Vec<u8>, size: usize) -> Value {
        let count: i64 = dims.iter().product();
        assert_eq!(
            count as usize * size,
            data.len(),
            "values do not fill {dims:?}"
        );
        Arc::new(Tensor {
            dtype,
            dims: dims.to_vec(),
            data: Arc::new(data),
        })
    }

    pub fn dims(&self) -> &[i64] {
        &self.dims
    }

    /// The elements of an `f32` tensor.
    pub fn to_f32(&self) -> Result<Vec<f32>, String> {
        if self.dtype != dtype::F32 {
            return Err(format!("expected f32, found element type {}", self.dtype));
        }
        let (chunks, _) = self.data.as_chunks();
        Ok(chunks.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }

    /// The elements of an `i64` tensor.
    pub fn to_i64(&self) -> Result<Vec<i64>, String> {
        if self.dtype != dtype::I64 {
            return Err(format!("expected i64, found element type {}", self.dtype));
        }
        let (chunks, _) = self.data.as_chunks();
        Ok(chunks.iter().map(|b| i64::from_le_bytes(*b)).collect())
    }
}

/// Runs a compiled model on `inputs`, in the order of its signature, and returns
/// its `outputs` results.
///
/// # Safety
///
/// `run` is a compiled model that takes exactly `inputs.len()` tensors and
/// produces exactly `outputs`.
pub unsafe fn call(
    runtime: &mut Runtime,
    run: Run,
    inputs: &[&Value],
    outputs: usize,
) -> Vec<Value> {
    // The model borrows its inputs.
    let inputs: Vec<*mut Tensor> = inputs.iter().map(|v| Arc::as_ptr(v).cast_mut()).collect();
    let mut results = vec![std::ptr::null_mut::<Tensor>(); outputs];
    let running = timings::run(run as usize);
    unsafe { run(runtime, inputs.as_ptr(), results.as_mut_ptr()) };
    drop(running);
    results
        .into_iter()
        // SAFETY: the caller owns every returned reference.
        .map(|r| unsafe { Arc::from_raw(r) })
        .collect()
}
