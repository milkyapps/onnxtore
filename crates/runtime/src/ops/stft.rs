//! ONNX `STFT`, computed with `rustfft`, which takes frames of any length.
use std::sync::Arc;

use rustfft::FftPlanner;
use rustfft::num_complex::Complex;

use super::{Result, floats, integers};
use crate::{Tensor, dtype};

/// The most values a spectrogram may have.
const LIMIT: usize = 1 << 29;

/// The one value of a scalar, or of a vector of length one.
fn scalar(tensor: &Tensor, name: &str) -> Result<usize> {
    match integers(tensor)?.as_slice() {
        [value] if *value > 0 => Ok(*value as usize),
        other => Err(format!(
            "{name} must be one positive integer, not {other:?}"
        )),
    }
}

/// ONNX `STFT` for `f32`. The signal is `batch x length`, optionally followed by
/// 1 (real) or 2 (real and imaginary parts); the result is
/// `batch x frames x bins x 2`.
pub fn stft(
    signal: &Tensor,
    step: &Tensor,
    window: Option<&Tensor>,
    frame_length: Option<&Tensor>,
    onesided: bool,
) -> Result<Tensor> {
    if signal.dtype != dtype::F32 || window.is_some_and(|w| w.dtype != dtype::F32) {
        return Err("only f32 signals and windows are implemented".into());
    }
    let (batch, length, parts) = match signal.dims.as_slice() {
        [batch, length] => (*batch as usize, *length as usize, 1),
        [batch, length, parts @ (1 | 2)] => (*batch as usize, *length as usize, *parts as usize),
        other => return Err(format!("unsupported signal shape {other:?}")),
    };
    if onesided && parts == 2 {
        return Err("a complex signal has no one-sided transform".into());
    }
    let step = scalar(step, "frame_step")?;
    let window = match window {
        Some(w) if w.dims.len() != 1 => return Err("the window must be a vector".into()),
        other => other.map(|w| floats(&w.data)),
    };
    let size = match frame_length {
        Some(tensor) => scalar(tensor, "frame_length")?,
        None => window.as_ref().map_or(length, Vec::len),
    };
    if size == 0 || size > length {
        return Err(format!("frames of {size} do not fit a signal of {length}"));
    }
    if window.as_ref().is_some_and(|w| w.len() != size) {
        return Err(format!("the window must have {size} values"));
    }

    let frames = (length - size) / step + 1;
    let bins = if onesided { size / 2 + 1 } else { size };
    let values = [batch, frames, bins, 2]
        .into_iter()
        .try_fold(1usize, |n, d| n.checked_mul(d))
        .filter(|n| *n <= LIMIT)
        .ok_or("the spectrogram is too large")?;

    let samples = floats(&signal.data);
    let transform = FftPlanner::<f32>::new().plan_fft_forward(size);
    let mut scratch = vec![Complex::default(); transform.get_inplace_scratch_len()];
    let mut buffer = vec![Complex::default(); size];
    let mut data = Vec::with_capacity(values * 4);
    for b in 0..batch {
        for frame in 0..frames {
            let start = b * length + frame * step;
            for (i, value) in buffer.iter_mut().enumerate() {
                let at = (start + i) * parts;
                let weight = window.as_ref().map_or(1.0, |w| w[i]);
                let imaginary = if parts == 2 { samples[at + 1] } else { 0.0 };
                *value = Complex::new(samples[at] * weight, imaginary * weight);
            }
            transform.process_with_scratch(&mut buffer, &mut scratch);
            for value in &buffer[..bins] {
                data.extend_from_slice(&value.re.to_le_bytes());
                data.extend_from_slice(&value.im.to_le_bytes());
            }
        }
    }
    Ok(Tensor {
        dtype: dtype::F32,
        dims: vec![batch as i64, frames as i64, bins as i64, 2],
        data: Arc::new(data),
    })
}
