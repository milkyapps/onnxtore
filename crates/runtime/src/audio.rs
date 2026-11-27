//! Reading and writing WAV files.

use std::f64::consts::PI;
use std::path::Path;

use hound::{SampleFormat, WavReader, WavSpec, WavWriter};

/// Reads a WAV file as mono samples in `[-1, 1]` at `rate`, mixing channels and
/// resampling as needed.
pub fn read(path: &Path, rate: u32) -> Result<Vec<f32>, String> {
    let fail = |e: hound::Error| format!("{}: {e}", path.display());
    let mut reader = WavReader::open(path).map_err(fail)?;
    let spec = reader.spec();
    let samples: Vec<f32> = match spec.sample_format {
        SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>(),
        SampleFormat::Int => {
            let full = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|s| s as f32 / full))
                .collect()
        }
    }
    .map_err(fail)?;
    let channels = usize::from(spec.channels.max(1));
    let mono: Vec<f32> = samples
        .chunks_exact(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect();
    Ok(resample(&mono, spec.sample_rate, rate))
}

/// Band limited resampling with a Hann windowed sinc.
fn resample(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || input.is_empty() {
        return input.to_vec();
    }
    // Input samples per output sample, and the fraction of the input band kept.
    let step = f64::from(from) / f64::from(to);
    let cutoff = (1.0 / step).min(1.0);
    let reach = 32.0 / cutoff;
    let length = (input.len() as u64 * u64::from(to)).div_ceil(u64::from(from));
    (0..length)
        .map(|i| {
            let center = i as f64 * step;
            let first = (center - reach).ceil().max(0.0) as usize;
            let last = ((center + reach).floor() as usize).min(input.len() - 1);
            let mut sum = 0.0;
            for (n, sample) in input.iter().enumerate().take(last + 1).skip(first) {
                let x = (n as f64 - center) * cutoff;
                let sinc = if x == 0.0 {
                    1.0
                } else {
                    (PI * x).sin() / (PI * x)
                };
                let window = 0.5 + 0.5 * (PI * (n as f64 - center) / reach).cos();
                sum += f64::from(*sample) * sinc * window * cutoff;
            }
            sum as f32
        })
        .collect()
}

/// Writes mono samples as a 16 bit WAV file.
pub fn write(path: &Path, samples: &[f32], rate: u32) -> Result<(), String> {
    let fail = |e: hound::Error| format!("{}: {e}", path.display());
    let spec = WavSpec {
        channels: 1,
        sample_rate: rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::create(path, spec).map_err(fail)?;
    for sample in samples {
        let value = (sample.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round() as i16;
        writer.write_sample(value).map_err(fail)?;
    }
    writer.finalize().map_err(fail)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resampling_keeps_a_tone() {
        let tone = |rate: u32, n: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (2.0 * PI * 440.0 * i as f64 / f64::from(rate)).sin() as f32)
                .collect()
        };
        let out = resample(&tone(48_000, 4800), 48_000, 24_000);
        assert_eq!(out.len(), 2400);
        // Away from the edges.
        for (got, want) in out.iter().zip(tone(24_000, 2400)).skip(100).take(2200) {
            assert!((got - want).abs() < 1e-3, "{got} {want}");
        }
    }

    #[test]
    fn round_trips_through_a_file() {
        let path = std::env::temp_dir().join(format!("runtime-{}.wav", std::process::id()));
        write(&path, &[0.0, 0.5, -1.0, 2.0], 24_000).unwrap();
        let back = read(&path, 24_000).unwrap();
        std::fs::remove_file(&path).unwrap();
        for (got, want) in back.iter().zip([0.0, 0.5, -1.0, 1.0]) {
            assert!((got - want).abs() < 1e-4);
        }
    }
}
