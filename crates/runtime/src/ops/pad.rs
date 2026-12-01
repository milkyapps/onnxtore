//! ONNX `Pad`.

use std::sync::Arc;

use super::{Result, axis, integers, length};
use crate::{Tensor, element_size, pad_mode};

/// The most elements a padded tensor may have, to turn a nonsensical request
/// into an error rather than an exhausted machine.
const LIMIT: i64 = 1 << 31;

/// Where output position `at` of one dimension comes from: an index into the
/// `size` elements kept from the input, `before` positions in. `None` is the
/// constant.
fn source(mode: i32, at: i64, before: i64, size: i64) -> Option<i64> {
    let i = at - before;
    if (0..size).contains(&i) {
        return Some(i);
    }
    match mode {
        pad_mode::EDGE => Some(i.clamp(0, size - 1)),
        pad_mode::WRAP => Some(i.rem_euclid(size)),
        // Mirrored without repeating the ends, as many times as needed.
        pad_mode::REFLECT if size == 1 => Some(0),
        pad_mode::REFLECT => {
            let period = 2 * (size - 1);
            let i = i.rem_euclid(period);
            Some(if i < size { i } else { period - i })
        }
        _ => None,
    }
}

/// ONNX `Pad`. Negative amounts crop first; what is left is then padded.
pub fn pad(
    input: &Tensor,
    pads: &Tensor,
    value: Option<&Tensor>,
    axes: Option<&Tensor>,
    mode: i32,
) -> Result<Tensor> {
    if !(pad_mode::CONSTANT..=pad_mode::WRAP).contains(&mode) {
        return Err(format!("unknown mode {mode}"));
    }
    let rank = input.dims.len();
    let size = element_size(input.dtype).ok_or("unknown element type")?;
    let pads = integers(pads)?;
    let axes = axes.map_or_else(|| Ok((0..rank as i64).collect()), integers)?;
    if pads.len() != 2 * axes.len() {
        return Err(format!(
            "{} amounts do not match {} axes",
            pads.len(),
            axes.len()
        ));
    }
    let fill = match value {
        Some(v) if !v.data.is_empty() => {
            if v.dtype != input.dtype || v.data.len() != size {
                return Err("the constant must be a scalar of the input's type".into());
            }
            v.data.to_vec()
        }
        _ => vec![0; size],
    };

    let mut amounts = vec![(0, 0); rank];
    let mut seen = vec![false; rank];
    for (i, value) in axes.iter().enumerate() {
        let along = axis(*value, rank)?;
        if std::mem::replace(&mut seen[along], true) {
            return Err(format!("axis {value} is repeated"));
        }
        amounts[along] = (pads[i], pads[i + axes.len()]);
    }

    // For each dimension, the input index behind every output position.
    let mut maps = Vec::with_capacity(rank);
    let mut elements = 1i64;
    for (d, (before, after)) in input.dims.iter().zip(&amounts) {
        let (before, after) = (*before, *after);
        let first = before.saturating_neg().max(0).min(*d);
        let kept = (d - first - after.saturating_neg().max(0)).max(0);
        let total = d
            .checked_add(before)
            .and_then(|n| n.checked_add(after))
            .filter(|n| (0..=LIMIT).contains(n))
            .ok_or("the padded size is out of range")?;
        elements = elements
            .checked_mul(total)
            .filter(|n| *n <= LIMIT)
            .ok_or("the padded tensor is too large")?;
        if kept == 0 && total > 0 && mode != pad_mode::CONSTANT {
            return Err("only constant padding can extend an empty dimension".into());
        }
        let map: Vec<Option<usize>> = (0..total)
            .map(|at| source(mode, at, before.max(0), kept).map(|i| (first + i) as usize))
            .collect();
        maps.push(map);
    }

    let dims: Vec<i64> = maps.iter().map(|m| m.len() as i64).collect();
    let mut data = Vec::with_capacity(length(&dims) * size);
    let mut index = vec![0; rank];
    for _ in 0..length(&dims) {
        let mut at = Some(0);
        for d in 0..rank {
            at = at
                .zip(maps[d][index[d]])
                .map(|(at, i)| at * input.dims[d] as usize + i);
        }
        match at {
            Some(at) => data.extend_from_slice(&input.data[at * size..(at + 1) * size]),
            None => data.extend_from_slice(&fill),
        }
        for d in (0..rank).rev() {
            index[d] += 1;
            if index[d] < maps[d].len() {
                break;
            }
            index[d] = 0;
        }
    }
    Ok(Tensor {
        dtype: input.dtype,
        dims,
        data: Arc::new(data),
    })
}
