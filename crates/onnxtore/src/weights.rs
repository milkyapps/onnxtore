//! Model weights, stored once per model in a safetensors file that the MLIR and
//! LLVM IR refer to by file and tensor name.

use std::path::Path;

use anyhow::{Context, Result, bail};
use safetensors::Dtype;
use safetensors::tensor::TensorView;

/// Constants up to this size stay inline in the IR: they are mostly shapes and
/// indices, worth reading in place.
pub const INLINE_LIMIT: usize = 4096;

pub struct Weight {
    pub name: String,
    /// MLIR spelling of the element type.
    pub element: &'static str,
    pub shape: Vec<usize>,
    /// Little-endian, row-major, one byte per boolean.
    pub bytes: Vec<u8>,
}

/// Writes the file, replacing any previous one only once complete.
pub fn write(pack: &Path, weights: Vec<Weight>) -> Result<()> {
    let tensors = weights
        .iter()
        .map(|w| {
            let view = TensorView::new(dtype(w.element)?, w.shape.clone(), &w.bytes)
                .with_context(|| format!("the weight {}", w.name))?;
            Ok((w.name.as_str(), view))
        })
        .collect::<Result<Vec<_>>>()?;
    safetensors::serialize_to_file(tensors, None, pack)
        .with_context(|| format!("writing {}", pack.display()))
}

fn dtype(element: &str) -> Result<Dtype> {
    Ok(match element {
        "f64" => Dtype::F64,
        "f32" => Dtype::F32,
        "f16" => Dtype::F16,
        "bf16" => Dtype::BF16,
        "i64" => Dtype::I64,
        "i32" => Dtype::I32,
        "i16" => Dtype::I16,
        "i8" => Dtype::I8,
        "ui64" => Dtype::U64,
        "ui32" => Dtype::U32,
        "ui16" => Dtype::U16,
        "ui8" => Dtype::U8,
        "i1" => Dtype::BOOL,
        other => bail!("unsupported element type {other}"),
    })
}
