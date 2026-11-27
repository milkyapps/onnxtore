//! Writes the LLVM IR that starts a program, `<program>.main.ll`.
//!
//! The runtime's `main` calls `onnxtore_main`, which this file defines: it calls
//! the runtime's driver with the program's models, as an array of
//! `{ description, entry point }` in the order the driver takes them. Linking
//! resolves everything.

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Result, ensure};

use crate::mlir;
use crate::mlir::lowerings::runtime2llvm::symbol_name;

/// The generic runtime's command line for a single model.
pub const SINGLE: &str = "onnxtore_driver_single";

/// `<name>.main.ll` in `directory`.
pub fn path(directory: &Path, name: &str) -> PathBuf {
    directory.join(format!("{name}.main.ll"))
}

/// The runtime's driver for the catalog model with this slug.
pub fn driver(slug: &str) -> String {
    let name: String = slug
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    format!("onnxtore_driver_{name}")
}

/// Writes `dest`, starting `driver` with the models compiled from `<name>.ll`.
pub fn write(dest: &Path, driver: &str, models: &[String]) -> Result<()> {
    ensure!(!models.is_empty(), "a program needs a model");
    mlir::generate(dest, |out| write_module(out, driver, models))
}

fn write_module(out: &mut impl Write, driver: &str, models: &[String]) -> Result<()> {
    let names: Vec<String> = models
        .iter()
        .map(|m| symbol_name(Path::new(&format!("{m}.ll"))))
        .collect();
    for name in &names {
        writeln!(out, "@onnxtore_{name}_info = external constant [0 x i8]")?;
        writeln!(out, "declare void @onnxtore_{name}_run(ptr, ptr, ptr)")?;
    }
    writeln!(out, "declare void @{driver}(ptr)\n")?;
    let entries: Vec<String> = names
        .iter()
        .map(|n| format!("  {{ ptr, ptr }} {{ ptr @onnxtore_{n}_info, ptr @onnxtore_{n}_run }}"))
        .collect();
    writeln!(
        out,
        "@models = private constant [{} x {{ ptr, ptr }}] [\n{}\n]\n",
        entries.len(),
        entries.join(",\n")
    )?;
    writeln!(out, "define void @onnxtore_main() {{")?;
    writeln!(out, "  call void @{driver}(ptr @models)")?;
    writeln!(out, "  ret void\n}}")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calls_the_driver_with_the_models_in_order() {
        let mut out = Vec::new();
        let models = ["b.v2".to_string(), "a".to_string()];
        write_module(&mut out, &driver("m:1b:x-y"), &models).unwrap();
        let text = String::from_utf8(out).unwrap();
        for line in [
            "declare void @onnxtore_driver_m_1b_x_y(ptr)",
            "@models = private constant [2 x { ptr, ptr }] [",
            "  { ptr, ptr } { ptr @onnxtore_b_v2_info, ptr @onnxtore_b_v2_run },\n  { ptr, ptr } { ptr @onnxtore_a_info, ptr @onnxtore_a_run }",
            "  call void @onnxtore_driver_m_1b_x_y(ptr @models)",
        ] {
            assert!(text.contains(line), "missing {line}\nin:\n{text}");
        }
    }
}
