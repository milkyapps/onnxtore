//! Where everything lives, below `~/.cache/onnxtore`:
//!
//! ```text
//! models/<model>/   everything downloaded
//! out/              programs, and the files they need, in one folder for $PATH
//! temp/<model>/     everything in between, kept
//! ```
//!
//! The precompiled runtime and linker sit beside these.

use std::env;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

pub struct Cache {
    root: PathBuf,
}

impl Cache {
    /// The cache of the current user.
    pub fn find() -> Result<Self> {
        let home = env::var_os("HOME")
            .or_else(|| env::var_os("USERPROFILE"))
            .context("no home directory")?;
        Ok(Self::at(Path::new(&home).join(".cache").join("onnxtore")))
    }

    pub fn at(root: PathBuf) -> Self {
        Self { root }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// What was downloaded for `model`.
    pub fn models(&self, model: &str) -> PathBuf {
        self.root.join("models").join(model)
    }

    /// The intermediate files of `model`.
    pub fn temp(&self, model: &str) -> PathBuf {
        self.root.join("temp").join(model)
    }

    pub fn out(&self) -> PathBuf {
        self.root.join("out")
    }

    /// The program called `name`.
    pub fn program(&self, name: &str) -> PathBuf {
        self.out()
            .join(format!("{name}{}", env::consts::EXE_SUFFIX))
    }
}

/// The name shared by everything made from one `.onnx` file of `model`:
/// `<model>.<file>`, with the repository folders between them if `folders`, to
/// tell apart files that share a name.
pub fn compiled_name(model: &str, file: &str, folders: bool) -> String {
    let file = Path::new(file);
    let stem = file.file_stem().unwrap_or_default().to_string_lossy();
    let mut parts = vec![model.to_string()];
    if folders && let Some(parent) = file.parent() {
        parts.extend(parent.iter().map(|p| p.to_string_lossy().into_owned()));
    }
    parts.push(stem.into_owned());
    parts.join(".")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lays_out_the_cache() {
        let cache = Cache::at("c".into());
        assert_eq!(cache.models("m"), Path::new("c/models/m"));
        assert_eq!(cache.temp("m"), Path::new("c/temp/m"));
        assert_eq!(cache.out(), Path::new("c/out"));
        assert!(cache.program("m.v1").starts_with(cache.out()));
    }

    #[test]
    fn names_compiled_files() {
        let file = "cpu/int4/text.v2.onnx";
        assert_eq!(compiled_name("m", file, false), "m.text.v2");
        assert_eq!(compiled_name("m", file, true), "m.cpu.int4.text.v2");
        assert_eq!(compiled_name("m", "a.onnx", true), "m.a");
    }
}
