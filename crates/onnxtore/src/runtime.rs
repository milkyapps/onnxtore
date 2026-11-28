//! The runtimes `just runtime` precompiles into the cache, one per
//! `crates/runtime` and `crates/runtime-*`. Nothing is compiled here: a program is one of them linked
//! with a model's IR.

use std::path::{Path, PathBuf};

use anyhow::{Result, ensure};

use crate::paths::Cache;

/// The machine the precompiled runtimes are for.
const TARGET: &str = env!("ONNXTORE_TARGET");

/// The runtime with the generic command line, for a single model.
pub const GENERIC: &str = "runtime";

/// The runtime that has the driver called `name`.
pub fn of_driver(name: &str) -> String {
    format!("runtime-{name}")
}

fn in_directory(cache: &Path, name: &str) -> PathBuf {
    cache.join(format!("{name}-{TARGET}.bc"))
}

/// The bitcode of the runtime `name`, which must exist.
pub fn find(name: &str) -> Result<PathBuf> {
    let bitcode = in_directory(Cache::find()?.root(), name);
    ensure!(
        bitcode.is_file(),
        "{} is missing; build it with `just runtime`",
        bitcode.display()
    );
    Ok(bitcode)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_carry_the_triple() {
        assert!(TARGET.split('-').count() >= 3, "{TARGET}");
        for name in [GENERIC.to_string(), of_driver("m-1b")] {
            let file = format!("{name}-{TARGET}.bc");
            assert_eq!(
                in_directory(Path::new("c"), &name),
                Path::new("c").join(file)
            );
        }
    }
}
