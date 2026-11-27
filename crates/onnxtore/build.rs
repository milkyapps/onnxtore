//! Records the target triple, which names the precompiled runtime, and makes sure
//! LLVM's one third-party library is linked statically.
//!
//! Which LLVM is used is decided by `just llvm` alone: the recipes that build
//! this crate pass its answer on in `LLVM_SYS_221_PREFIX`.

use std::env;
use std::path::{Path, PathBuf};

const PREFIX: &str = "LLVM_SYS_221_PREFIX";

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-env-changed={PREFIX}");
    // Without it, `llvm-sys` would pick whatever LLVM it came across.
    let llvm = env::var_os(PREFIX).unwrap_or_else(|| {
        panic!("{PREFIX} is not set; build with `just build`, or set it to `just llvm`")
    });
    let target = env::var("TARGET").expect("Cargo sets TARGET");
    println!("cargo::rustc-env=ONNXTORE_TARGET={target}");
    if target.contains("apple") {
        link_zstd_statically(Path::new(&llvm));
    }
}

/// `llvm-sys` asks for zstd as a dynamic library, which would make onnxtore need
/// it installed to start. Linking the archive first, then dropping libraries
/// nothing uses, leaves only the system's.
fn link_zstd_statically(llvm: &Path) {
    // The zstd of the same package manager: MacPorts has it in a folder above
    // LLVM's, Homebrew in a sibling of it.
    let llvm = llvm.canonicalize().expect("the LLVM folder");
    let archive = llvm
        .ancestors()
        .flat_map(|above| ["lib", "opt/zstd/lib"].map(|lib| above.join(lib).join("libzstd.a")))
        .find(|archive| archive.is_file())
        .unwrap_or_else(|| panic!("no libzstd.a found for the LLVM in {}", llvm.display()));
    println!("cargo::rerun-if-changed={}", archive.display());
    // A folder holding only the archive, so that it cannot lose to a dylib.
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR"));
    let copy = out.join("libzstd.a");
    // A copy is as read-only as its source, so it cannot be overwritten.
    let _ = std::fs::remove_file(&copy);
    std::fs::copy(&archive, copy).expect("copying libzstd.a");
    println!("cargo::rustc-link-search=native={}", out.display());
    println!("cargo::rustc-link-lib=static=zstd");
    println!("cargo::rustc-link-arg-bins=-Wl,-dead_strip_dylibs");
}
