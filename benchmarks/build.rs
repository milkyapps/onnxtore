//! What linking ONNX Runtime needs on macOS.

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    // ONNX Runtime's CoreML code asks which macOS it runs on, through
    // `__isPlatformVersionAtLeast`. That is in Clang's runtime library, which
    // Rust leaves out by linking with `-nodefaultlibs`.
    let output = Command::new("xcrun")
        .args(["clang", "--print-resource-dir"])
        .output()
        .expect("running `xcrun clang`, from the Xcode command line tools");
    assert!(output.status.success(), "`xcrun clang` failed");
    let folder = String::from_utf8(output.stdout).expect("a UTF-8 path");
    let library = PathBuf::from(folder.trim()).join("lib/darwin/libclang_rt.osx.a");
    assert!(library.is_file(), "{} does not exist", library.display());
    println!("cargo:rustc-link-arg-benches={}", library.display());
}
