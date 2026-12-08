# onnxtore

**ONNX Compiler**

[![CI](https://github.com/milkyapps/onnxtore/actions/workflows/ci.yml/badge.svg)](https://github.com/milkyapps/onnxtore/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust 1.95+](https://img.shields.io/badge/rust-1.95%2B-orange.svg)](https://www.rust-lang.org)

```sh
curl -fsSL https://raw.githubusercontent.com/milkyapps/onnxtore/master/install.sh | sh
```

onnxtore compiles ONNX models into native programs. It downloads a model,
translates every `.onnx` file into MLIR, lowers it through its own `runtime`
dialect to LLVM IR, and links the result with a runtime of its own into a
standalone executable. No ONNX runtime is needed to run it.

```sh
onnxtore pull qwen3-tts:0.6b:base:I4
onnxtore run qwen3-tts:0.6b:base:I4 --text "Hello from ONNX." --out hello.wav
```

## How it works

```text
model.onnx
 │
 ├── initializers ──► .safetensors (weights)
 │
 │ import
 ▼
.onnx.mlir            (onnx dialect)
 │
 │ lower
 ▼
.runtime.mlir         (runtime dialect)
 │
 │ optimization passes
 ▼
.runtime.opt.mlir
 │
 │ lower
 ▼
.ll                   (LLVM IR)
 │
 │◄── runtime*.bc            (precompiled runtime)
 │◄── <model driver>*.bc     (model precompiled driver)
 │
 │ LLVM O3, then the system linker
 ▼
program ───────► loads .safetensors (weights)
```

## Requirements

- **Rust** 1.95 or newer, through [rustup](https://rustup.rs).
- **LLVM 22**, with its static libraries:
  - macOS: `brew install llvm@22`, or MacPorts' `llvm-22`.
  - Debian and Ubuntu: `llvm-22-dev` and `libpolly-22-dev` from
    [apt.llvm.org](https://apt.llvm.org).
  - Elsewhere, set `LLVM_SYS_221_PREFIX` to the folder LLVM 22 is installed in.
- **[just](https://github.com/casey/just)**, to run the build recipes.
- **A C toolchain** for the final link: the Xcode command line tools on macOS,
  GCC or Clang on Linux, Visual Studio's build tools or MinGW-w64 on Windows.

## Install

The command at the top installs the latest release, on macOS or Linux. To
remove everything it installed, and everything onnxtore downloaded or built:

```sh
curl -fsSL https://raw.githubusercontent.com/milkyapps/onnxtore/master/install.sh | sh -s -- --uninstall
```

Or from source:

```sh
git clone https://github.com/milkyapps/onnxtore
cd onnxtore
just install   # builds onnxtore into ~/.cargo/bin
just runtime   # precompiles the runtimes into ~/.cache/onnxtore
```

## Usage

| Command                                   | What it does                                               |
| ----------------------------------------- | ---------------------------------------------------------- |
| `onnxtore ls`                             | List the catalog's models with their slugs                 |
| `onnxtore pull --list [TERMS]`            | Search the catalog                                         |
| `onnxtore pull MODEL`                     | Download a model, compile it and link its program          |
| `onnxtore pull MODEL --dry-run`           | Show which files would be downloaded, and their sizes      |
| `onnxtore pull MODEL --gpu`               | Experimental: run matrix products and their like on a GPU  |
| `onnxtore pull owner/name --include GLOB` | Download and compile any repository's ONNX files           |
| `onnxtore run MODEL [ARGS]...`            | Run a model's program; everything after `MODEL` goes to it |
| `onnxtore link [FILES]...`                | Make a standalone program of each compiled `.onnx` file    |
| `onnxtore check`                          | Check what onnxtore needs, and how to get what is missing  |

Example:

```sh
onnxtore run qwen3-tts:0.6b:base:I4 \
    --ref-audio me.wav --ref-text "Exactly what I say in me.wav." \
    --text "Hello from ONNX." --out hello.wav
```

## Contributing

`just check` formats, lints and tests everything, as CI does. See
[CONTRIBUTING.md](CONTRIBUTING.md) for how to add an operator or a model.

## License

onnxtore is licensed under the [MIT license](LICENSE). The models it downloads
have licenses of their own, which `onnxtore ls` shows.
