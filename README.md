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
 │◄── runtime*.bc     (precompiled runtime)
 │
 │ LLVM O3, then the system linker
 ▼
program
```

1. **Download.** `pull` resolves the model's repository to a commit and fetches
   the files the catalog lists for the model. Downloads resume after an
   interruption and are checked against their hashes.
2. **Import.** Each `.onnx` file becomes MLIR in the `onnx` dialect. Large
   initializers go to a `.safetensors` weights file instead of the IR.
3. **Lower.** The `onnx` dialect is lowered to the `runtime` dialect, which the
   [optimization passes](crates/onnxtore/src/mlir/opt.rs) rewrite, then to
   textual LLVM IR in which every operation is a call into the runtime. Each
   intermediate tensor is released right after its last use.
4. **Link.** onnxtore's statically linked LLVM merges the IR with the runtime's
   bitcode, optimizes it at `O3` and emits an object file, which the system's C
   toolchain links into the program.

## Models

| Slug                  | Task                                | License    |
| --------------------- | ----------------------------------- | ---------- |
| `qwen3-tts:0.6b:base:I4` | Text to speech, with voice cloning, int4 | Apache-2.0 |
| `qwen3-tts:0.6b:base:F16` | Text to speech, with voice cloning, fp16 | Apache-2.0 |
| `qwen3-tts:0.6b:base:F32` | Text to speech, with voice cloning, fp32 | Apache-2.0 |

`onnxtore ls` lists the catalog, and [`catalog.toml`](catalog.toml) defines it.
Any other repository's ONNX files can be downloaded and compiled too, with
`onnxtore pull owner/name --include '<glob>'`.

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

macOS and Linux are tested in CI. Windows is supported by the code but not yet
tested.

## Install

The command at the top installs the latest release, on macOS or Linux. To
remove everything it installed, and everything onnxtore downloaded or built:

```sh
curl -fsSL https://raw.githubusercontent.com/milkyapps/onnxtore/master/install.sh | sh -s -- --uninstall
```

The script lists what it will download or remove, and asks before doing it. onnxtore
goes into `/usr/local/bin`, or `ONNXTORE_BIN_DIR`, and the runtimes into
`~/.cache/onnxtore`. A release only has files for the systems it was published
from.

Or from source:

```sh
git clone https://github.com/milkyapps/onnxtore
cd onnxtore
just install   # builds onnxtore into ~/.cargo/bin
just runtime   # precompiles the runtimes into ~/.cache/onnxtore
```

`just runtime` installs the nightly Rust it needs on first use, and takes a
while: the runtimes are built with link-time optimization.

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

For a program compiled with `--gpu`, setting `ONNXTORE_GPU_PROFILE=1` prints,
when it ends, how long each part of its GPU submissions took. Profiling slows
the program down.

`onnxtore run MODEL --help` shows the options of the model's own program. For
example, to say something in your own voice:

```sh
onnxtore run qwen3-tts:0.6b:base:I4 \
    --ref-audio me.wav --ref-text "Exactly what I say in me.wav." \
    --text "Hello from ONNX." --out hello.wav
```

Matrix products and convolutions on CPU are split between as many threads as
the machine has cores of its fastest kind. The program takes `--cpu-thread` to use another
number, 1 for none, and `--cpu-grain-size` to change the least work a thread is
given of them. Results are the same whatever they are.

To see where the time goes, add `--timings`. The program times every operation
and writes `<program>.timings.html` in the current folder, with a timeline of
what ran where and when, on the CPU, its threads and the GPU, and of the data
moving between them. Scroll to zoom, drag to pan, shift and drag to measure:

```sh
onnxtore run --timings qwen3-tts:0.6b:base:I4 --text "Where does the time go?"
```

Everything lives in `~/.cache/onnxtore`:

```text
models/<model>/          what was downloaded
temp/<model>/            the intermediate files: .onnx.mlir, .runtime.mlir, .ll, .o
temp/<model>/opt/        for each compiled file, what every pass changed
out/                     the programs, with their weights and the files they need
runtime*-<target>.bc     the runtimes `just runtime` precompiles
```

`out/` can go on your `PATH` to run the programs directly.

## Repository layout

| Path                                                                       | Contents                                                                  |
| -------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| [`crates/onnxtore`](crates/onnxtore)                                       | The CLI: catalog, downloads, ONNX import, MLIR lowerings and linking      |
| [`crates/runtime`](crates/runtime)                                         | The C ABI that compiled models call, and a generic driver                 |
| [`crates/runtime-qwen3-tts-0.6b-base`](crates/runtime-qwen3-tts-0.6b-base) | The program of `qwen3-tts:0.6b:base`: tokenizer, sampling and audio       |
| [`catalog.toml`](catalog.toml)                                             | The models onnxtore knows about                                           |

## Contributing

`just check` formats, lints and tests everything, as CI does. See
[CONTRIBUTING.md](CONTRIBUTING.md) for how to add an operator or a model.

## License

onnxtore is licensed under the [MIT license](LICENSE). The models it downloads
have licenses of their own, which `onnxtore ls` shows.
