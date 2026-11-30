# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `onnxtore pull`: resumable, hash-verified downloads of a model's ONNX files,
  then compilation and linking of its program.
- `onnxtore run`, `onnxtore ls` and `onnxtore link`.
- `--timings`: an HTML report of the time taken by every operation of a run.
- A pipeline of optimization passes over the `runtime` dialect, which records
  what each pass changed.
- The compiler: ONNX to MLIR (`onnx` dialect), lowered to the `runtime` dialect
  and then to LLVM IR, linked with a precompiled runtime by the statically
  linked LLVM 22 and the system's C toolchain.
- `runtime`, the runtime of compiled models.
- The `outline` pass, which moves every `f32` matrix product, with the
  element-wise operations around it, into a function of its own. The functions
  are meant for the GPU and still run on the CPU.
- GPU support in the runtime through `wgpu`. The program of a single model
  checks it with `--gpu-check`.
- `onnxtore pull --gpu` (experimental): `f32` matrix products by a matrix run
  on the GPU, where there is one, if no element-wise operation was outlined
  with them. Everything else stays on the CPU.
- The catalog's first model, `qwen3-tts:0.6b:base`, as `I4`, `F16` and `F32`: text to speech with voice
  cloning.

[Unreleased]: https://github.com/xunilrj/onnxtore/commits/master
