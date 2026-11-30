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
- The `simplify` pass, which removes the casts that change nothing and squares
  by multiplying instead of raising to the power of 2.
- The `outline` pass, which moves the matrix products, on `f32` or on 4 bit
  quantized weights (`matmul_nbits`), with the element-wise operations,
  softmax, means along one axis, `permute` and `reshape` around them, into as
  few functions meant for the GPU as the work between them allows.
- GPU support in the runtime through `wgpu`. The program of a single model
  checks it with `--gpu-check`.
- `ONNXTORE_GPU_PROFILE=1` makes a program report, when it ends, where the
  time of its GPU submissions went.
- `onnxtore pull --gpu` (experimental): the outlined functions run on the GPU,
  where there is one, each in a single submission. Everything else stays on the
  CPU.
- The catalog's first model, `qwen3-tts:0.6b:base`, as `I4`, `F16` and `F32`: text to speech with voice
  cloning.

[Unreleased]: https://github.com/xunilrj/onnxtore/commits/master
