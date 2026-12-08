# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `onnxtore check` says whether the machine has what onnxtore needs, trying a
  link, and how to install what it lacks. `install.sh` ends by running it.
- `onnxtore pull` ends by printing the help of the program it built.
- `onnxtore pull` and `onnxtore link` download a runtime missing from the cache
  from the GitHub release of their version, checked against its hash.
- `onnxtore pull`: resumable, hash-verified downloads of a model's ONNX files,
  then compilation and linking of its program.
- `onnxtore run`, `onnxtore ls` and `onnxtore link`.
- `--timings`: an HTML report of the time taken by every operation of a run.
- A pipeline of optimization passes over the `runtime` dialect, which records
  what each pass changed.
- Symbolic dimensions in the `infer` pass: a `?` dimension of a function's
  signature is named, by the `onnx.dim_params` the model gives it, carried into
  the `runtime` dialect as `runtime.dim_params`, and dimensions of the same name
  start as the same symbol. The pass computes with them: `shape(x)[0]` is
  `batch`, `cat` sums an axis to `2 * batch`, `add` builds `batch + 1`, and a
  `reshape` resolves its `-1` from a quotient only when that quotient is provably
  exact. What it cannot prove it leaves unknown — a give-up, never an error — and
  no symbolic value is folded into a constant or written into the module: such a
  dimension is spelled `?` there.
- The compiler: ONNX to MLIR (`onnx` dialect), lowered to the `runtime` dialect
  and then to LLVM IR, linked with a precompiled runtime by the statically
  linked LLVM 22 and the system's C toolchain.
- `runtime`, the runtime of compiled models.
- The `simplify` pass, which removes the casts that change nothing and squares
  by multiplying instead of raising to the power of 2.
- The `outline` pass, which moves the matrix products, on `f32` or on 4 bit
  quantized weights (`matmul_nbits`), with the element-wise operations,
  softmax, means along one axis, `permute` and `reshape` around them, into as
  few functions meant for the GPU as the work between them allows. It moves
  `slice`, `expand`, `squeeze_dims`, `unsqueeze_dims`, a `cat` of two tensors
  and a `take` at indices following one another with them too, which the GPU
  copies, so that the speech loop makes 10 submissions a step rather than 22.
- Rules saying which elements of its operands each operation reads for the
  elements needed of its results: element-wise and shape operations, matrix
  products, softmax, reductions and quantized tables.
- `simplify` makes a `take` of constant indices from a `cat` read the one part
  holding them, and removes the operations nothing reads. The speech model no
  longer computes the heads each step of its loop leaves unread.
- The function attribute `runtime.assume_finite`, by which a model declares
  that its values are finite, so that passes to come may leave out the terms its
  zero weights give nothing. The speech model's loop declares it.
- Facts about the elements of the values of such functions, which are zero and
  which are the lowest, as an attention mask holds; the `demand` pass reports
  the results with zeros, and counts as needed neither the terms of matrix
  products they show to be zero nor what a softmax gives no weight.
- The `--timings` report draws a timeline: a lane for the thread running the
  models, one for each thread of the pool, and for the GPU the host preparing
  and waiting, the GPU working, and the data moving, each call with when it
  began and for how long. It zooms and pans, measures a span, highlights what
  you search for, and works out where the time went for what is in view. Calls
  of under 1 µs are only counted; at most 600,000 bars are kept.
  Arrows show what called what (a GPU call to its steps, a submission to the
  GPU, the GPU to the read back), only when few enough are in view, always for
  the selected bar; the choice is in the toolbar. Clicking a bar opens what it
  did: the `wgpu` calls it makes, the tensors the GPU reads and where each came
  from, the buffers made, the dispatches with their shader (shown as WGSL, with
  a copy button), and what was read back.
- `permute` that moves the last dimension (a transposition) copies in tiles,
  about four times quicker than element by element.
- A `hoist` pass: what weights and constants alone decide, such as tables a
  model prepares from its weights each time it runs, moves into functions
  called with `runtime.once`, whose results the runtime keeps until weights are
  loaded again.
- Matrix products and convolutions on CPU run on several threads, with the same
  results: the `split` pass marks those worth it with `runtime.grain`, and the
  runtime cuts them into parts by their shapes when running. There are as many
  threads as the machine has cores of its fastest kind, or as
  `ONNXTORE_THREADS` says. The Qwen3-TTS program takes `--cpu-thread` and
  `--cpu-grain-size` to set both.
- On AArch64, matrix products by 4 bit weights in blocks of 32 or more read
  them packed for a few rows, and unpack them only while they are used for more,
  keeping no unpacked copy. Results differ slightly in their last bits from
  those of unpacked weights.
- Several threads may call the runtime at once.
- A `parallel` pass, which changes nothing and reports in its diff how much
  several threads could gain, running operations at once or splitting them, by a
  model of their work.
- The `reuse` pass: a matrix product of a function declaring its values finite
  takes the rows it makes again from the one that made them, so that `narrow`
  computes only the new ones. Each step of the speech loop now computes one
  position, as it would with a key-value cache, which the compiler derives.
- Of functions declaring their values finite, the `demand` pass reports how many
  of the needed multiplications of matrix products make what was made before,
  which in the speech loop is most of them: each step computes again the
  positions the earlier ones did.
- `narrow` computes none of those either: in the speech model each step of the
  loop now computes the positions up to its own in every layer, and every
  multiplication of its matrix products is needed. It also narrows `expand`,
  and values whose sizes a `shape` reads, along the dimensions it does not.
- The `narrow` pass: where only a range of the indices of a value is read, the
  operations compute that range, and `slice` cuts what they read down to it. In
  the speech model the last layer of each step now computes one position, and
  every multiplication of its loop's matrix products makes an element that is
  read. Matrix products of fewer rows may round otherwise in their last bits.
- A `demand` pass, which changes nothing and reports in its diff which results
  a module needs only in part or not at all.
- An `unroll` pass, which replaces a loop running a number of times known while
  compiling with that many copies of its block, if they come to at most 20,000
  operations, and `simplify` computes the numbers the copies make. The names of
  the copies are ones MLIR and LLVM accept.
- The optimization passes run in rounds, until one changes nothing or for
  sixteen, so that what a pass does gives the others more to do. `outline` runs
  once, after them.
- An `inline` pass, which puts the operations of a private function in place
  of its calls, so that a model linked into a driver's module is optimized as a
  part of it.
- `qwen.mlir`, which runs the code predictor for the fifteen later codes of
  each frame: `pull` compiles it together with that model, and the speech
  driver picks each code as it asks. `arith.addi` is among the operations on
  numbers, and modules written by hand may have comments.
- Linking of `runtime` modules into one: a module declares the models it
  calls, and each keeps its own weights file, which a `runtime.weight` may now
  name. Programs load every weights file a model lists.
- Loops: `scf.for`, carrying tensors, with `arith.constant`, `arith.index_cast`
  and `tensor.from_elements` for its numbers, in the modules `runtime` dialect
  code compiles from.
- The `infer`, `simplify` and `outline` passes handle every function of a
  module and the blocks of its loops, so that a linked module is optimized as
  its models would be apart.
- `runtime.update_slice`, which writes a tensor into a copy of a larger one from
  a position along each dimension.
- Host functions in the `runtime` dialect: functions declared without a body,
  which compiled modules call and the program linking them defines.
- `--record` and `--replay` in the speech program: write what the models compute
  in a run, then run another build with it and report where it differs and
  whether it would have chosen other codes.
- A way for a program's display to receive what the runtime says while a model
  runs, such as the GPU it uses.
- GPU support in the runtime through `wgpu`. The program of a single model
  checks it with `--gpu-check`.
- `ONNXTORE_GPU_PROFILE=1` makes a program report, when it ends, where the
  time of its GPU submissions went.
- `onnxtore pull --gpu` (experimental): the outlined functions run on the GPU,
  where there is one, each in a single submission. Everything else stays on the
  CPU.
- The catalog's first model, `qwen3-tts:0.6b:base`, as `I4`, `F16` and `F32`: text to speech with voice
  cloning.

[Unreleased]: https://github.com/milkyapps/onnxtore/commits/master
