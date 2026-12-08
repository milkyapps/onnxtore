# Contributing to onnxtore

Thank you for helping. Bug reports, models that fail to compile, and pull
requests are all welcome.

## Setting up

Install what the [README's requirements](README.md#requirements) list, then:

```sh
just check     # formatting, Clippy (warnings are errors) and every test
just build     # release build in target/release
just runtime   # the runtimes' bitcode, into ~/.cache/onnxtore
just bench     # every runtime operation against other libraries; see benchmarks/
```

Tests that need a GPU are ignored by default, since CI has none:
`cargo test -p runtime gpu:: -- --ignored` runs them.

`just llvm` prints the LLVM 22 the other recipes use. Every recipe that builds
onnxtore passes it on in `LLVM_SYS_221_PREFIX`; a bare `cargo build` needs that
variable set by hand.

## Pull requests

- Run `just check` before pushing. CI runs it on Linux and macOS, and also
  checks the minimum Rust version, builds the runtimes' bitcode, and audits the
  dependencies with [cargo-deny](https://github.com/EmbarkStudios/cargo-deny)
  (`cargo deny check`, configured in `deny.toml`).
- Add tests for what you change. Most modules keep theirs in a `tests` module or
  a `tests.rs` beside them.
- Note user-visible changes in [CHANGELOG.md](CHANGELOG.md), under
  *Unreleased*.

## Supporting a new ONNX operator

The import into the `onnx` dialect is generic: every ONNX node becomes an
`onnx.<OpType>` operation already. An operator then needs:

1. **`runtime` dialect**: `crates/onnxtore/src/mlir/dialects/runtime.rs` defines the
   operation, its operands and attributes.
2. **Lowering**: `crates/onnxtore/src/mlir/lowerings/onnx2runtime.rs` maps the ONNX
   operator to it, with the defaults of its attributes made explicit.
3. **Runtime**: `crates/runtime/src/lib.rs` exports
   `runtime_<operation>`, implemented in `crates/runtime/src/ops/`.

The C signature the compiler calls is derived from the `runtime` definition
(`runtime2llvm/abi.rs`), and a test checks that `runtime` exports exactly that
signature, so the two cannot drift apart. Operators must behave like ONNX opsets
18 to 22.

## Adding a model to the catalog

1. Add a `[[model]]` to [`catalog.toml`](catalog.toml), listing its ONNX files,
   once for each quantization, with the quantization last in the slug, as in
   `name:size:extra:I4`. Its tests check the entry is well formed.
2. A model that needs a program of its own (more than one `.onnx` file, or
   pre- and post-processing) also needs a `[model.driver]` and a runtime crate,
   `crates/runtime-<driver name>`, like
   [`runtime-qwen3-tts-0.6b-base`](crates/runtime-qwen3-tts-0.6b-base). It
   exports `onnxtore_driver_<driver name, with _ for anything else>`, which
   receives the models in the order `[model.driver]` lists them. Quantizations
   of a model share its driver. Add its source to the
   `drivers_exist_and_have_their_models` test in
   `crates/onnxtore/src/catalog.rs`.

## Releasing

With a clean working tree, `just publish-github` shows the last tag and asks
which version to publish. Type it without a `v`; the tag gets one. For a
new one it sets it in every `Cargo.toml` that declares a version, updates the
`Cargo.lock` files, commits,
builds `onnxtore` and the runtimes for this machine, tags `HEAD`, pushes, and
creates the GitHub release. Giving the last tag's version again replaces that
release and moves its tag to `HEAD`. It asks before doing any of it, and needs
[`gh`](https://cli.github.com), signed in.

`install.sh` installs a release. `onnxtore` downloads any other runtime it needs
from the release of its version.

## Upgrading LLVM

It is pinned on purpose, and Dependabot leaves it alone: the `inkwell` feature,
`LLVM_SYS_221_PREFIX` (in `build.rs`, the `justfile` and CI), and the `nightly`
in the `justfile` must all agree on the LLVM major version. The runtimes are
bitcode from that nightly, and an older LLVM cannot read newer bitcode.
