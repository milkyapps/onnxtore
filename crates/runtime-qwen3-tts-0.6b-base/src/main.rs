//! The program the models of `qwen3-tts:0.6b:base` become.
//!
//! It is only ever built to LLVM bitcode (`just runtime`); `onnxtore pull` then
//! links it with those models.

// Links the library, whose driver the models' IR calls.
use runtime_qwen3_tts_0_6b_base as _;

runtime::program!();
