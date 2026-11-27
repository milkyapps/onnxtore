//! The program a single compiled model becomes, with the generic command line.
//!
//! It is only ever built to LLVM bitcode (`just runtime`); `onnxtore` then links
//! it with a model. Models that need a command line of their own have a runtime
//! crate of their own, which adds it to this one.

// Links the library, whose functions the model's IR calls.
use runtime as _;

runtime::program!();
