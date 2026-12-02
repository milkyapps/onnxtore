//! The `runtime` dialect: the thinnest tensor-level description of a model.
//!
//! One operation is one call into a runtime that holds the real code. Nothing is
//! expanded into loops, buffers or smaller operations, and the graph structure
//! stays in the standard `builtin` and `func` dialects:
//!
//! ```mlir
//! module {
//!   func.func @main_graph(%arg0: tensor<?xf32> {runtime.name = "x", runtime.dim_params = ["batch"]}) -> (...) {
//!     %0 = "runtime.constant"() {value = dense<...> : tensor<...>} : () -> ...
//!     %1 = "runtime.add"(%arg0, %0) : (...) -> ...
//!     "func.return"(%1) : (...) -> ()
//!   }
//! }
//! ```
//!
//! Part of a model can be moved to a private function of the same module, which
//! is called with `func.call`. The public function is the model, and comes last:
//!
//! ```mlir
//! module {
//!   func.func private @double(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
//!     %0 = "runtime.add"(%arg0, %arg0) : (...) -> tensor<2xf32>
//!     "func.return"(%0) : (tensor<2xf32>) -> ()
//!   }
//!   func.func @main_graph(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
//!     %0 = "func.call"(%arg0) {callee = @double} : (tensor<2xf32>) -> tensor<2xf32>
//!     "func.return"(%0) : (tensor<2xf32>) -> ()
//!   }
//! }
//! ```
//!
//! A private function is defined before those calling it and returns at least one
//! value, and the types of a call are spelled like those of its signature. A
//! function may carry `attributes {...}`. Two are in use: one marks a function
//! meant for the GPU (see [`wgpu`](super::wgpu)), and matters only when lowering
//! for the GPU; [`ASSUME_FINITE`] says what the passes may take of its values.
//!
//! What a runtime can rely on:
//!
//! - Every operation has a **fixed number of operands** (except `runtime.cat`); an
//!   omitted optional one is the result of `runtime.none`.
//! - Every attribute its definition lists is **always present**, defaults included.
//! - Operations behave like the ONNX operator (opset 18 to 22) they come from,
//!   including numpy-style broadcasting. `runtime.take` is ONNX `Gather` and
//!   `runtime.select` is ONNX `Where`.
//! - Large constants are `runtime.weight` operations, naming a tensor in the
//!   safetensors file given by the module attribute `runtime.weights`, or by the
//!   operation's own attribute `file`, which a module linked from several uses
//!   (see [`crate::mlir::link`]).
//! - Types are carried over unchanged, `tensor<*x!runtime.unknown>` marking one the
//!   source never declared.
//! - A `?` dimension of a function's signature can have a name: the attribute
//!   `runtime.dim_params = ["batch", ""]` gives one name per position by the
//!   order of the type, `""` where the source left one unnamed. The
//!   `onnx2runtime` lowering carries it from ONNX's `onnx.dim_params`, and the
//!   `infer` pass uses it so that dimensions of the same name start as the
//!   same symbol. A pass that renames or removes an argument drops the name
//!   with it; nothing else is to rely on this attribute.

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};

pub const UNKNOWN: &str = "!runtime.unknown";

/// The function attribute by which a function declares that every value it
/// computes is finite, as LLVM's `nnan` and `ninf` flags do. A pass may then
/// take zero times any of them to be zero, and leave out what such a term
/// reads. It declares too that they stay far from the largest finite values,
/// but for the lowest ones it is given as constants, as an attention mask
/// holds: those stay the lowest whatever else is added to them, so that a
/// softmax beside anything else gives them no weight
/// (see [`facts`](crate::mlir::opt::facts)).
///
/// Should the function compute such a value after all, its results may differ
/// from those of leaving nothing out. The attribute covers the operations of
/// the function, those inlined into it among them, and not those of the
/// functions it calls; inlining a function into one that declares nothing
/// declares nothing of its operations either.
pub const ASSUME_FINITE: &str = "runtime.assume_finite";

/// The unit attribute of a `func.call` of a private function of no arguments
/// that computes from weights and constants alone: what it returns may be kept,
/// and returned to later calls without running it, until weights are loaded
/// anew (see [`hoist`](crate::mlir::opt::hoist)).
pub const ONCE: &str = "runtime.once";

/// The attribute by which an operation of [`SPLITTABLE`] may run in parts on
/// several threads, each of at least this much of its work: multiplications, of
/// a matrix product or a convolution. The runtime cuts the work it finds when running, by the
/// shapes there are then, giving the same results as in one part.
pub const GRAIN: &str = "runtime.grain";

/// The operations the runtime can split into parts.
pub const SPLITTABLE: [&OpDef; 4] = [&MATMUL, &MATMUL_NBITS, &CONV, &CONV_TRANSPOSE];

/// `<name>.runtime.mlir`, given `<name>.onnx.mlir` or `<name>.onnx`.
pub fn output_path(path: &Path) -> PathBuf {
    let stem = path.with_extension("");
    match stem.extension() {
        Some(extension) if extension == "onnx" => stem.with_extension("runtime.mlir"),
        _ => path.with_extension("runtime.mlir"),
    }
}

/// How many operands an operation takes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Operands {
    /// `required` ones, then `optional` ones that may be `runtime.none`.
    Fixed { required: usize, optional: usize },
    /// One or more.
    Variadic,
}

/// The literal syntax of an attribute.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    /// `1 : i64`
    Int,
    /// `1.0e0 : f32`
    Float,
    /// `"text"`
    Str,
    /// `[1, 2]`
    Ints,
    /// `dense<...> : tensor<...>`
    Dense,
    /// An element type, such as `f32`.
    Type,
}

#[derive(Debug, Clone, Copy)]
pub struct Attribute {
    pub name: &'static str,
    pub kind: Kind,
}

#[derive(Debug)]
pub struct OpDef {
    pub name: &'static str,
    pub operands: Operands,
    /// `None` for any number of results, otherwise exactly one.
    pub results: Option<usize>,
    pub attributes: &'static [Attribute],
}

const fn attribute(name: &'static str, kind: Kind) -> Attribute {
    Attribute { name, kind }
}

macro_rules! ops {
    ($($id:ident = $name:literal, $required:literal + $optional:literal
        $(, [$($attr:ident : $kind:ident),*])? ;)*) => {
        $(pub static $id: OpDef = OpDef {
            name: concat!("runtime.", $name),
            operands: Operands::Fixed { required: $required, optional: $optional },
            results: Some(1),
            attributes: &[$($(attribute(stringify!($attr), Kind::$kind)),*)?],
        };)*
        const FIXED: &[&OpDef] = &[$(&$id),*];
    };
}

// name = "mnemonic", required + optional operands, [attributes];
ops! {
    NONE = "none", 0 + 0;
    CONSTANT = "constant", 0 + 0, [value: Dense];
    // a tensor of the module's weights file
    WEIGHT = "weight", 0 + 0, [name: Str];
    // shape; fills it with the single element of `value`
    FULL = "full", 1 + 0, [value: Dense];

    // element-wise
    ADD = "add", 2 + 0;
    SUB = "sub", 2 + 0;
    MUL = "mul", 2 + 0;
    DIV = "div", 2 + 0;
    POWF = "powf", 2 + 0;
    MAX_PAIR = "max_pair", 2 + 0;
    NEG = "neg", 1 + 0;
    RECIP = "recip", 1 + 0;
    SQRT = "sqrt", 1 + 0;
    LOG = "log", 1 + 0;
    SIN = "sin", 1 + 0;
    COS = "cos", 1 + 0;
    EQUAL = "equal", 2 + 0;
    LOWER = "lower", 2 + 0;
    LOWER_EQUAL = "lower_equal", 2 + 0;
    BOOL_AND = "bool_and", 2 + 0;
    // condition, if true, if false
    SELECT = "select", 3 + 0;
    // input, min, max
    CLAMP = "clamp", 1 + 2;
    CAST = "cast", 1 + 0, [dtype: Type];

    // activations
    RELU = "relu", 1 + 0;
    SIGMOID = "sigmoid", 1 + 0;
    TANH = "tanh", 1 + 0;
    ELU = "elu", 1 + 0, [alpha: Float];
    GELU = "gelu", 1 + 0, [approximate: Str];
    SOFTMAX = "softmax", 1 + 0, [axis: Int];

    // reductions: input, axes
    MEAN_DIM = "mean_dim", 1 + 1, [keepdims: Int, noop_with_empty_axes: Int];
    SUM_DIM = "sum_dim", 1 + 1, [keepdims: Int, noop_with_empty_axes: Int];
    ARGMIN = "argmin", 1 + 0, [axis: Int, keepdims: Int, select_last_index: Int];

    // shape
    SHAPE = "shape", 1 + 0, [start: Int, end: Int];
    // input, shape
    RESHAPE = "reshape", 2 + 0, [allowzero: Int];
    // an empty `perm` reverses the dimensions
    PERMUTE = "permute", 1 + 0, [perm: Ints];
    // input, axes
    SQUEEZE = "squeeze_dims", 1 + 1;
    UNSQUEEZE = "unsqueeze_dims", 2 + 0;
    // input, shape
    EXPAND = "expand", 2 + 0;
    // input, repeats
    REPEAT = "repeat", 2 + 0;
    // input, starts, ends, axes, steps
    SLICE = "slice", 3 + 2;
    // input, pads, constant value, axes
    PAD = "pad", 2 + 2, [mode: Str];

    // indexing
    // input, indices
    TAKE = "take", 2 + 0, [axis: Int];
    GATHER_ND = "gather_nd", 2 + 0, [batch_dims: Int];
    // input, update, starts: a copy of the input with the update, of the same
    // rank, written over it from the start along each dimension
    UPDATE_SLICE = "update_slice", 3 + 0;
    // input, indices, updates
    SCATTER_ND = "scatter_nd", 3 + 0, [reduction: Str];
    // start, limit, delta
    RANGE = "range", 3 + 0;

    // neural network
    MATMUL = "matmul", 2 + 0;
    // input, weight, bias
    CONV = "conv", 2 + 1, [strides: Ints, pads: Ints, dilations: Ints, group: Int];
    CONV_TRANSPOSE = "conv_transpose", 2 + 1,
        [strides: Ints, pads: Ints, dilations: Ints, output_padding: Ints, group: Int];
    // input, scale, bias
    LAYER_NORM = "layer_norm", 2 + 1, [axis: Int, epsilon: Float];
    // signal, frame step, window, frame length
    STFT = "stft", 2 + 2, [onesided: Int];

    // quantized
    // a, quantized b, scales, zero points, bias
    MATMUL_NBITS = "matmul_nbits", 3 + 2, [K: Int, N: Int, bits: Int, block_size: Int];
    // quantized data, indices, scales, zero points
    GATHER_BLOCK_QUANTIZED = "gather_block_quantized", 3 + 1,
        [bits: Int, block_size: Int, gather_axis: Int, quantize_axis: Int];
}

/// Concatenates its operands.
pub static CAT: OpDef = OpDef {
    name: "runtime.cat",
    operands: Operands::Variadic,
    results: Some(1),
    attributes: &[attribute("axis", Kind::Int)],
};

/// Splits `input` along `axis`; the optional second operand gives the sizes.
pub static SPLIT: OpDef = OpDef {
    name: "runtime.split",
    operands: Operands::Fixed {
        required: 1,
        optional: 1,
    },
    results: None,
    attributes: &[attribute("axis", Kind::Int)],
};

/// Every operation of the dialect.
pub fn all() -> impl Iterator<Item = &'static OpDef> {
    FIXED.iter().copied().chain([&CAT, &SPLIT])
}

/// A use of an operation, printed only if it matches the definition.
pub struct Operation<'a> {
    pub def: &'static OpDef,
    pub results: &'a [&'a str],
    pub operands: &'a [&'a str],
    /// In the definition's order.
    pub attributes: &'a [(&'static str, &'a str)],
    pub operand_types: &'a [&'a str],
    pub result_types: &'a [&'a str],
}

impl Operation<'_> {
    fn verify(&self) -> Result<()> {
        let def = self.def;
        let count = self.operands.len();
        let fits = match def.operands {
            Operands::Fixed { required, optional } => count == required + optional,
            Operands::Variadic => count >= 1,
        };
        ensure!(fits, "{}: wrong number of operands ({count})", def.name);
        if let Operands::Fixed { required, .. } = def.operands {
            ensure!(
                !self.operand_types[..required].contains(&"none"),
                "{}: a required operand is missing",
                def.name
            );
        }
        let results = self.results.len();
        ensure!(
            def.results.map_or(results >= 1, |n| n == results),
            "{}: wrong number of results ({results})",
            def.name
        );
        ensure!(
            self.operand_types.len() == count && self.result_types.len() == results,
            "{}: type count mismatch",
            def.name
        );
        let names = self.attributes.iter().map(|(name, _)| *name);
        ensure!(
            names.eq(def.attributes.iter().map(|a| a.name)),
            "{}: attributes do not match the definition",
            def.name
        );
        for (attribute, (_, value)) in def.attributes.iter().zip(self.attributes) {
            let valid = match attribute.kind {
                Kind::Int => value.ends_with(" : i64"),
                Kind::Float => value.ends_with(" : f32"),
                Kind::Str => value.starts_with('"'),
                Kind::Ints => value.starts_with('['),
                Kind::Dense => value.starts_with("dense<"),
                Kind::Type => !value.is_empty() && value.bytes().all(|b| b.is_ascii_alphanumeric()),
            };
            ensure!(valid, "{}: bad value for `{}`", def.name, attribute.name);
        }
        Ok(())
    }

    /// Writes one line, indented for a function body.
    pub fn write(&self, out: &mut impl Write) -> Result<()> {
        self.verify()?;
        write!(out, "    ")?;
        if !self.results.is_empty() {
            write!(out, "{} = ", self.results.join(", "))?;
        }
        write!(out, "\"{}\"({})", self.def.name, self.operands.join(", "))?;
        for (index, (name, value)) in self.attributes.iter().enumerate() {
            let separator = if index == 0 { " {" } else { ", " };
            write!(out, "{separator}{name} = {value}")?;
        }
        if !self.attributes.is_empty() {
            write!(out, "}}")?;
        }
        let result_types = match self.result_types {
            [one] => one.to_string(),
            many => format!("({})", many.join(", ")),
        };
        writeln!(
            out,
            " : ({}) -> {result_types}",
            self.operand_types.join(", ")
        )
        .context("writing an operation")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn names_are_unique() {
        let mut seen = HashSet::new();
        for def in all() {
            assert!(seen.insert(def.name), "{}", def.name);
        }
    }

    #[test]
    fn names_outputs() {
        for input in ["d/m.v2.onnx.mlir", "d/m.v2.onnx"] {
            assert_eq!(
                output_path(Path::new(input)),
                Path::new("d/m.v2.runtime.mlir")
            );
        }
    }

    #[test]
    fn verifies_before_writing() {
        let operation = |operands, operand_types| Operation {
            def: &ADD,
            results: &["%2"],
            operands,
            attributes: &[],
            operand_types,
            result_types: &["tensor<1xf32>"],
        };
        let mut out = Vec::new();
        assert!(
            operation(&["%0"], &["tensor<1xf32>"])
                .write(&mut out)
                .is_err()
        );
        let missing = operation(&["%0", "%1"], &["tensor<1xf32>", "none"]);
        assert!(missing.write(&mut out).is_err());
        assert!(out.is_empty());
    }
}
