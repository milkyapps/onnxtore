//! Inference of element types, shapes and constant values, solved as one
//! constraint problem, and the rewriting of the module with what it finds.
//!
//! [`collect`] goes over the function once and writes down what each operation
//! says about its values, as constraints between *variables*: the element type,
//! the shape and the contents of every value.
//!
//! ```text
//! element(%3) = i64               is:   known, from a declared type or a constant
//! shape(%4) == shape(%3)          same: equal, whatever they turn out to be
//! contents(%5) <- shape_of(%4)    rule: follows from other values once they are known
//! ```
//!
//! [`solve`] joins the variables that are the same, then applies each rule again
//! whenever what it reads is better known, until nothing more can be learned.
//! Knowledge only grows, from unknown to partly known to known, so this ends.
//! Two facts that disagree are an error.
//!
//! [`rewrite`] puts what was learned into the module: an operation whose result
//! is known entirely becomes a `runtime.constant`, types say what is known, and
//! operations whose results nothing reads go.
//!
//! This first version is simple on purpose:
//!
//! - A dimension is a number or a symbolic expression in normal form
//!   ([`Dim`]). A `?` dimension of a signature argument becomes a symbol
//!   named for it, shared when two arguments give it the same name. A
//!   named `?` dimension of a signature result names the matching dimension
//!   of the value returned, through the same interned names — one name is
//!   one symbol across the function.
//!   `runtime.shape` reports such a dimension in its contents as that
//!   symbol — `shape(x)[0]` is `batch` — and the rules compute with these
//!   expressions: contents arithmetic builds sums and products of them
//!   (`shape(x)[0] + 1` is `batch + 1`), `cat` sums an axis of them, a
//!   `reshape` resolves `-1` from their quotients when the quotient is
//!   provably exact, while a target `expand` leaves a symbolic entry
//!   unknown. An expression the rules cannot act on costs a give-up, never
//!   an error, and nothing symbolic folds: a symbolic element is no
//!   constant's value and a symbolic dimension is written `?`.
//! - It follows the contents of tensors of at most [`TRACKED`] elements, which
//!   is what shapes are computed with.
//! - There are rules for the operations that shapes are usually computed with;
//!   any other operation only contributes the types it declares.
//! - Declared types are trusted.
//! - It takes each function by itself: a signature says all that is known of
//!   what flows in and out. Calls and operations with regions, such as loops,
//!   stay, with the types around them, and the block of a loop takes the types
//!   its header declares.
//!
//! # Improvements
//!
//! Knowing more:
//!
//! - [x] Symbolic dimensions: sums and products of symbols (`batch`, `p + 1`)
//!   in a normal form, instead of `None`. A `?` dimension of a signature
//!   argument is a named symbol, shared when two arguments give it the same
//!   name; `shape(x)[0]` is `batch` rather than unknown; contents arithmetic
//!   builds `batch + 1`, `cat` sums an axis to `2 * batch`, and a `reshape`
//!   to `[batch, 16, -1, 128]` of a `batch x 16 x 1024` tensor resolves its
//!   `-1` to `8` when the quotient is provably exact. A symbol is not spelled
//!   in module text: such a dimension is written `?`, and nothing symbolic
//!   folds. Joining symbols that must be equal is a separate item below.
//! - [x] Carry the ONNX `dim_params` into the `runtime` dialect as
//!   `runtime.dim_params`, so dimensions of the same name start as the same
//!   symbol (both inputs of the code predictor are `batch`). The pass
//!   consumes the names on results too: a named `?` dimension of a
//!   signature result names the matching dimension of the returned value.
//! - [ ] Join the symbols that operations require to be equal: the inner
//!   dimensions of `matmul`, the other dimensions of the operands of `cat`.
//! - [ ] Rank as a variable of its own, so that variables for each dimension
//!   can be made once a rank is known.
//! - [ ] Rules that run backwards: the inner dimension of `matmul` from either
//!   operand, an operand of a broadcast from its result when the other operand
//!   is known not to be one, the input of `reshape` from its output.
//! - [ ] Constraints that wait instead of giving up: broadcasting ("equal, or
//!   one of them is 1") and `squeeze` without axes, decided once more is known.
//! - [ ] Contents of tensors of any rank for `slice`, `cat`, `take` and
//!   `permute`, which are only followed in one dimension now.
//! - [ ] Follow calls and loops: what a function is given and gives back, and
//!   what a loop carries from one iteration to the next.
//!
//! Rules:
//!
//! - [ ] Rules for the operations without any: `conv`, `conv_transpose`,
//!   `pad`, `repeat`, `gather_nd`, `stft`, and `split` (several results);
//!   contents for `relu`, `max_pair`, `argmin`, `sum_dim` and `mean_dim`; and
//!   `range` over floats.
//! - [ ] One source of truth for shapes: the runtime's own shape functions
//!   (`broadcast_dims`, `slice`, `reshape`) made generic over the dimension
//!   type and shared, so that rules and runtime cannot disagree.
//! - [ ] Fold with the runtime itself: once every operand of an operation is a
//!   known constant, call the runtime's implementation, which folds any
//!   operation exactly, floats included.
//!
//! Rewriting:
//!
//! - [ ] Remove what changes nothing: a `slice` that keeps everything (the
//!   per-layer slices of the causal mask), a `reshape` or `expand` to the same
//!   shape, adding zero, multiplying by one.
//! - [ ] Merge duplicates, the same operation on the same operands, such as
//!   the two identical `range`s of the causal mask.
//! - [ ] Write large folded constants to the weights file, instead of leaving
//!   them unfolded above the inline limit.
//!
//! Trust and checking:
//!
//! - [ ] Check declared types instead of trusting them. An exporter that
//!   recorded a traced size as a number, for a dimension that varies, would
//!   have it folded wrongly; declared dimensions of intermediate values could
//!   be hints that rules confirm.
//! - [ ] Say where both facts of a contradiction come from, not only the
//!   constraint that found it.
//! - [ ] Compare with what runs: `--timings` records the shapes of every call,
//!   to check against what was inferred for every model of the catalog.
//!
//! Debugging:
//!
//! - [ ] Print the solution as well as the graph: what each variable ended up
//!   as.
//! - [ ] The graph in Graphviz's format, for models too large to read as text.
//!
//! What builds on it:
//!
//! - [ ] Slicing by demand: compute only the rows an output needs, with a
//!   function for each position, which drops the code predictor's 14 unused
//!   heads.
//! - [ ] Reuse across calls: turn a causal model without a cache into a step
//!   function with explicit state (keys and values), as `talker_cache` was by
//!   hand.

mod collect;
/// Symbolic dimensions, in their own normal form. `Fact::Shape` holds `Dim`s,
/// `collect` names a signature argument's unknown dimensions with
/// `Dim::sym`, and `Scalar` carries one for a dimension read out of a shape;
/// the rules compute with them through this module's `add`/`mul`/`neg` and
/// `div_exact`.
mod dim;
mod rewrite;
mod rules;
mod solve;

use std::collections::BTreeMap;
use std::fmt;

use dim::Dim;

use anyhow::{Context, Result};

use super::{OptContext, Pass};
use crate::mlir::ast::Module;
use crate::mlir::dialects::runtime::UNKNOWN;
use rules::Rule;

/// The most elements of a tensor whose values are followed.
const TRACKED: usize = 1024;

/// The most items of a list shown in the constraint graph.
const SHOWN: usize = 8;

/// The pass.
pub struct Infer;

impl Pass for Infer {
    fn name(&self) -> &'static str {
        "infer"
    }

    fn run(&self, module: &mut Module, context: &mut OptContext) -> Result<bool> {
        let several = !module.callees.is_empty();
        let (mut variables, mut constraints, mut known) = (0, 0, 0);
        let mut changes = rewrite::Changes::default();
        // The line of each signature in the module: the first follows its own
        // first line and the declarations.
        let mut line = 2 + module.externals.len();
        for function in module.callees.iter_mut().chain([&mut module.function]) {
            // As read: rewriting changes how many lines it takes.
            let lines = function.lines();
            let problem = collect::collect(function, line);
            if context.debug() {
                if several {
                    context.writeln(format_args!("@{}", function.name));
                }
                context.write(&problem);
            }
            let solved = solve::solve(&problem);
            let solution = match several {
                true => solved.with_context(|| format!("in @{}", function.name))?,
                false => solved?,
            };
            changes.add(rewrite::rewrite(function, &problem, &solution));
            variables += problem.variables();
            constraints += problem.entries.len();
            known += solution.known();
            line += lines;
        }
        context.writeln(format_args!(
            "{variables} variables, {constraints} constraints, {known} variables known after \
             solving"
        ));
        context.writeln(format_args!(
            "{} types refined, {} operations folded, {} removed",
            changes.types, changes.folded, changes.removed
        ));
        Ok(changes.any())
    }
}

/// A value of the function, an argument or a result, by its place in
/// [`Problem::values`].
pub type Value = usize;

/// What a variable is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aspect {
    Element,
    Shape,
    Contents,
}

const ASPECTS: [Aspect; 3] = [Aspect::Element, Aspect::Shape, Aspect::Contents];

/// One aspect of one value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Var {
    pub value: Value,
    pub aspect: Aspect,
}

impl Var {
    fn index(self) -> usize {
        self.value * ASPECTS.len() + self.aspect as usize
    }
}

/// What is known of a variable.
#[derive(Clone, Debug, PartialEq)]
pub enum Fact {
    /// The element type, as MLIR spells it: `f32`, `i64`, `i1`.
    Element(String),
    /// The dimensions; `None` is one not known. A known one is a [`Dim`]: a
    /// number, or an expression — the unknown dimensions of a signature
    /// argument are named symbols.
    Shape(Vec<Option<Dim>>),
    /// The elements in row-major order; `None` is one not known.
    Contents(Vec<Option<Scalar>>),
}

/// An element: integers and booleans as `Int`, floats as `Float`, held
/// exactly, and a dimension's symbolic value as `Symbolic`.
#[derive(Clone, Debug)]
pub enum Scalar {
    Int(i64),
    Float(f64),
    /// A value that is a dimension expression rather than a number: the
    /// contents of `runtime.shape` carry one for each symbolic dimension,
    /// `shape(x)[0]` being `batch`. Nothing writes one into the module:
    /// `encode` refuses it, so it never folds, and a type spells it `?`.
    Symbolic(Dim),
}

impl PartialEq for Scalar {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => a == b,
            // Bit for bit, so that a NaN equals itself.
            (Self::Float(a), Self::Float(b)) => a.to_bits() == b.to_bits(),
            // Expressions are equal when their normal forms are.
            (Self::Symbolic(a), Self::Symbolic(b)) => a == b,
            _ => false,
        }
    }
}

/// What one operation, or the signature, says.
#[derive(Clone, Debug, PartialEq)]
pub enum Constraint {
    /// The variable is known.
    Is(Var, Fact),
    /// The two variables are equal.
    Same(Var, Var),
    /// Once `inputs` are known well enough, `output` follows from them.
    Rule {
        rule: Rule,
        inputs: Vec<Value>,
        output: Var,
    },
}

/// A constraint and where it comes from.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub constraint: Constraint,
    /// The line of the module.
    pub line: usize,
}

/// Everything [`collect`] wrote down: the constraint graph.
#[derive(Debug, Default)]
pub struct Problem {
    /// The names of the values, such as `%arg0` and `%12`.
    pub values: Vec<String>,
    pub entries: Vec<Entry>,
    /// What is on each line, for printing.
    pub headers: BTreeMap<usize, String>,
}

impl Problem {
    pub fn variables(&self) -> usize {
        self.values.len() * ASPECTS.len()
    }

    fn var(&self, var: Var) -> String {
        let aspect = match var.aspect {
            Aspect::Element => "element",
            Aspect::Shape => "shape",
            Aspect::Contents => "contents",
        };
        format!("{aspect}({})", self.values[var.value])
    }

    /// A constraint as one line: `shape(%2) <- broadcast(%0, %1)`.
    pub fn show(&self, constraint: &Constraint) -> String {
        match constraint {
            Constraint::Is(var, fact) => format!("{} = {fact}", self.var(*var)),
            Constraint::Same(a, b) => format!("{} == {}", self.var(*a), self.var(*b)),
            Constraint::Rule {
                rule,
                inputs,
                output,
            } => {
                let names: Vec<&str> = inputs.iter().map(|v| self.values[*v].as_str()).collect();
                format!("{} <- {rule}({})", self.var(*output), names.join(", "))
            }
        }
    }
}

/// The constraint graph, line by line of the module.
impl fmt::Display for Problem {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        writeln!(
            f,
            "constraint graph: {} values, {} variables, {} constraints",
            self.values.len(),
            self.variables(),
            self.entries.len()
        )?;
        let mut line = None;
        for entry in &self.entries {
            if line != Some(entry.line) {
                line = Some(entry.line);
                let header = self.headers.get(&entry.line).map_or("", String::as_str);
                writeln!(f, "line {}: {header}", entry.line)?;
            }
            writeln!(f, "  {}", self.show(&entry.constraint))?;
        }
        Ok(())
    }
}

/// `[a, b, …]`, with `?` for what is not known, and only the first few of a
/// long list.
fn list<T: fmt::Display>(f: &mut fmt::Formatter, items: &[Option<T>]) -> fmt::Result {
    f.write_str("[")?;
    for (index, item) in items.iter().take(SHOWN).enumerate() {
        if index > 0 {
            f.write_str(", ")?;
        }
        match item {
            Some(item) => write!(f, "{item}")?,
            None => f.write_str("?")?,
        }
    }
    if items.len() > SHOWN {
        write!(f, ", … {} in all", items.len())?;
    }
    f.write_str("]")
}

impl fmt::Display for Fact {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Fact::Element(element) => f.write_str(element),
            Fact::Shape(dims) => list(f, dims),
            Fact::Contents(items) => list(f, items),
        }
    }
}

impl fmt::Display for Scalar {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Scalar::Int(value) => write!(f, "{value}"),
            // Debug, which switches to an exponent for very large or small values.
            Scalar::Float(value) => write!(f, "{value:?}"),
            Scalar::Symbolic(dim) => write!(f, "{dim}"),
        }
    }
}

/// What is known of one value, as rules read it.
#[derive(Clone, Copy, Debug, Default)]
pub struct View<'a> {
    pub element: Option<&'a str>,
    pub shape: Option<&'a [Option<Dim>]>,
    pub contents: Option<&'a [Option<Scalar>]>,
}

/// What a `tensor<...>` type says: the element type and the dimensions, each
/// `None` if it does not say. The dimensions stay `i64`: no symbol exists in
/// type text, so this reads numbers only.
pub(super) fn read_type(text: &str) -> (Option<&str>, Option<Vec<Option<i64>>>) {
    let Some(inner) = text
        .strip_prefix("tensor<")
        .and_then(|t| t.strip_suffix('>'))
    else {
        return (None, None);
    };
    let mut parts: Vec<&str> = inner.split('x').collect();
    let element = parts.pop().filter(|element| *element != UNKNOWN);
    let dims = match parts.as_slice() {
        ["*"] => None,
        dims => dims
            .iter()
            .map(|dim| match *dim {
                "?" => Some(None),
                number => number.parse().ok().map(Some),
            })
            .collect(),
    };
    (element, dims)
}

/// The type of a value of which this much is known, or `None` if nothing is.
/// A known dimension prints its number; a symbolic one prints `?`, because
/// only numbers and `?` are valid dimension text in a module — what
/// `runtime2llvm` parses. Symbolic knowledge stays in the solver.
fn write_type(element: Option<&str>, shape: Option<&[Option<Dim>]>) -> Option<String> {
    if element.is_none() && shape.is_none() {
        return None;
    }
    let mut text = String::from("tensor<");
    match shape {
        Some(dims) => {
            for dim in dims {
                match dim {
                    Some(Dim::Const(size)) => text += &format!("{size}x"),
                    Some(_) | None => text += "?x",
                }
            }
        }
        None => text += "*x",
    }
    text += element.unwrap_or(UNKNOWN);
    text.push('>');
    Some(text)
}

/// Bytes per element of the element types whose values are followed.
fn size(element: &str) -> Option<usize> {
    Some(match element {
        "i1" | "i8" | "ui8" => 1,
        "i16" | "ui16" => 2,
        "i32" | "ui32" | "f32" => 4,
        "i64" | "f64" => 8,
        _ => return None,
    })
}

/// An integer in the range of `element`, dropping high bits as the runtime does.
fn wrap(value: i128, element: &str) -> Option<i64> {
    Some(match element {
        "i8" => i64::from(value as i8),
        "i16" => i64::from(value as i16),
        "i32" => i64::from(value as i32),
        "i64" => value as i64,
        "ui8" => i64::from(value as u8),
        "ui16" => i64::from(value as u16),
        "ui32" => i64::from(value as u32),
        _ => return None,
    })
}

/// One element from its little-endian bytes.
fn decode(element: &str, bytes: &[u8]) -> Option<Scalar> {
    let int = |value: i128| wrap(value, element).map(Scalar::Int);
    match (element, bytes) {
        ("i1", [byte]) => Some(Scalar::Int(i64::from(*byte != 0))),
        ("i8", [byte]) => int(i128::from(*byte as i8)),
        ("ui8", [byte]) => int(i128::from(*byte)),
        ("i16", _) => int(i128::from(i16::from_le_bytes(bytes.try_into().ok()?))),
        ("ui16", _) => int(i128::from(u16::from_le_bytes(bytes.try_into().ok()?))),
        ("i32", _) => int(i128::from(i32::from_le_bytes(bytes.try_into().ok()?))),
        ("ui32", _) => int(i128::from(u32::from_le_bytes(bytes.try_into().ok()?))),
        ("i64", _) => int(i128::from(i64::from_le_bytes(bytes.try_into().ok()?))),
        ("f32", _) => Some(Scalar::Float(f64::from(f32::from_le_bytes(
            bytes.try_into().ok()?,
        )))),
        ("f64", _) => Some(Scalar::Float(f64::from_le_bytes(bytes.try_into().ok()?))),
        _ => None,
    }
}

/// Appends one element's little-endian bytes, if it fits the element type.
/// A `Symbolic` value fits none: the final arm gives up, so a symbolic
/// element is never folded into a constant.
fn encode(element: &str, scalar: Scalar, out: &mut Vec<u8>) -> Option<()> {
    match (element, scalar) {
        ("i1", Scalar::Int(value)) => out.push(u8::from(value != 0)),
        ("f32", Scalar::Float(value)) => {
            let single = value as f32;
            // Only values that already are `f32` are held for it.
            (f64::from(single).to_bits() == value.to_bits()).then_some(())?;
            out.extend_from_slice(&single.to_le_bytes());
        }
        ("f64", Scalar::Float(value)) => out.extend_from_slice(&value.to_le_bytes()),
        (_, Scalar::Int(value)) => {
            (wrap(i128::from(value), element)? == value).then_some(())?;
            let bytes = value.to_le_bytes();
            out.extend_from_slice(&bytes[..size(element)?]);
        }
        _ => return None,
    }
    Some(())
}

/// A `dense<...> : tensor<...>` attribute, as the dialect writes it.
pub(super) struct Literal {
    element: String,
    pub(super) dims: Vec<i64>,
    /// `None` if there are too many to follow, or of a type that is not followed.
    pub(super) contents: Option<Vec<Option<Scalar>>>,
}

impl Literal {
    pub(super) fn read(text: &str) -> Option<Self> {
        let (payload, r#type) = text.strip_prefix("dense<")?.rsplit_once("> : ")?;
        let (element, dims) = read_type(r#type);
        let element = element?.to_string();
        let dims: Vec<i64> = dims?.into_iter().collect::<Option<_>>()?;
        let count = dims
            .iter()
            .try_fold(1usize, |n, d| n.checked_mul(usize::try_from(*d).ok()?))?;
        let contents = (count <= TRACKED)
            .then(|| Self::elements(payload, &element, count))
            .flatten();
        Some(Self {
            element,
            dims,
            contents,
        })
    }

    fn elements(payload: &str, element: &str, count: usize) -> Option<Vec<Option<Scalar>>> {
        if payload.is_empty() {
            return (count == 0).then(Vec::new);
        }
        let items: Vec<Option<Scalar>> = match payload
            .strip_prefix("\"0x")
            .and_then(|p| p.strip_suffix('"'))
        {
            Some(hex) => {
                let digit = |b: u8| char::from(b).to_digit(16);
                let bytes: Vec<u8> = hex
                    .as_bytes()
                    .chunks(2)
                    .map(|pair| match pair {
                        [high, low] => Some((digit(*high)? << 4 | digit(*low)?) as u8),
                        _ => None,
                    })
                    .collect::<Option<_>>()?;
                let size = size(element)?;
                (bytes.len() == count * size).then_some(())?;
                bytes
                    .chunks(size)
                    .map(|b| decode(element, b).map(Some))
                    .collect::<Option<_>>()?
            }
            // Booleans, spelled out and nested.
            None => payload
                .split(['[', ']', ',', ' '])
                .filter(|flag| !flag.is_empty())
                .map(|flag| match flag {
                    "true" => Some(Some(Scalar::Int(1))),
                    "false" => Some(Some(Scalar::Int(0))),
                    _ => None,
                })
                .collect::<Option<_>>()?,
        };
        (items.len() == count).then_some(items)
    }
}

#[cfg(test)]
mod tests;
