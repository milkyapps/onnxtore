//! Lowers `<name>.runtime.mlir` to textual LLVM IR, `<name>.ll`.
//!
//! The module defines one function,
//!
//! ```c
//! void onnxtore_<name>_run(Runtime *rt, Tensor *const *inputs, Tensor **outputs);
//! ```
//!
//! alongside
//! a description of the model, `onnxtore_<name>_info` (see [`Info`]), and
//! nothing else is exported.
//!
//! The function takes the model inputs and returns its outputs in the order of the MLIR
//! function. Inputs are borrowed and the caller owns the outputs. Each operation
//! becomes a call into `runtime` (see [`abi`]), and every intermediate
//! tensor is released right after its last use. Small constants become constant
//! globals; weights are fetched by name from the model's weights file.

mod abi;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};

use crate::mlir;
use crate::mlir::dialects::runtime::{self, Kind, OpDef};
use crate::mlir::parse::{self, Op, Signature};
use abi::Type;

/// `<name>.ll`, given `<name>.runtime.mlir` or the optimized
/// `<name>.runtime.opt.mlir`.
pub fn output_path(path: &Path) -> PathBuf {
    let file = path.file_name().unwrap_or_default().to_string_lossy();
    match file.strip_suffix(".runtime.opt.mlir") {
        Some(name) => path.with_file_name(format!("{name}.ll")),
        None => path.with_extension("").with_extension("ll"),
    }
}

/// Writes the LLVM IR of `input` next to it.
pub fn lower(input: &Path, report: &dyn Fn(f64)) -> Result<()> {
    let dest = output_path(input);
    let name = symbol_name(&dest);
    // Each pass reads the whole module, and counts for half.
    let first = |done: f64| report(done / 2.0);
    let second = |done: f64| report(0.5 + done / 2.0);
    mlir::generate(&dest, |out| {
        // The first pass finds where each value dies.
        let lifetimes = Lifetimes::read(mlir::open(input, &first)?)?;
        emit(mlir::open(input, &second)?, &lifetimes, &name, out)
    })
}

/// The file name, without extension, as part of a C identifier.
pub(crate) fn symbol_name(path: &Path) -> String {
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    stem.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

/// A line of the module that matters.
enum Item<'a> {
    /// The quoted file name of the weights.
    Weights(&'a str),
    Signature(Signature<'a>),
    /// With its position among the operations.
    Op(usize, Op<'a>),
}

/// Calls `visit` on the signature and then on every operation, the return last.
fn walk(mut input: impl BufRead, mut visit: impl FnMut(Item) -> Result<()>) -> Result<()> {
    let mut line = String::new();
    let mut number = 0;
    let mut index = None;
    loop {
        line.clear();
        number += 1;
        ensure!(
            input.read_line(&mut line)? > 0,
            "line {number}: the function never returns"
        );
        let text = line.trim();
        let done = (|| -> Result<bool> {
            match index {
                None if text.starts_with("func.func ") => {
                    visit(Item::Signature(parse::signature(text)?))?;
                    index = Some(0);
                }
                None => {
                    if let Some(list) = text.strip_prefix("module attributes {") {
                        let list = list.strip_suffix("} {").context("bad module line")?;
                        for (name, value) in parse::attributes(list)? {
                            if let ("runtime.weights", Some(file)) = (name, value) {
                                visit(Item::Weights(file))?;
                            }
                        }
                    }
                }
                Some(position) => {
                    let op = parse::op(text)?;
                    let returns = op.name == "func.return";
                    visit(Item::Op(position, op))?;
                    index = Some(position + 1);
                    return Ok(returns);
                }
            }
            Ok(false)
        })()
        .with_context(|| format!("line {number}"))?;
        if done {
            return Ok(());
        }
    }
}

#[derive(Default)]
struct Lifetimes {
    /// The position of the last operation reading each value.
    last_use: HashMap<String, usize>,
    /// Values the function returns, which the caller ends up owning.
    returned: HashSet<String>,
}

impl Lifetimes {
    fn read(input: impl BufRead) -> Result<Self> {
        let mut found = Self::default();
        walk(input, |item| {
            if let Item::Op(index, op) = item {
                for operand in &op.operands {
                    if op.name == "func.return" {
                        found.returned.insert(operand.to_string());
                    } else {
                        found.last_use.insert(operand.to_string(), index);
                    }
                }
            }
            Ok(())
        })?;
        Ok(found)
    }
}

/// The function being built. Globals go straight to the output, since weights
/// are large; the body is kept until they are all written.
struct Module<'a, W> {
    out: &'a mut W,
    body: String,
    declarations: BTreeMap<String, abi::Function>,
    /// LLVM value of each MLIR value.
    values: HashMap<String, String>,
    /// MLIR values this function owns and has yet to release.
    owned: HashSet<String>,
    globals: usize,
    /// The global holding the weights file name.
    pack: Option<String>,
    info: Info,
}

fn emit(
    input: impl BufRead,
    lifetimes: &Lifetimes,
    name: &str,
    out: &mut impl Write,
) -> Result<()> {
    let mut module = Module {
        out,
        body: String::new(),
        declarations: BTreeMap::new(),
        values: HashMap::new(),
        owned: HashSet::new(),
        globals: 0,
        pack: None,
        info: Info::default(),
    };
    let defs: HashMap<&str, &OpDef> = runtime::all().map(|d| (d.name, d)).collect();
    let mut results = 0;
    let mut operations = 0u64;
    walk(input, |item| match item {
        Item::Weights(file) => {
            module.pack = Some(module.string(file)?);
            module.info.line(&["weights", &text(file)?])
        }
        Item::Signature(signature) => {
            module.info.signature(&signature)?;
            results = signature.results.len();
            module.arguments(&signature)
        }
        Item::Op(_, op) if op.name == "func.return" => {
            ensure!(op.operands.len() == results, "wrong number of results");
            module.finish(&op.operands)
        }
        Item::Op(index, op) => {
            let def = defs
                .get(op.name)
                .with_context(|| format!("unknown operation {}", op.name))?;
            if !matches!(
                def.name,
                "runtime.none" | "runtime.constant" | "runtime.weight"
            ) {
                operations += 1;
            }
            module
                .operation(def, &op)
                .with_context(|| format!("lowering {}", op.name))?;
            module.release_dead(index, &op, lifetimes)
        }
    })?;

    let Module {
        out,
        body,
        declarations,
        mut info,
        ..
    } = module;
    info.line(&["operations", &operations.to_string()])?;
    write!(
        out,
        "@onnxtore_{name}_info = constant [{} x i8] c\"",
        info.0.len() + 1
    )?;
    for byte in info.0.bytes() {
        write_byte(out, byte)?;
    }
    writeln!(out, "\\00\"")?;
    writeln!(out)?;
    writeln!(
        out,
        "define void @onnxtore_{name}_run(ptr %rt, ptr %inputs, ptr %outputs) {{"
    )?;
    writeln!(out, "entry:\n{body}  ret void\n}}\n")?;
    for function in declarations.values() {
        let parameters: Vec<&str> = function.parameters.iter().map(|t| t.llvm()).collect();
        writeln!(
            out,
            "declare {} @{}({})",
            function.returns.llvm(),
            function.name,
            parameters.join(", ")
        )?;
    }
    Ok(())
}

/// What a host needs to call the model, as tab-separated lines:
///
/// ```text
/// weights    <file name>
/// input      <element type> <dimensions> <name>
/// output     <element type> <dimensions> <name>
/// operations <count>
/// ```
///
/// `operations` counts the calls that compute something, which excludes those
/// fetching constants and weights.
///
/// Dimensions are comma separated, `?` being dynamic. An unknown rank is `*`
/// and an unknown element type `?`.
#[derive(Default)]
struct Info(String);

impl Info {
    fn line(&mut self, fields: &[&str]) -> Result<()> {
        ensure!(
            fields.iter().all(|f| !f.contains(['\t', '\n', '\0'])),
            "a name contains a control character"
        );
        self.0 += &fields.join("\t");
        self.0.push('\n');
        Ok(())
    }

    fn signature(&mut self, signature: &Signature) -> Result<()> {
        for (kind, params) in [
            ("input", &signature.arguments),
            ("output", &signature.results),
        ] {
            for (index, param) in params.iter().enumerate() {
                let name = match param.attributes.iter().find(|a| a.0 == "runtime.name") {
                    Some((_, Some(literal))) => text(literal)?,
                    _ => format!("{kind}{index}"),
                };
                let shape = param
                    .r#type
                    .strip_prefix("tensor<")
                    .and_then(|t| t.strip_suffix('>'))
                    .with_context(|| format!("{name} is not a tensor"))?;
                let mut parts: Vec<&str> = shape.split('x').collect();
                let element = match parts.pop() {
                    Some(runtime::UNKNOWN) | None => "?",
                    Some(element) => element,
                };
                self.line(&[kind, element, &parts.join(","), &name])?;
            }
        }
        Ok(())
    }
}

/// The text of an MLIR string literal.
fn text(literal: &str) -> Result<String> {
    Ok(String::from_utf8(mlir::unquote(literal)?)?)
}

/// `%12` is `%v12`: LLVM requires plain numbers to be consecutive.
fn local(value: &str) -> Result<String> {
    let name = value.strip_prefix('%').context("expected a value name")?;
    Ok(match name.bytes().all(|b| b.is_ascii_digit()) {
        true => format!("%v{name}"),
        false => value.to_string(),
    })
}

impl<W: Write> Module<'_, W> {
    fn line(&mut self, text: &str) {
        self.body += "  ";
        self.body += text;
        self.body.push('\n');
    }

    fn arguments(&mut self, signature: &Signature) -> Result<()> {
        for (index, argument) in signature.arguments.iter().enumerate() {
            let value = local(argument.id)?;
            if let Some((_, Some(name))) =
                argument.attributes.iter().find(|a| a.0 == "runtime.name")
            {
                self.line(&format!("; input {index}: {name}"));
            }
            self.line(&format!(
                "{value}.addr = getelementptr inbounds ptr, ptr %inputs, i64 {index}"
            ));
            self.line(&format!("{value} = load ptr, ptr {value}.addr"));
            self.values.insert(argument.id.to_string(), value);
        }
        for (index, result) in signature.results.iter().enumerate() {
            if let Some((_, Some(name))) = result.attributes.iter().find(|a| a.0 == "runtime.name")
            {
                self.line(&format!("; output {index}: {name}"));
            }
        }
        Ok(())
    }

    fn value(&self, name: &str) -> Result<&str> {
        self.values
            .get(name)
            .map(String::as_str)
            .with_context(|| format!("{name} is used before it is defined"))
    }

    /// Records the declaration of `function` and writes a call to it.
    fn call(
        &mut self,
        function: abi::Function,
        result: Option<&str>,
        arguments: &[String],
    ) -> Result<()> {
        // `arguments` leaves out the runtime, which every function takes first.
        ensure!(
            arguments.len() + 1 == function.parameters.len(),
            "{}: wrong number of arguments",
            function.name
        );
        let mut list = String::from("ptr %rt");
        for (r#type, argument) in function.parameters[1..].iter().zip(arguments) {
            write!(list, ", {} {argument}", r#type.llvm())?;
        }
        let assign = result.map_or(String::new(), |r| format!("{r} = "));
        let returns = function.returns.llvm();
        self.line(&format!(
            "{assign}call {returns} @{}({list})",
            function.name
        ));
        self.declarations.insert(function.name.clone(), function);
        Ok(())
    }

    fn operation(&mut self, def: &OpDef, op: &Op) -> Result<()> {
        let Some(function) = abi::operation(def) else {
            // `runtime.none`
            for result in &op.results {
                self.values.insert(result.to_string(), "null".into());
            }
            return Ok(());
        };
        let operands = op
            .operands
            .iter()
            .map(|o| self.value(o).map(String::from))
            .collect::<Result<Vec<_>>>()?;
        let attribute = |name: &str| {
            op.attributes
                .iter()
                .find(|a| a.0 == name)
                .and_then(|a| a.1)
                .with_context(|| format!("missing attribute `{name}`"))
        };

        let mut arguments = Vec::new();
        if def.name == "runtime.constant" {
            let constant = Dense::parse(attribute("value")?)?;
            let dims = self.int_array(&constant.dims)?;
            let (data, bytes) = self.data(&constant)?;
            arguments = vec![
                abi::dtype(constant.element)?.to_string(),
                constant.dims.len().to_string(),
                dims,
                data,
                bytes.to_string(),
            ];
        } else if def.name == "runtime.weight" {
            let pack = self
                .pack
                .clone()
                .context("the module names no weights file")?;
            arguments = vec![pack, self.string(attribute("name")?)?];
        } else if def.name == "runtime.cat" {
            let array = self.pointer_array(&op.results, &operands)?;
            arguments = vec![array, operands.len().to_string()];
            arguments.push(integer(attribute("axis")?)?.to_string());
        } else {
            arguments.extend(operands);
            for definition in def.attributes {
                let value = attribute(definition.name)?;
                match definition.kind {
                    Kind::Int => arguments.push(integer(value)?.to_string()),
                    Kind::Float => arguments.push(float(value)?),
                    Kind::Str => {
                        let text = value.trim_matches('"');
                        arguments.push(abi::code(definition.name, text)?.to_string());
                    }
                    Kind::Type => arguments.push(abi::dtype(value)?.to_string()),
                    Kind::Ints => {
                        let list = value.trim_start_matches('[').trim_end_matches(']');
                        let items = parse::split(list)?
                            .iter()
                            .map(|v| v.parse().context("bad integer list"))
                            .collect::<Result<Vec<i64>>>()?;
                        arguments.push(self.int_array(&items)?);
                        arguments.push(items.len().to_string());
                    }
                    Kind::Dense => {
                        let constant = Dense::parse(value)?;
                        let (data, bytes) = self.data(&constant)?;
                        arguments.push(abi::dtype(constant.element)?.to_string());
                        arguments.push(data);
                        arguments.push(bytes.to_string());
                    }
                }
            }
        }

        if function.returns == Type::Void {
            // Several results, written through an array.
            let first = local(op.results.first().context("no results")?)?;
            let count = op.results.len();
            let array = format!("{first}.results");
            self.line(&format!("{array} = alloca [{count} x ptr]"));
            arguments.push(array.clone());
            arguments.push(count.to_string());
            self.call(function, None, &arguments)?;
            for (index, result) in op.results.iter().enumerate() {
                let value = local(result)?;
                self.line(&format!(
                    "{value}.addr = getelementptr inbounds ptr, ptr {array}, i64 {index}"
                ));
                self.line(&format!("{value} = load ptr, ptr {value}.addr"));
                self.values.insert(result.to_string(), value);
            }
        } else {
            let [result] = op.results.as_slice() else {
                anyhow::bail!("expected one result");
            };
            let value = local(result)?;
            self.call(function, Some(&value), &arguments)?;
            self.values.insert(result.to_string(), value);
        }
        self.owned.extend(op.results.iter().map(|r| r.to_string()));
        Ok(())
    }

    /// Releases what `op` was the last to read, and results nothing will read.
    fn release_dead(&mut self, index: usize, op: &Op, lifetimes: &Lifetimes) -> Result<()> {
        for name in op.operands.iter().chain(&op.results) {
            let dead = lifetimes
                .last_use
                .get(*name)
                .is_none_or(|last| *last <= index);
            // Removing it also keeps a repeated operand from being released twice.
            if dead && !lifetimes.returned.contains(*name) && self.owned.remove(*name) {
                let value = self.value(name)?.to_string();
                self.call(abi::release(), None, &[value])?;
            }
        }
        Ok(())
    }

    /// Hands the returned values to the caller.
    fn finish(&mut self, returned: &[&str]) -> Result<()> {
        for (index, name) in returned.iter().enumerate() {
            let mut value = self.value(name)?.to_string();
            // An owned value is passed on once. Anything else (an input, or the
            // same value again) needs a reference of its own.
            if !self.owned.remove(*name) && value != "null" {
                let copy = format!("%out{index}");
                self.call(abi::retain(), Some(&copy), &[value])?;
                value = copy;
            }
            let address = format!("%out{index}.addr");
            self.line(&format!(
                "{address} = getelementptr inbounds ptr, ptr %outputs, i64 {index}"
            ));
            self.line(&format!("store ptr {value}, ptr {address}"));
        }
        ensure!(self.owned.is_empty(), "values were never released");
        Ok(())
    }

    /// A stack array holding `values`.
    fn pointer_array(&mut self, results: &[&str], values: &[String]) -> Result<String> {
        let array = format!("{}.inputs", local(results.first().context("no result")?)?);
        self.line(&format!("{array} = alloca [{} x ptr]", values.len()));
        for (index, value) in values.iter().enumerate() {
            let address = format!("{array}.{index}");
            self.line(&format!(
                "{address} = getelementptr inbounds ptr, ptr {array}, i64 {index}"
            ));
            self.line(&format!("store ptr {value}, ptr {address}"));
        }
        Ok(array)
    }

    fn global(&mut self) -> String {
        self.globals += 1;
        format!("@data{}", self.globals - 1)
    }

    /// A constant `i64` array, or null when empty.
    fn int_array(&mut self, items: &[i64]) -> Result<String> {
        if items.is_empty() {
            return Ok("null".into());
        }
        let name = self.global();
        let list: Vec<String> = items.iter().map(|i| format!("i64 {i}")).collect();
        writeln!(
            self.out,
            "{name} = private constant [{} x i64] [{}]",
            items.len(),
            list.join(", ")
        )?;
        Ok(name)
    }

    /// A NUL-terminated copy of an MLIR string literal.
    fn string(&mut self, literal: &str) -> Result<String> {
        let text = mlir::unquote(literal)?;
        ensure!(!text.contains(&0), "a name contains a NUL byte");
        let name = self.global();
        write!(
            self.out,
            "{name} = private constant [{} x i8] c\"",
            text.len() + 1
        )?;
        for byte in text {
            write_byte(self.out, byte)?;
        }
        writeln!(self.out, "\\00\"")?;
        Ok(name)
    }

    /// A constant byte array with the elements, and its length.
    fn data(&mut self, constant: &Dense) -> Result<(String, usize)> {
        let name = self.global();
        // Not `unnamed_addr`: the runtime may tell constants apart by address.
        write!(self.out, "{name} = private constant ")?;
        let bytes = constant.write(self.out)?;
        writeln!(self.out, ", align 16")?;
        Ok((name, bytes))
    }
}

/// `dense<...> : tensor<...>`, as the dialect writes it.
struct Dense<'a> {
    payload: &'a str,
    dims: Vec<i64>,
    element: &'a str,
}

impl<'a> Dense<'a> {
    fn parse(text: &'a str) -> Result<Self> {
        let (payload, r#type) = text
            .strip_prefix("dense<")
            .and_then(|t| t.rsplit_once("> : tensor<"))
            .context("expected a dense tensor")?;
        let mut parts: Vec<&str> = r#type
            .strip_suffix('>')
            .context("unterminated tensor type")?
            .split('x')
            .collect();
        let element = parts.pop().context("tensor without an element type")?;
        let dims = parts
            .iter()
            .map(|d| d.parse().context("a constant needs a static shape"))
            .collect::<Result<_>>()?;
        Ok(Self {
            payload,
            dims,
            element,
        })
    }

    /// Writes `[N x i8] c"..."` and returns N.
    fn write(&self, out: &mut impl Write) -> Result<usize> {
        let size = match self.element {
            "i1" | "i8" | "ui8" => 1,
            "f16" | "bf16" | "i16" | "ui16" => 2,
            "f32" | "i32" | "ui32" => 4,
            "f64" | "i64" | "ui64" => 8,
            other => anyhow::bail!("unsupported element type {other}"),
        };
        let count = self.dims.iter().try_fold(1usize, |n, d| {
            usize::try_from(*d).ok().and_then(|d| n.checked_mul(d))
        });
        let length = count
            .and_then(|n| n.checked_mul(size))
            .context("bad shape")?;
        if length == 0 {
            ensure!(self.payload.is_empty(), "data for an empty tensor");
            write!(out, "[0 x i8] zeroinitializer")?;
            return Ok(0);
        }
        write!(out, "[{length} x i8] c\"")?;
        let written = if let Some(hex) = self
            .payload
            .strip_prefix("\"0x")
            .and_then(|p| p.strip_suffix('"'))
        {
            ensure!(hex.len() % 2 == 0, "odd number of hex digits");
            for pair in hex.as_bytes().chunks_exact(2) {
                let digit = |b: u8| char::from(b).to_digit(16).context("bad hex digit");
                let byte = u8::try_from(digit(pair[0])? << 4 | digit(pair[1])?)?;
                write_byte(out, byte)?;
            }
            hex.len() / 2
        } else {
            // Booleans: `true`, or nested lists of them.
            ensure!(self.element == "i1", "unsupported dense syntax");
            let mut written = 0;
            for flag in self
                .payload
                .split(['[', ']', ',', ' '])
                .filter(|f| !f.is_empty())
            {
                match flag {
                    "true" => write!(out, "\\01")?,
                    "false" => write!(out, "\\00")?,
                    other => anyhow::bail!("bad boolean {other:.20}"),
                }
                written += 1;
            }
            written
        };
        ensure!(written == length, "data does not match the shape");
        write!(out, "\"")?;
        Ok(length)
    }
}

/// One byte of an LLVM `c"..."` literal.
fn write_byte(out: &mut impl Write, byte: u8) -> std::io::Result<()> {
    match byte {
        // Printable characters stand for themselves.
        0x20..=0x7e if byte != b'"' && byte != b'\\' => out.write_all(&[byte]),
        _ => write!(out, "\\{byte:02X}"),
    }
}

/// Reads `5 : i64`.
fn integer(value: &str) -> Result<i64> {
    let number = value.strip_suffix(" : i64").context("expected an i64")?;
    number.parse().context("bad integer")
}

/// Reads `1.0e-5 : f32` as an exact LLVM `float` literal: the bits of the same
/// value as a double.
fn float(value: &str) -> Result<String> {
    let number = value.strip_suffix(" : f32").context("expected an f32")?;
    let number = match number.strip_prefix("0x") {
        Some(bits) => f32::from_bits(u32::from_str_radix(bits, 16)?),
        None => number.parse()?,
    };
    Ok(format!("0x{:016X}", f64::from(number).to_bits()))
}

#[cfg(test)]
mod tests;
