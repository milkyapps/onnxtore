//! Lowers `<name>.runtime.mlir` to textual LLVM IR, `<name>.ll`.
//!
//! The public function of the module becomes
//!
//! ```c
//! void onnxtore_<name>_run(Runtime *rt, Tensor *const *inputs, Tensor **outputs);
//! ```
//!
//! alongside
//! a description of the model, `onnxtore_<name>_info` (see [`Info`]), and
//! nothing else is exported.
//!
//! A function takes its inputs and returns its outputs in the order of the MLIR
//! one. Inputs are borrowed and the caller owns the outputs. Each operation
//! becomes a call into `runtime` (see [`abi`]), and every intermediate
//! tensor is released right after its last use. Small constants become constant
//! globals; weights are fetched by name from the model's weights file.
//!
//! A private function `@f` becomes the internal `@fn.f`, called the same way as
//! the public one, which is what `func.call` does. It must be defined before the
//! functions calling it, so none can reach itself, and it returns at least one
//! value. The types of a call are those of the signature, spelled the same.
//!
//! A function declared without a body, `func.func private @g(types) -> (types)`,
//! is a *host function*: the program the module is linked into defines it as
//! `@onnxtore_host_g`, called the same way again, with any number of results
//! (see `runtime::host`). Calls to it are made in the order of the module.
//!
//! Lowering for the GPU, a function marked for it first offers the work to the
//! GPU, with the shaders [`runtime2wgsl`] makes of its operations, and runs on
//! the CPU as usual if the runtime declines:
//!
//! ```llvm
//! define internal void @fn.wgpu_0(ptr %rt, ptr %inputs, ptr %outputs) {
//! entry:
//!   %gpu.ran = call i32 @runtime_wgpu_run(ptr %rt, ..., ptr %inputs, i64 2,
//!                                         ptr %outputs, i64 1)
//!   %gpu.declined = icmp eq i32 %gpu.ran, 0
//!   br i1 %gpu.declined, label %gpu.cpu, label %gpu.done
//! gpu.done:
//!   ret void
//! gpu.cpu:
//!   ...
//! }
//! ```
//!
//! A marked function with something no shader computes is an error.

mod abi;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};

use crate::mlir;
use crate::mlir::dialects::runtime::{self, Kind, OpDef};
use crate::mlir::dialects::wgpu;
use crate::mlir::lowerings::runtime2wgsl::{self, Kernel};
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

/// Writes the LLVM IR of `input` next to it. With `gpu`, the functions marked
/// for the GPU try to run on it.
pub fn lower(input: &Path, gpu: bool, report: &dyn Fn(f64)) -> Result<()> {
    let dest = output_path(input);
    let name = symbol_name(&dest);
    // Each pass reads the whole module, and counts for half.
    let first = |done: f64| report(done / 2.0);
    let second = |done: f64| report(0.5 + done / 2.0);
    mlir::generate(&dest, |out| {
        // The first pass finds where each value dies.
        let lifetimes = Lifetimes::read(mlir::open(input, &first)?)?;
        emit(mlir::open(input, &second)?, &lifetimes, &name, gpu, out)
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
    /// A host function is declared.
    Declaration(parse::Declaration<'a>),
    /// A function begins.
    Signature(Signature<'a>),
    /// With its position among the operations of its function.
    Op(usize, Op<'a>),
}

/// Where in the module a line is.
#[derive(Clone, Copy)]
enum At {
    /// Before the first function.
    Header,
    /// After a private function, so another must follow.
    Between,
    /// In a function, before its operation number `index`.
    Body { index: usize, private: bool },
    /// After the return of a function, before its closing brace.
    Returned { private: bool },
    /// After the public function.
    Closing,
    /// After the module.
    End,
}

/// Calls `visit` on the signature of every function, then on each of its
/// operations, the return last. The public function comes last.
fn walk(mut input: impl BufRead, mut visit: impl FnMut(Item) -> Result<()>) -> Result<()> {
    let mut line = String::new();
    let mut number = 0;
    let mut at = At::Header;
    loop {
        line.clear();
        number += 1;
        if input.read_line(&mut line)? == 0 {
            let missing = match at {
                At::End => return Ok(()),
                At::Header | At::Between => "the module has no public function",
                At::Body { .. } => "the function never returns",
                At::Returned { .. } | At::Closing => "the module ends early",
            };
            anyhow::bail!("line {number}: {missing}");
        }
        let text = line.trim();
        (|| -> Result<()> {
            at = match at {
                At::Header if text.starts_with("func.func ") && !text.ends_with('{') => {
                    visit(Item::Declaration(parse::declaration(text)?))?;
                    At::Header
                }
                At::Header | At::Between if text.starts_with("func.func ") => {
                    let signature = parse::signature(text)?;
                    let private = signature.private;
                    visit(Item::Signature(signature))?;
                    At::Body { index: 0, private }
                }
                At::Header => {
                    if let Some(list) = text.strip_prefix("module attributes {") {
                        let list = list.strip_suffix("} {").context("bad module line")?;
                        for (name, value) in parse::attributes(list)? {
                            if let ("runtime.weights", Some(file)) = (name, value) {
                                visit(Item::Weights(file))?;
                            }
                        }
                    }
                    At::Header
                }
                At::Between if text == "}" => anyhow::bail!("the module has no public function"),
                At::Between => anyhow::bail!("expected a function"),
                At::Body { index, private } => {
                    ensure!(
                        !parse::opens_regions(text),
                        "operations with regions cannot be lowered yet"
                    );
                    let op = parse::op(text)?;
                    let returns = op.name == "func.return";
                    visit(Item::Op(index, op))?;
                    if returns {
                        At::Returned { private }
                    } else {
                        let index = index + 1;
                        At::Body { index, private }
                    }
                }
                At::Returned { private } => {
                    ensure!(text == "}", "expected the end of the function");
                    if private { At::Between } else { At::Closing }
                }
                At::Closing => {
                    ensure!(
                        text == "}",
                        "expected the module to end after its public function"
                    );
                    At::End
                }
                At::End => anyhow::bail!("unexpected text after the module"),
            };
            Ok(())
        })()
        .with_context(|| format!("line {number}"))?;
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
    /// One for each function, in the order of the module.
    fn read(input: impl BufRead) -> Result<Vec<Self>> {
        let mut functions: Vec<Self> = Vec::new();
        walk(input, |item| {
            match item {
                Item::Weights(_) | Item::Declaration(_) => {}
                Item::Signature(_) => functions.push(Self::default()),
                Item::Op(index, op) => {
                    let found = functions
                        .last_mut()
                        .context("an operation outside a function")?;
                    for operand in &op.operands {
                        if op.name == "func.return" {
                            found.returned.insert(operand.to_string());
                        } else {
                            found.last_use.insert(operand.to_string(), index);
                        }
                    }
                }
            }
            Ok(())
        })?;
        Ok(functions)
    }
}

/// A function being read.
#[derive(Default)]
struct Current {
    private: bool,
    name: String,
    /// The types of its signature, and how many operations it runs.
    callee: Callee,
    /// What the GPU is to run, if the function is for it.
    kernel: Option<runtime2wgsl::Builder>,
}

/// What a call needs to know of a private function.
#[derive(Default)]
struct Callee {
    arguments: Vec<String>,
    results: Vec<String>,
    /// The calls into the runtime that compute something, each time it runs.
    operations: u64,
}

/// The module being built. Globals go straight to the output, since weights
/// are large; the body of a function is kept until it is complete.
struct Module<'a, W> {
    out: &'a mut W,
    declarations: BTreeMap<String, abi::Function>,
    globals: usize,
    /// The global holding the weights file name.
    pack: Option<String>,
    info: Info,
    /// The private functions defined so far, by name.
    callees: HashMap<String, Callee>,
    /// The host functions declared, by name.
    externals: HashMap<String, Callee>,
    /// The calls to them written so far.
    host_calls: usize,
    /// The globals holding the shaders written so far, by their text.
    shaders: HashMap<String, String>,
    /// The instructions of the function being built.
    body: String,
    /// LLVM value of each of its MLIR values.
    values: HashMap<String, String>,
    /// Its MLIR values that it owns and has yet to release.
    owned: HashSet<String>,
}

fn emit(
    input: impl BufRead,
    lifetimes: &[Lifetimes],
    name: &str,
    gpu: bool,
    out: &mut impl Write,
) -> Result<()> {
    let mut module = Module {
        out,
        declarations: BTreeMap::new(),
        globals: 0,
        pack: None,
        info: Info::default(),
        callees: HashMap::new(),
        externals: HashMap::new(),
        host_calls: 0,
        shaders: HashMap::new(),
        body: String::new(),
        values: HashMap::new(),
        owned: HashSet::new(),
    };
    let defs: HashMap<&str, &OpDef> = runtime::all().map(|d| (d.name, d)).collect();
    let mut lifetimes = lifetimes.iter();
    let mut dies = None;
    let mut current = Current::default();
    walk(input, |item| match item {
        Item::Weights(file) => {
            module.pack = Some(module.string(file)?);
            module.info.line(&["weights", &text(file)?])
        }
        Item::Declaration(declaration) => {
            let name = declaration.name;
            // Part of the symbol the program defines, which Rust must spell.
            ensure!(
                !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'),
                "@{name} is not a usable host function name"
            );
            let types = |types: &[&str]| types.iter().map(|t| t.to_string()).collect();
            let callee = Callee {
                arguments: types(&declaration.arguments),
                results: types(&declaration.results),
                operations: 0,
            };
            ensure!(
                module.externals.insert(name.to_string(), callee).is_none(),
                "@{name} is declared twice"
            );
            Ok(())
        }
        Item::Signature(signature) => {
            let name = signature.name;
            ensure!(
                !module.callees.contains_key(name) && !module.externals.contains_key(name),
                "@{name} is defined twice"
            );
            if signature.private {
                ensure!(
                    !name.is_empty()
                        && name
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b"_.$".contains(&b)),
                    "@{name} is not a usable function name"
                );
                ensure!(!signature.results.is_empty(), "@{name} returns nothing");
            } else {
                module.info.signature(&signature)?;
            }
            let types = |params: &[parse::Param]| -> Vec<String> {
                params.iter().map(|p| p.r#type.to_string()).collect()
            };
            let marked = signature
                .attributes
                .iter()
                .any(|&attribute| attribute == marked_for_gpu());
            let arguments: Vec<&str> = signature.arguments.iter().map(|a| a.id).collect();
            current = Current {
                private: signature.private,
                name: name.to_string(),
                callee: Callee {
                    arguments: types(&signature.arguments),
                    results: types(&signature.results),
                    operations: 0,
                },
                kernel: (gpu && signature.private && marked)
                    .then(|| runtime2wgsl::Builder::new(&arguments)),
            };
            dies = lifetimes.next();
            module.arguments(&signature)
        }
        Item::Op(_, op) if op.name == "func.return" => {
            ensure!(
                op.operands.len() == current.callee.results.len(),
                "wrong number of results"
            );
            module.finish(&op.operands)?;
            let done = std::mem::take(&mut current);
            if let Some(builder) = done.kernel {
                let kernel = builder
                    .finish(&op.operands)
                    .with_context(|| cannot_run(&done.name))?;
                module.offer_to_gpu(&kernel)?;
            }
            if done.private {
                module.define(&format!("internal void @fn.{}", done.name))?;
                module.callees.insert(done.name, done.callee);
                Ok(())
            } else {
                module.describe(name, done.callee.operations)?;
                module.define(&format!("void @onnxtore_{name}_run"))
            }
        }
        Item::Op(index, op) => {
            if let Some(builder) = &mut current.kernel {
                builder
                    .add(&op)
                    .with_context(|| cannot_run(&current.name))?;
            }
            if op.name == "func.call" {
                current.callee.operations += module
                    .invoke(&op)
                    .with_context(|| format!("lowering {}", op.name))?;
            } else {
                let def = defs
                    .get(op.name)
                    .with_context(|| format!("unknown operation {}", op.name))?;
                if !matches!(
                    def.name,
                    "runtime.none" | "runtime.constant" | "runtime.weight"
                ) {
                    current.callee.operations += 1;
                }
                module
                    .operation(def, &op)
                    .with_context(|| format!("lowering {}", op.name))?;
            }
            let dies = dies.context("the module changed while being read")?;
            module.release_dead(index, &op, dies)
        }
    })?;

    let Module {
        out, declarations, ..
    } = module;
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
/// `operations` counts the calls into the runtime that compute something in one
/// run, which excludes those fetching constants and weights. Those of a private
/// function count each time it is called.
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

fn cannot_run(function: &str) -> String {
    format!("@{function} is marked for the GPU, which cannot run it")
}

/// The attribute of a function meant for the GPU, as the parser reads it.
fn marked_for_gpu() -> (&'static str, Option<&'static str>) {
    (wgpu::TARGET.0, Some(wgpu::TARGET.1))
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
            if argument.r#type == "none" {
                self.values.insert(argument.id.to_string(), "null".into());
                continue;
            }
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
            self.load_results(&op.results, &array)?;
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

    /// Calls the host function `name`, declared as `callee`.
    fn ask_the_host(
        &mut self,
        name: &str,
        callee: (Vec<String>, Vec<String>),
        op: &Op,
    ) -> Result<()> {
        let (arguments, results) = callee;
        ensure!(
            op.operand_types == arguments && op.result_types == results,
            "the types differ from those of @{name}"
        );
        ensure!(
            op.results.len() == results.len(),
            "@{name} has {} results",
            results.len()
        );
        let operands = op
            .operands
            .iter()
            .map(|o| self.value(o).map(String::from))
            .collect::<Result<Vec<_>>>()?;
        // A call may have no result to name its arrays after.
        let call = format!("%host.{}", self.host_calls);
        self.host_calls += 1;
        let inputs = self.pointer_array(&[&call], &operands)?;
        let outputs = format!("{call}.results");
        self.line(&format!("{outputs} = alloca [{} x ptr]", op.results.len()));
        let function = abi::host(name);
        self.call(function, None, &[inputs, outputs.clone()])?;
        self.take_results(op, &outputs)
    }

    /// Takes the values a function wrote to `array`, to be released once dead.
    fn take_results(&mut self, op: &Op, array: &str) -> Result<()> {
        self.load_results(&op.results, array)?;
        for (result, r#type) in op.results.iter().zip(&op.result_types) {
            if *r#type == "none" {
                self.values.insert(result.to_string(), "null".into());
            } else {
                self.owned.insert(result.to_string());
            }
        }
        Ok(())
    }

    /// Calls a function, private or the host's, and returns how many operations
    /// that runs.
    fn invoke(&mut self, op: &Op) -> Result<u64> {
        let name = op
            .attributes
            .iter()
            .find(|a| a.0 == "callee")
            .and_then(|a| a.1)
            .and_then(|v| v.strip_prefix('@'))
            .context("missing attribute `callee`")?;
        if let Some(host) = self.externals.get(name) {
            let types = (host.arguments.clone(), host.results.clone());
            self.ask_the_host(name, types, op)?;
            return Ok(0);
        }
        let callee = self.callees.get(name).with_context(|| {
            format!("@{name} is not a private function defined earlier, nor declared")
        })?;
        ensure!(
            op.operand_types == callee.arguments && op.result_types == callee.results,
            "the types differ from those of @{name}"
        );
        let operations = callee.operations;
        let operands = op
            .operands
            .iter()
            .map(|o| self.value(o).map(String::from))
            .collect::<Result<Vec<_>>>()?;
        let inputs = self.pointer_array(&op.results, &operands)?;
        let first = local(op.results.first().context("no results")?)?;
        let outputs = format!("{first}.results");
        self.line(&format!("{outputs} = alloca [{} x ptr]", op.results.len()));
        self.line(&format!(
            "call void @fn.{name}(ptr %rt, ptr {inputs}, ptr {outputs})"
        ));
        self.take_results(op, &outputs)?;
        Ok(operations)
    }

    /// Puts before the function being built an attempt to compute it on the GPU.
    fn offer_to_gpu(&mut self, kernel: &Kernel) -> Result<()> {
        let mut shaders = Vec::with_capacity(kernel.shaders.len());
        for shader in &kernel.shaders {
            let global = match self.shaders.get(shader) {
                Some(global) => global.clone(),
                None => {
                    let global = self.c_string(shader.as_bytes())?;
                    self.shaders.insert(shader.clone(), global.clone());
                    global
                }
            };
            shaders.push(format!("ptr {global}"));
        }
        let list = self.global();
        writeln!(
            self.out,
            "{list} = private constant [{} x ptr] [{}]",
            shaders.len(),
            shaders.join(", ")
        )?;
        let program = kernel.program();
        let length = program.len();
        let program = self.int_array(&program)?;
        let on_the_cpu = std::mem::take(&mut self.body);
        // The arrays the function was given are those the runtime takes.
        self.call(
            abi::run(),
            Some("%gpu.ran"),
            &[
                list,
                shaders.len().to_string(),
                program,
                length.to_string(),
                "%inputs".into(),
                kernel.arguments.to_string(),
                "%outputs".into(),
                kernel.outputs().to_string(),
            ],
        )?;
        self.line("%gpu.declined = icmp eq i32 %gpu.ran, 0");
        self.line("br i1 %gpu.declined, label %gpu.cpu, label %gpu.done");
        self.body += "gpu.done:\n";
        self.line("ret void");
        self.body += "gpu.cpu:\n";
        self.body += &on_the_cpu;
        Ok(())
    }

    /// Reads the values a call wrote to `array`.
    fn load_results(&mut self, results: &[&str], array: &str) -> Result<()> {
        for (index, result) in results.iter().enumerate() {
            let value = local(result)?;
            self.line(&format!(
                "{value}.addr = getelementptr inbounds ptr, ptr {array}, i64 {index}"
            ));
            self.line(&format!("{value} = load ptr, ptr {value}.addr"));
            self.values.insert(result.to_string(), value);
        }
        Ok(())
    }

    /// Writes the function being built as `define <signature>(...)`, and starts
    /// afresh for the next one.
    fn define(&mut self, signature: &str) -> Result<()> {
        writeln!(
            self.out,
            "define {signature}(ptr %rt, ptr %inputs, ptr %outputs) {{"
        )?;
        writeln!(self.out, "entry:\n{}  ret void\n}}\n", self.body)?;
        self.body.clear();
        self.values.clear();
        Ok(())
    }

    /// Writes the description of the model, which runs `operations`.
    fn describe(&mut self, name: &str, operations: u64) -> Result<()> {
        self.info.line(&["operations", &operations.to_string()])?;
        write!(
            self.out,
            "@onnxtore_{name}_info = constant [{} x i8] c\"",
            self.info.0.len() + 1
        )?;
        for byte in self.info.0.bytes() {
            write_byte(self.out, byte)?;
        }
        writeln!(self.out, "\\00\"")?;
        writeln!(self.out)?;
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
        self.c_string(&mlir::unquote(literal)?)
    }

    /// A NUL-terminated copy of `text`.
    fn c_string(&mut self, text: &[u8]) -> Result<String> {
        ensure!(!text.contains(&0), "a string contains a NUL byte");
        let name = self.global();
        write!(
            self.out,
            "{name} = private constant [{} x i8] c\"",
            text.len() + 1
        )?;
        for &byte in text {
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
