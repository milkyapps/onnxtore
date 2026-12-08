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
//!
//! Loops are those of the `scf` dialect, carrying tensors, which may be nested:
//!
//! ```mlir
//! %result = "scf.for"(%lower, %upper, %step, %initial) ({
//! ^bb0(%i: index, %carried: tensor<4xf32>):
//!   ...
//!   "scf.yield"(%next) : (tensor<4xf32>) -> ()
//! }) : (index, index, index, tensor<4xf32>) -> tensor<4xf32>
//! ```
//!
//! The bounds and the counter are plain numbers, of type `index`, and the step
//! a constant above zero. Four operations of other dialects deal in numbers:
//! `arith.constant`, `arith.addi`, `arith.index_cast`, between `index` and
//! `i64`, and `tensor.from_elements`, which makes a vector of `i64` out of
//! them. Numbers pass neither into nor out of functions.
//!
//! A carried value lives in a stack slot, which owns a reference to it. Each
//! iteration takes the references over, releases what it does not pass on, and
//! fills the slots with what it yields. A value from around the loop is
//! released after it at the earliest. The loop's operations count once for
//! each iteration, or once if its bounds are not constants. No loop can run on
//! the GPU.

mod abi;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail, ensure};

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
    /// With its position among the operations of its block.
    Op(usize, Op<'a>),
    /// A loop begins, at that position in its block.
    Loop(usize, parse::Head<'a>),
    /// What the block of the loop just begun takes.
    Block(Vec<parse::Param<'a>>),
    /// The last operation of the block of a loop.
    Yield(Op<'a>),
    /// The loop ends.
    End(parse::Tail<'a>),
}

/// Where in the module a line is.
#[derive(Clone, Copy)]
enum At {
    /// Before the first function.
    Header,
    /// After a private function, so another must follow.
    Between,
    /// In a function or a loop, before operation number `index` of the block.
    Body { index: usize, private: bool },
    /// After the first line of a loop, before the header of its block.
    Block { private: bool },
    /// After the yield of a loop, before its closing line.
    Yielded { private: bool },
    /// After the return of a function, before its closing brace.
    Returned { private: bool },
    /// After the public function.
    Closing,
    /// After the module.
    End,
}

/// Calls `visit` on the signature of every function, then on each of its
/// operations, the return last, going through those of a loop between its
/// beginning and its end. The public function comes last.
fn walk(mut input: impl BufRead, mut visit: impl FnMut(Item) -> Result<()>) -> Result<()> {
    let mut line = String::new();
    let mut number = 0;
    let mut at = At::Header;
    // The position of each loop being read in the block around it, the
    // innermost last.
    let mut loops = Vec::new();
    loop {
        line.clear();
        number += 1;
        if input.read_line(&mut line)? == 0 {
            let missing = match at {
                At::End => return Ok(()),
                At::Header | At::Between => "the module has no public function",
                At::Body { .. } => "the function never returns",
                At::Block { .. } | At::Yielded { .. } | At::Returned { .. } | At::Closing => {
                    "the module ends early"
                }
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
                At::Body { index, private } if parse::opens_regions(text) => {
                    let head = parse::opening(text)?;
                    ensure!(
                        head.name == "scf.for",
                        "{} has a region, which only scf.for can be lowered with",
                        head.name
                    );
                    visit(Item::Loop(index, head))?;
                    loops.push(index);
                    At::Block { private }
                }
                At::Body { index, private } => {
                    ensure!(
                        !parse::closes_regions(text),
                        "the block of a loop must end with scf.yield"
                    );
                    let op = parse::op(text)?;
                    if op.name == "scf.yield" {
                        ensure!(!loops.is_empty(), "scf.yield outside a loop");
                        visit(Item::Yield(op))?;
                        At::Yielded { private }
                    } else if op.name == "func.return" {
                        ensure!(loops.is_empty(), "a loop cannot return from its function");
                        visit(Item::Op(index, op))?;
                        At::Returned { private }
                    } else {
                        visit(Item::Op(index, op))?;
                        let index = index + 1;
                        At::Body { index, private }
                    }
                }
                At::Block { private } => {
                    let (_, arguments) = parse::block(text)?;
                    visit(Item::Block(arguments))?;
                    At::Body { index: 0, private }
                }
                At::Yielded { private } => {
                    visit(Item::End(parse::closing(text)?))?;
                    let index = loops.pop().context("no loop to end")? + 1;
                    At::Body { index, private }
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

/// When the values of a block, of a function or of a loop, are read.
#[derive(Default)]
struct Lifetimes {
    /// The position of the last operation reading each value, a loop reading
    /// all that its block does.
    last_use: HashMap<String, usize>,
    /// Values the block ends by returning or yielding, which pass them on.
    returned: HashSet<String>,
    /// The loops among its operations, by their position.
    loops: HashMap<usize, Loop>,
}

#[derive(Default)]
struct Loop {
    /// The values defined around the loop which it reads.
    captured: BTreeSet<String>,
    /// Those of its block.
    body: Lifetimes,
}

/// A loop being read for its lifetimes.
struct Nested {
    /// Its position in the block around it.
    index: usize,
    /// The values its block defines.
    defined: HashSet<String>,
    found: Loop,
}

/// Notes that operation `index` of the innermost block, that of the last of
/// `open` or else `function`, reads `name`.
fn note_read(function: &mut Lifetimes, open: &mut [Nested], name: &str, index: usize) {
    let lifetimes = match open.last_mut() {
        Some(nested) if !nested.defined.contains(name) => {
            nested.found.captured.insert(name.to_string());
            return;
        }
        Some(nested) => &mut nested.found.body,
        None => function,
    };
    lifetimes.last_use.insert(name.to_string(), index);
}

/// Notes that the innermost loop, if in one, defines `names`.
fn note_defined(open: &mut [Nested], names: &[&str]) {
    if let Some(nested) = open.last_mut() {
        nested.defined.extend(names.iter().map(|n| n.to_string()));
    }
}

impl Lifetimes {
    /// One for each function, in the order of the module.
    fn read(input: impl BufRead) -> Result<Vec<Self>> {
        let mut functions: Vec<Self> = Vec::new();
        let mut open: Vec<Nested> = Vec::new();
        walk(input, |item| {
            if let Item::Signature(_) = item {
                functions.push(Self::default());
                return Ok(());
            }
            if let Item::Weights(_) | Item::Declaration(_) = item {
                return Ok(());
            }
            let function = functions
                .last_mut()
                .context("an operation outside a function")?;
            match item {
                Item::Weights(_) | Item::Declaration(_) | Item::Signature(_) => {}
                Item::Op(_, op) if op.name == "func.return" => {
                    let returned = op.operands.iter().map(|o| o.to_string());
                    function.returned.extend(returned);
                }
                Item::Op(index, op) => {
                    for operand in &op.operands {
                        note_read(function, &mut open, operand, index);
                    }
                    note_defined(&mut open, &op.results);
                }
                Item::Loop(index, head) => {
                    for operand in &head.operands {
                        note_read(function, &mut open, operand, index);
                    }
                    note_defined(&mut open, &head.results);
                    open.push(Nested {
                        index,
                        defined: HashSet::new(),
                        found: Loop::default(),
                    });
                }
                Item::Block(arguments) => {
                    let names: Vec<&str> = arguments.iter().map(|a| a.id).collect();
                    note_defined(&mut open, &names);
                }
                Item::Yield(op) => {
                    let nested = open.last_mut().context("no loop to yield from")?;
                    for operand in &op.operands {
                        let operand = operand.to_string();
                        match nested.defined.contains(&operand) {
                            true => nested.found.body.returned.insert(operand),
                            false => nested.found.captured.insert(operand),
                        };
                    }
                }
                Item::End(_) => {
                    let nested = open.pop().context("no loop to end")?;
                    // To the block around it, the loop reads what it captures.
                    for name in &nested.found.captured {
                        note_read(function, &mut open, name, nested.index);
                    }
                    let around = match open.last_mut() {
                        Some(outer) => &mut outer.found.body,
                        None => function,
                    };
                    around.loops.insert(nested.index, nested.found);
                }
            }
            Ok(())
        })?;
        Ok(functions)
    }

    /// Whether the block has no use for `name` after operation `index`.
    fn dies(&self, name: &str, index: usize) -> bool {
        !self.returned.contains(name) && self.last_use.get(name).is_none_or(|last| *last <= index)
    }
}

/// A value which is a plain number, not a tensor.
#[derive(Clone)]
struct Number {
    llvm: String,
    /// `index` or `i64`, both 64 bits.
    r#type: &'static str,
    /// Its value, if the module spells it.
    constant: Option<i64>,
}

/// A loop whose code is being written.
struct Open {
    /// Its position in the block around it.
    index: usize,
    results: Vec<String>,
    operands: Vec<String>,
    /// The names of the blocks of its code start with this.
    label: String,
    counter: String,
    step: i64,
    /// How often it runs, if its bounds are constants.
    trips: Option<u64>,
    /// The stack slot of each carried value, and its type.
    slots: Vec<String>,
    types: Vec<String>,
    /// The names its block defines, which end with it.
    inner: Vec<String>,
    /// What the block around it owns, set aside until the loop ends.
    owned: HashSet<String>,
    /// The operations of the function before it.
    operations_before: u64,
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
    /// The global holding the name of the module's weights file.
    pack: Option<String>,
    /// Those holding the names of all weights files so far, by their literal.
    weight_files: HashMap<String, String>,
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
    /// LLVM value of each of its tensors.
    values: HashMap<String, String>,
    /// Its values that are plain numbers.
    numbers: HashMap<String, Number>,
    /// The names of all its values so far.
    named: HashSet<String>,
    /// The values that the block being written owns and has yet to release.
    owned: HashSet<String>,
    /// The loops being written, the innermost last.
    loops: Vec<Open>,
    /// The loops written so far in the module.
    loop_count: usize,
    /// The stack space the loops of the function use, reserved at its start.
    hoisted: String,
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
        weight_files: HashMap::new(),
        info: Info::default(),
        callees: HashMap::new(),
        externals: HashMap::new(),
        host_calls: 0,
        shaders: HashMap::new(),
        body: String::new(),
        values: HashMap::new(),
        numbers: HashMap::new(),
        named: HashSet::new(),
        owned: HashSet::new(),
        loops: Vec::new(),
        loop_count: 0,
        hoisted: String::new(),
    };
    let defs: HashMap<&str, &OpDef> = runtime::all().map(|d| (d.name, d)).collect();
    let mut lifetimes = lifetimes.iter();
    // Those of the function being written, and of the loops in it, the
    // innermost last.
    let mut function = None;
    let mut nested: Vec<&Loop> = Vec::new();
    let changed = "the module changed while being read";
    let mut current = Current::default();
    walk(input, |item| match item {
        Item::Weights(file) => {
            module.pack = Some(module.weights_file(file)?);
            Ok(())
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
            function = lifetimes.next();
            module.name(signature.arguments.iter().map(|a| a.id))?;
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
            module.name(op.results.iter().copied())?;
            if op.name == "func.call" {
                current.callee.operations += module
                    .invoke(&op)
                    .with_context(|| format!("lowering {}", op.name))?;
            } else if matches!(
                op.name,
                "arith.constant" | "arith.addi" | "arith.index_cast" | "tensor.from_elements"
            ) {
                module
                    .standard(&op)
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
            let block = match nested.last() {
                Some(innermost) => &innermost.body,
                None => function.context(changed)?,
            };
            let names = op.operands.iter().chain(&op.results).copied();
            module.release_dead(index, names, block)
        }
        Item::Loop(index, head) => {
            if current.kernel.is_some() {
                return Err(anyhow!("a loop cannot run on the GPU"))
                    .with_context(|| cannot_run(&current.name));
            }
            let block = match nested.last() {
                Some(innermost) => &innermost.body,
                None => function.context(changed)?,
            };
            nested.push(block.loops.get(&index).context(changed)?);
            module.name(head.results.iter().copied())?;
            module.begin_loop(index, &head, current.callee.operations);
            Ok(())
        }
        Item::Block(arguments) => {
            let around = match nested.iter().rev().nth(1) {
                Some(outer) => &outer.body,
                None => function.context(changed)?,
            };
            let this = nested.last().context(changed)?;
            module
                .enter_loop(&arguments, this, around)
                .context("lowering scf.for")
        }
        Item::Yield(op) => module.next_iteration(&op).context("lowering scf.yield"),
        Item::End(tail) => {
            let ended = nested.pop().context(changed)?;
            let open = module.leave_loop(&tail).context("lowering scf.for")?;
            // Those of the block count for each iteration.
            let inside = current.callee.operations - open.operations_before;
            let all = inside.saturating_mul(open.trips.unwrap_or(1));
            current.callee.operations = open.operations_before.saturating_add(all);
            let block = match nested.last() {
                Some(innermost) => &innermost.body,
                None => function.context(changed)?,
            };
            let names = open
                .operands
                .iter()
                .chain(&ended.captured)
                .chain(&open.results);
            module.release_dead(open.index, names.map(String::as_str), block)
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

/// What a host needs to call the model, as tab-separated lines, with one
/// `weights` line for each file of them:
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

    /// The global holding the name of the weights file spelled `literal`, which
    /// the description of the model lists once.
    fn weights_file(&mut self, literal: &str) -> Result<String> {
        if let Some(global) = self.weight_files.get(literal) {
            return Ok(global.clone());
        }
        let global = self.string(literal)?;
        self.info.line(&["weights", &text(literal)?])?;
        self.weight_files
            .insert(literal.to_string(), global.clone());
        Ok(global)
    }

    /// Notes the values that what is being read defines, none of which may
    /// share its name with another of the function.
    fn name<'n>(&mut self, names: impl IntoIterator<Item = &'n str>) -> Result<()> {
        for name in names {
            ensure!(
                self.named.insert(name.to_string()),
                "{name} is defined twice"
            );
            if let Some(open) = self.loops.last_mut() {
                open.inner.push(name.to_string());
            }
        }
        Ok(())
    }

    /// Reserves stack space as `name`. In a loop, that is at the start of the
    /// function, so that it does not grow with each iteration.
    fn alloca(&mut self, name: &str, r#type: &str) {
        let line = format!("{name} = alloca {type}");
        if self.loops.is_empty() {
            self.line(&line);
        } else {
            self.hoist(&line);
        }
    }

    fn hoist(&mut self, line: &str) {
        self.hoisted += "  ";
        self.hoisted += line;
        self.hoisted.push('\n');
    }

    fn number(&self, name: &str) -> Result<&Number> {
        self.numbers
            .get(name)
            .with_context(|| format!("{name} is not a number defined before"))
    }

    /// A value for `name` with a reference of its own, to pass on: the one the
    /// block owns, if it `may_move`, or else a new one, called `copy`.
    fn pass_on(&mut self, name: &str, copy: String, may_move: bool) -> Result<String> {
        let value = self.value(name)?.to_string();
        // A null, standing for no tensor, has no references to count.
        if (may_move && self.owned.remove(name)) || value == "null" {
            return Ok(value);
        }
        self.call(abi::retain(), Some(&copy), &[value])?;
        Ok(copy)
    }

    /// The operations of other dialects that make numbers, or tensors of them.
    fn standard(&mut self, op: &Op) -> Result<()> {
        let ([result], [result_type]) = (op.results.as_slice(), op.result_types.as_slice()) else {
            bail!("expected one result");
        };
        let number = match op.name {
            "arith.constant" => {
                ensure!(op.operands.is_empty(), "a constant takes no operands");
                let (_, value) = op
                    .attributes
                    .iter()
                    .find(|a| a.0 == "value")
                    .context("missing attribute `value`")?;
                let (value, r#type) = value
                    .and_then(|v| v.split_once(" : "))
                    .context("expected a number and its type")?;
                let r#type = number_type(r#type)?;
                ensure!(*result_type == r#type, "the result must be an {type}");
                let value: i64 = value.parse().context("bad integer")?;
                Number {
                    llvm: value.to_string(),
                    r#type,
                    constant: Some(value),
                }
            }
            "arith.addi" => {
                let [a, b] = op.operands.as_slice() else {
                    bail!("expected two operands");
                };
                let (a, b) = (self.number(a)?.clone(), self.number(b)?.clone());
                let r#type = number_type(result_type)?;
                ensure!(
                    op.operand_types == [r#type, r#type]
                        && a.r#type == r#type
                        && b.r#type == r#type,
                    "the operands and the result must be of one type"
                );
                let value = local(result)?;
                self.line(&format!("{value} = add i64 {}, {}", a.llvm, b.llvm));
                let constant = a.constant.zip(b.constant);
                Number {
                    llvm: value,
                    r#type,
                    constant: constant.and_then(|(a, b)| a.checked_add(b)),
                }
            }
            "arith.index_cast" => {
                let [operand] = op.operands.as_slice() else {
                    bail!("expected one operand");
                };
                let from = self.number(operand)?.clone();
                let r#type = number_type(result_type)?;
                ensure!(
                    op.operand_types == [from.r#type] && from.r#type != r#type,
                    "casts are between index and i64"
                );
                Number { r#type, ..from }
            }
            _ => return self.vector_of_numbers(op, result, result_type),
        };
        self.numbers.insert(result.to_string(), number);
        Ok(())
    }

    /// `tensor.from_elements` of `i64`, into a vector.
    fn vector_of_numbers(&mut self, op: &Op, result: &str, result_type: &str) -> Result<()> {
        let count = op.operands.len();
        ensure!(
            result_type == format!("tensor<{count}xi64>")
                && op.operand_types.iter().all(|t| *t == "i64"),
            "only a vector of i64 can be made, of one element for each operand"
        );
        let numbers = op
            .operands
            .iter()
            .map(|name| {
                let number = self.number(name)?;
                ensure!(number.r#type == "i64", "{name} is not an i64");
                Ok(number.llvm.clone())
            })
            .collect::<Result<Vec<_>>>()?;
        let value = local(result)?;
        let elements = format!("{value}.elements");
        self.alloca(&elements, &format!("[{count} x i64]"));
        for (index, number) in numbers.iter().enumerate() {
            let address = format!("{elements}.{index}");
            self.line(&format!(
                "{address} = getelementptr inbounds i64, ptr {elements}, i64 {index}"
            ));
            self.line(&format!("store i64 {number}, ptr {address}"));
        }
        let dims = self.int_array(&[i64::try_from(count)?])?;
        let arguments = [
            abi::dtype("i64")?.to_string(),
            "1".into(),
            dims,
            elements,
            (8 * count).to_string(),
        ];
        self.call(abi::tensor_new(), Some(&value), &arguments)?;
        self.values.insert(result.to_string(), value);
        self.owned.insert(result.to_string());
        Ok(())
    }

    /// A loop begins: `enter_loop` follows once its block is known.
    fn begin_loop(&mut self, index: usize, head: &parse::Head, operations: u64) {
        let owned = |names: &[&str]| names.iter().map(|n| n.to_string()).collect();
        let label = format!("for.{}", self.loop_count);
        self.loop_count += 1;
        self.loops.push(Open {
            index,
            results: owned(&head.results),
            operands: owned(&head.operands),
            label,
            counter: String::new(),
            step: 0,
            trips: None,
            slots: Vec::new(),
            types: Vec::new(),
            inner: Vec::new(),
            owned: HashSet::new(),
            operations_before: operations,
        });
    }

    /// Writes the start of the innermost loop, whose block takes `arguments`:
    /// filling the slots, the test of the counter, and taking over what the
    /// slots hold.
    fn enter_loop(
        &mut self,
        arguments: &[parse::Param],
        this: &Loop,
        around: &Lifetimes,
    ) -> Result<()> {
        // Set aside while the code before the loop is written.
        let mut open = self.loops.pop().context("no loop was begun")?;
        let [lower, upper, step, initial @ ..] = open.operands.as_slice() else {
            bail!("the operands are a lower bound, an upper bound, a step and the carried values");
        };
        let [counter, carried @ ..] = arguments else {
            bail!("the block takes the counter first");
        };
        ensure!(
            carried.len() == initial.len() && open.results.len() == initial.len(),
            "with {} carried values, the block takes as many after the counter, and there are as many results",
            initial.len()
        );
        ensure!(counter.r#type == "index", "the counter must be an index");
        let bound = |name: &str| -> Result<Number> {
            let number = self.number(name)?;
            ensure!(number.r#type == "index", "{name} is not an index");
            Ok(number.clone())
        };
        let (lower, upper, step) = (bound(lower)?, bound(upper)?, bound(step)?);
        open.step = step
            .constant
            .filter(|step| *step > 0)
            .context("the step must be a constant above zero")?;
        open.trips = lower.constant.zip(upper.constant).map(|(lower, upper)| {
            let length = (i128::from(upper) - i128::from(lower)).max(0);
            let step = i128::from(open.step);
            u64::try_from((length + step - 1) / step).unwrap_or(u64::MAX)
        });

        let label = open.label.clone();
        open.counter = local(counter.id)?;
        let counter_slot = format!("{}.slot", open.counter);
        self.hoist(&format!("{counter_slot} = alloca i64"));
        self.line(&format!("store i64 {}, ptr {counter_slot}", lower.llvm));
        for (index, (argument, name)) in carried.iter().zip(initial).enumerate() {
            ensure!(
                argument.r#type.starts_with("tensor<"),
                "only tensors can be carried, not {}",
                argument.r#type
            );
            // The loop takes over a value that nothing else is to read.
            let may_move = !this.captured.contains(name) && around.dies(name, open.index);
            let value = self.pass_on(name, format!("%{label}.initial{index}"), may_move)?;
            let slot = format!("{}.slot", local(argument.id)?);
            self.hoist(&format!("{slot} = alloca ptr"));
            self.line(&format!("store ptr {value}, ptr {slot}"));
            open.slots.push(slot);
            open.types.push(argument.r#type.to_string());
        }

        let count = &open.counter;
        self.line(&format!("br label %{label}.head"));
        self.body += &format!("{label}.head:\n");
        self.line(&format!("{count} = load i64, ptr {counter_slot}"));
        self.line(&format!(
            "%{label}.more = icmp slt i64 {count}, {}",
            upper.llvm
        ));
        self.line(&format!(
            "br i1 %{label}.more, label %{label}.body, label %{label}.done"
        ));
        self.body += &format!("{label}.body:\n");

        // From here on, what is owned is the block's.
        open.owned = std::mem::take(&mut self.owned);
        self.numbers.insert(
            counter.id.to_string(),
            Number {
                llvm: count.clone(),
                r#type: "index",
                constant: None,
            },
        );
        let slots = open.slots.clone();
        self.loops.push(open);
        self.name(arguments.iter().map(|a| a.id))?;
        for (argument, slot) in carried.iter().zip(&slots) {
            let value = local(argument.id)?;
            self.line(&format!("{value} = load ptr, ptr {slot}"));
            self.values.insert(argument.id.to_string(), value);
            self.owned.insert(argument.id.to_string());
        }
        // Those the block has no use for.
        for argument in carried {
            let body = &this.body;
            if !body.last_use.contains_key(argument.id)
                && !body.returned.contains(argument.id)
                && self.owned.remove(argument.id)
            {
                let value = self.value(argument.id)?.to_string();
                self.call(abi::release(), None, &[value])?;
            }
        }
        Ok(())
    }

    /// `scf.yield`: fills the slots and goes back to the test of the counter.
    fn next_iteration(&mut self, op: &Op) -> Result<()> {
        let open = self.loops.last().context("no loop to yield from")?;
        ensure!(op.results.is_empty(), "it has no results");
        ensure!(
            op.operand_types == open.types,
            "it must give a value of each type the loop carries"
        );
        let (label, counter, step) = (open.label.clone(), open.counter.clone(), open.step);
        let slots = open.slots.clone();
        for (index, (name, slot)) in op.operands.iter().zip(&slots).enumerate() {
            let value = self.pass_on(name, format!("%{label}.yield{index}"), true)?;
            self.line(&format!("store ptr {value}, ptr {slot}"));
        }
        ensure!(self.owned.is_empty(), "values were never released");
        self.line(&format!("%{label}.next = add i64 {counter}, {step}"));
        self.line(&format!("store i64 %{label}.next, ptr {counter}.slot"));
        self.line(&format!("br label %{label}.head"));
        Ok(())
    }

    /// Writes what follows the innermost loop, taking its results out of the
    /// slots.
    fn leave_loop(&mut self, tail: &parse::Tail) -> Result<Open> {
        let mut open = self.loops.pop().context("no loop to end")?;
        ensure!(tail.attributes.is_empty(), "it takes no attributes");
        let carried = open.types.iter().map(String::as_str);
        let operands = std::iter::repeat_n("index", 3).chain(carried.clone());
        ensure!(
            tail.operand_types.iter().copied().eq(operands)
                && tail.result_types.iter().copied().eq(carried),
            "its types differ from those its block takes"
        );
        for name in &open.inner {
            self.values.remove(name);
            self.numbers.remove(name);
        }
        self.owned = std::mem::take(&mut open.owned);
        self.body += &format!("{}.done:\n", open.label);
        for (result, slot) in open.results.iter().zip(&open.slots) {
            let value = local(result)?;
            self.line(&format!("{value} = load ptr, ptr {slot}"));
            self.values.insert(result.clone(), value);
            self.owned.insert(result.clone());
        }
        Ok(open)
    }

    fn value(&self, name: &str) -> Result<&str> {
        ensure!(
            !self.numbers.contains_key(name),
            "{name} is a number, not a tensor"
        );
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
            // Its own file, in a module linked from several, or the module's.
            let pack = match op.attributes.iter().find(|a| a.0 == "file") {
                Some((_, file)) => self.weights_file(file.context("`file` without a value")?)?,
                None => self
                    .pack
                    .clone()
                    .context("the module names no weights file")?,
            };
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

        if let Some((_, grain)) = op.attributes.iter().find(|a| a.0 == runtime::GRAIN) {
            ensure!(
                runtime::SPLITTABLE.iter().any(|s| s.name == def.name),
                "{} cannot be split",
                def.name
            );
            let grain = integer(grain.context("a grain without a value")?)?;
            self.call(abi::split_next(), None, &[grain.to_string()])?;
        }

        if function.returns == Type::Void {
            // Several results, written through an array.
            let first = local(op.results.first().context("no results")?)?;
            let count = op.results.len();
            let array = format!("{first}.results");
            self.alloca(&array, &format!("[{count} x ptr]"));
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
        self.alloca(&outputs, &format!("[{} x ptr]", op.results.len()));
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
        // What is kept is computed once: the runtime calls the function, if it
        // must, and counts none of its operations for this call.
        if op.attributes.iter().any(|a| a.0 == runtime::ONCE) {
            ensure!(op.operands.is_empty(), "@{name} is kept, but given values");
            let first = local(op.results.first().context("no results")?)?;
            let outputs = format!("{first}.results");
            let count = op.results.len();
            self.alloca(&outputs, &format!("[{count} x ptr]"));
            let arguments = [format!("@fn.{name}"), outputs.clone(), count.to_string()];
            self.call(abi::once(), None, &arguments)?;
            self.take_results(op, &outputs)?;
            return Ok(0);
        }
        let operands = op
            .operands
            .iter()
            .map(|o| self.value(o).map(String::from))
            .collect::<Result<Vec<_>>>()?;
        let inputs = self.pointer_array(&op.results, &operands)?;
        let first = local(op.results.first().context("no results")?)?;
        let outputs = format!("{first}.results");
        self.alloca(&outputs, &format!("[{} x ptr]", op.results.len()));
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
        writeln!(
            self.out,
            "entry:\n{}{}  ret void\n}}\n",
            self.hoisted, self.body
        )?;
        self.hoisted.clear();
        self.body.clear();
        self.values.clear();
        self.numbers.clear();
        self.named.clear();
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
    fn release_dead<'n>(
        &mut self,
        index: usize,
        names: impl IntoIterator<Item = &'n str>,
        lifetimes: &Lifetimes,
    ) -> Result<()> {
        for name in names {
            // Removing it also keeps a repeated operand from being released twice.
            if lifetimes.dies(name, index) && self.owned.remove(name) {
                let value = self.value(name)?.to_string();
                self.call(abi::release(), None, &[value])?;
            }
        }
        Ok(())
    }

    /// Hands the returned values to the caller.
    fn finish(&mut self, returned: &[&str]) -> Result<()> {
        for (index, name) in returned.iter().enumerate() {
            // An owned value is passed on once. Anything else (an input, or the
            // same value again) needs a reference of its own.
            let value = self.pass_on(name, format!("%out{index}"), true)?;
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
        self.alloca(&array, &format!("[{} x ptr]", values.len()));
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
            for pair in hex.as_bytes().as_chunks::<2>().0 {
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

/// The types plain numbers may have.
fn number_type(text: &str) -> Result<&'static str> {
    match text {
        "index" => Ok("index"),
        "i64" => Ok("i64"),
        other => bail!("the numbers are index or i64, not {other}"),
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
