//! The syntax tree of a `runtime` module, to be rewritten by passes.
//!
//! [`Module::parse`] reads the text this tool writes, and printing the module
//! (`to_string`) writes it back exactly: a module that nothing changed prints as
//! it was read.
//!
//! Names, types and attribute values are kept as they are spelled.

use std::collections::HashSet;
use std::fmt;

use anyhow::{Context, Result, bail, ensure};

use crate::mlir::parse;

/// `module attributes {...} { func.func private ... func.func ... }`
#[derive(Clone, Debug, PartialEq)]
pub struct Module {
    pub attributes: Vec<Attribute>,
    /// The host functions the module calls, which the program linking it
    /// defines. They are written first.
    pub externals: Vec<Declaration>,
    /// The private functions, which only the module itself calls, each written
    /// before those calling it.
    pub callees: Vec<Function>,
    /// The public function, which is the model. It is written last.
    pub function: Function,
}

/// `func.func private @name(types) -> (types)`: a function without a body.
#[derive(Clone, Debug, PartialEq)]
pub struct Declaration {
    /// Without the `@`.
    pub name: String,
    pub arguments: Vec<String>,
    pub results: Vec<String>,
}

/// `func.func @name(arguments) -> (results) attributes {...} { operations }`
#[derive(Clone, Debug, PartialEq)]
pub struct Function {
    /// Without the `@`.
    pub name: String,
    pub arguments: Vec<Argument>,
    pub results: Vec<Output>,
    pub attributes: Vec<Attribute>,
    /// In the order they run. The last is the `func.return`.
    pub operations: Vec<Operation>,
}

/// `%arg0: tensor<2xf32> {...}`
#[derive(Clone, Debug, PartialEq)]
pub struct Argument {
    /// The value it defines, such as `%arg0`.
    pub id: String,
    pub r#type: String,
    pub attributes: Vec<Attribute>,
}

/// A result in the signature: `tensor<2xf32> {...}`.
#[derive(Clone, Debug, PartialEq)]
pub struct Output {
    pub r#type: String,
    pub attributes: Vec<Attribute>,
}

/// `results = "name"(operands) {attributes} : (types) -> types`, with its
/// regions, if any, before the attributes: `({ ... }, { ... })`.
#[derive(Clone, Debug, PartialEq)]
pub struct Operation {
    /// The values it defines, such as `%0`.
    pub results: Vec<String>,
    /// Without the quotes, such as `runtime.add`.
    pub name: String,
    /// The values it reads.
    pub operands: Vec<String>,
    pub attributes: Vec<Attribute>,
    /// One for each operand.
    pub operand_types: Vec<String>,
    /// One for each result.
    pub result_types: Vec<String>,
    /// The code the operation is given, such as the body of a loop.
    pub regions: Vec<Region>,
}

/// A region of an operation, holding one block.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Region {
    /// The block's label without the `^`; `None` if its header is left out, as
    /// for a block that takes nothing.
    pub label: Option<String>,
    /// The values the block is given.
    pub arguments: Vec<Argument>,
    /// In the order they run. They may read values defined outside.
    pub operations: Vec<Operation>,
}

/// `name = value`, or a unit attribute's name alone.
#[derive(Clone, Debug, PartialEq)]
pub struct Attribute {
    pub name: String,
    pub value: Option<String>,
}

fn owned(texts: Vec<&str>) -> Vec<String> {
    texts.into_iter().map(str::to_string).collect()
}

fn attributes(list: parse::Attributes) -> Vec<Attribute> {
    list.into_iter()
        .map(|(name, value)| Attribute {
            name: name.to_string(),
            value: value.map(str::to_string),
        })
        .collect()
}

fn arguments(params: Vec<parse::Param>) -> Vec<Argument> {
    params
        .into_iter()
        .map(|p| Argument {
            id: p.id.to_string(),
            r#type: p.r#type.to_string(),
            attributes: attributes(p.attributes),
        })
        .collect()
}

/// How deep regions may be nested, to refuse a text that would overflow the
/// stack.
const DEPTH: usize = 64;

impl Operation {
    fn new(op: parse::Op, regions: Vec<Region>) -> Self {
        Self {
            results: owned(op.results),
            name: op.name.to_string(),
            operands: owned(op.operands),
            attributes: attributes(op.attributes),
            operand_types: owned(op.operand_types),
            result_types: owned(op.result_types),
            regions,
        }
    }

    /// Reads the operation starting on `line`, taking from `next` the lines of
    /// its regions, `depth` regions deep.
    fn parse<'a>(
        (number, line): (usize, &'a str),
        next: &mut dyn FnMut() -> Result<(usize, &'a str)>,
        depth: usize,
    ) -> Result<Self> {
        let at = || format!("line {number}");
        if !parse::opens_regions(line) {
            let op = parse::op(line).with_context(at)?;
            return Ok(Self::new(op, Vec::new()));
        }
        ensure!(depth < DEPTH, "line {number}: regions nested too deep");
        let head = parse::opening(line).with_context(at)?;
        let mut regions = Vec::new();
        let mut region = Region::default();
        // Only the first line of a region can be its block's header.
        let mut first = true;
        loop {
            let (number, line) = next()?;
            let at = || format!("line {number}");
            if parse::closes_regions(line) {
                regions.push(region);
                let op = parse::closing(line).and_then(|tail| head.complete(tail));
                return Ok(Self::new(op.with_context(at)?, regions));
            }
            if line.trim() == parse::NEXT_REGION {
                regions.push(std::mem::take(&mut region));
                first = true;
                continue;
            }
            if std::mem::take(&mut first) && line.trim_start().starts_with('^') {
                let (label, taken) = parse::block(line).with_context(at)?;
                region.label = Some(label.to_string());
                region.arguments = arguments(taken);
                continue;
            }
            let inner = Self::parse((number, line), next, depth + 1)?;
            region.operations.push(inner);
        }
    }

    /// This operation, then those of its regions however deep, in the order of
    /// the text.
    pub fn nested(&self) -> Vec<&Operation> {
        let mut found = vec![self];
        for region in &self.regions {
            for operation in &region.operations {
                found.extend(operation.nested());
            }
        }
        found
    }

    /// How many lines the operation takes in the text of a module.
    pub fn lines(&self) -> usize {
        if self.regions.is_empty() {
            return 1;
        }
        let inside = |region: &Region| {
            let operations = region.operations.iter().map(Operation::lines);
            usize::from(region.label.is_some()) + operations.sum::<usize>()
        };
        // The first line, the last, and one between each two regions.
        1 + self.regions.len() + self.regions.iter().map(inside).sum::<usize>()
    }

    /// Calls `visit` on the name and the type of each value the operation
    /// defines, those in its regions included.
    pub fn definitions<'a>(&'a self, visit: &mut impl FnMut(&'a str, &'a str)) {
        for (result, r#type) in self.results.iter().zip(&self.result_types) {
            visit(result, r#type);
        }
        for region in &self.regions {
            for argument in &region.arguments {
                visit(&argument.id, &argument.r#type);
            }
            for operation in &region.operations {
                operation.definitions(visit);
            }
        }
    }

    /// Writes the operation `indent` spaces in, without ending its last line.
    fn write(&self, f: &mut fmt::Formatter, indent: usize) -> fmt::Result {
        write!(f, "{:indent$}", "")?;
        if !self.results.is_empty() {
            list(f, &self.results)?;
            f.write_str(" = ")?;
        }
        write!(f, "\"{}\"(", self.name)?;
        list(f, &self.operands)?;
        f.write_str(")")?;
        if !self.regions.is_empty() {
            f.write_str(" ({\n")?;
            for (index, region) in self.regions.iter().enumerate() {
                if index > 0 {
                    writeln!(f, "{:indent$}{}", "", parse::NEXT_REGION)?;
                }
                if let Some(label) = &region.label {
                    write!(f, "{:indent$}^{label}", "")?;
                    if !region.arguments.is_empty() {
                        f.write_str("(")?;
                        list(f, &region.arguments)?;
                        f.write_str(")")?;
                    }
                    f.write_str(":\n")?;
                }
                for operation in &region.operations {
                    operation.write(f, indent + 2)?;
                    f.write_str("\n")?;
                }
            }
            write!(f, "{:indent$}}})", "")?;
        }
        dictionary(f, &self.attributes)?;
        f.write_str(" : (")?;
        list(f, &self.operand_types)?;
        f.write_str(") -> ")?;
        // A single type stands alone; none, or several, are in parentheses.
        match self.result_types.as_slice() {
            [one] => f.write_str(one),
            several => {
                f.write_str("(")?;
                list(f, several)?;
                f.write_str(")")
            }
        }
    }
}

impl Function {
    /// Reads the operations after the signature, up to the closing brace.
    fn parse<'a>(
        signature: parse::Signature,
        mut next: impl FnMut() -> Result<(usize, &'a str)>,
    ) -> Result<Self> {
        let arguments = arguments(signature.arguments);
        let results = signature
            .results
            .into_iter()
            .map(|p| Output {
                r#type: p.r#type.to_string(),
                attributes: attributes(p.attributes),
            })
            .collect();

        let mut operations = Vec::new();
        loop {
            let (number, line) = next()?;
            if line.trim() == "}" {
                break;
            }
            operations.push(Operation::parse((number, line), &mut next, 0)?);
        }

        Ok(Self {
            name: signature.name.to_string(),
            arguments,
            results,
            attributes: attributes(signature.attributes),
            operations,
        })
    }

    /// Calls `visit` on the name and the type of each value of the function.
    pub fn definitions<'a>(&'a self, visit: &mut impl FnMut(&'a str, &'a str)) {
        for argument in &self.arguments {
            visit(&argument.id, &argument.r#type);
        }
        for operation in &self.operations {
            operation.definitions(visit);
        }
    }

    /// How many lines the function takes in the text of a module.
    pub fn lines(&self) -> usize {
        // The signature and the closing brace, around the operations.
        2 + self.operations.iter().map(Operation::lines).sum::<usize>()
    }

    /// Writes the function, `visibility` between `func.func` and the name.
    fn write(&self, f: &mut fmt::Formatter, visibility: &str) -> fmt::Result {
        write!(f, "  func.func {visibility}@{}(", self.name)?;
        list(f, &self.arguments)?;
        f.write_str(") -> (")?;
        list(f, &self.results)?;
        f.write_str(")")?;
        if !self.attributes.is_empty() {
            f.write_str(" attributes")?;
            dictionary(f, &self.attributes)?;
        }
        writeln!(f, " {{")?;
        for operation in &self.operations {
            operation.write(f, 4)?;
            f.write_str("\n")?;
        }
        writeln!(f, "  }}")
    }
}

impl Module {
    /// The private functions, then the public one.
    pub fn functions(&self) -> impl Iterator<Item = &Function> {
        self.callees.iter().chain([&self.function])
    }

    /// That no function gives a name to two values, which the passes rely on,
    /// as the lowering does.
    pub fn check_names(&self) -> Result<()> {
        for function in self.functions() {
            let mut names = HashSet::new();
            let mut twice = None;
            function.definitions(&mut |name, _| {
                if !names.insert(name) {
                    twice.get_or_insert(name);
                }
            });
            if let Some(name) = twice {
                bail!("@{}: {name} is defined twice", function.name);
            }
        }
        Ok(())
    }

    /// Reads a module of declarations, private functions and one public
    /// function, in that order, with one operation per line, but for those with
    /// regions (see [`parse`]). Whether the calls between them make sense, and
    /// what the operations do with their regions, is left to the lowering.
    ///
    /// Blank lines and lines of comment, which a module written by hand may
    /// have, are not kept.
    pub fn parse(text: &str) -> Result<Self> {
        let said = |line: &str| {
            let line = line.trim_start();
            !line.is_empty() && !line.starts_with("//")
        };
        let mut lines = text
            .lines()
            .enumerate()
            .map(|(i, line)| (i + 1, line))
            .filter(|(_, line)| said(line));
        let mut next = move || lines.next().context("unexpected end of the module");

        let (_, header) = next()?;
        let list = match header.strip_prefix("module attributes {") {
            Some(rest) => rest.strip_suffix("} {").context("bad module line")?,
            None => {
                ensure!(header == "module {", "line 1: expected a module");
                ""
            }
        };
        let module_attributes = attributes(parse::attributes(list).context("line 1")?);

        let mut externals = Vec::new();
        let mut callees = Vec::new();
        let function = loop {
            let (number, line) = next()?;
            // A function with a body opens a brace.
            if line.trim_start().starts_with("func.func ") && !line.trim_end().ends_with('{') {
                ensure!(
                    callees.is_empty(),
                    "line {number}: declarations come before the functions"
                );
                let found = parse::declaration(line).with_context(|| format!("line {number}"))?;
                externals.push(Declaration {
                    name: found.name.to_string(),
                    arguments: owned(found.arguments),
                    results: owned(found.results),
                });
                continue;
            }
            let signature = parse::signature(line).with_context(|| format!("line {number}"))?;
            let private = signature.private;
            let function = Function::parse(signature, &mut next)?;
            if !private {
                break function;
            }
            callees.push(function);
        };
        let (number, line) = next()?;
        ensure!(
            line == "}",
            "line {number}: expected the module to end after its public function"
        );
        ensure!(next().is_err(), "unexpected text after the module");

        Ok(Self {
            attributes: module_attributes,
            externals,
            callees,
            function,
        })
    }
}

/// `a, b, c`
fn list<T: fmt::Display>(f: &mut fmt::Formatter, items: &[T]) -> fmt::Result {
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            f.write_str(", ")?;
        }
        item.fmt(f)?;
    }
    Ok(())
}

/// ` {a = 1, b}`, or nothing without attributes.
fn dictionary(f: &mut fmt::Formatter, attributes: &[Attribute]) -> fmt::Result {
    if attributes.is_empty() {
        return Ok(());
    }
    f.write_str(" {")?;
    list(f, attributes)?;
    f.write_str("}")
}

impl fmt::Display for Module {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("module")?;
        if !self.attributes.is_empty() {
            f.write_str(" attributes")?;
            dictionary(f, &self.attributes)?;
        }
        writeln!(f, " {{")?;
        for external in &self.externals {
            write!(f, "  func.func private @{}(", external.name)?;
            list(f, &external.arguments)?;
            f.write_str(") -> (")?;
            list(f, &external.results)?;
            writeln!(f, ")")?;
        }
        for callee in &self.callees {
            callee.write(f, "private ")?;
        }
        self.function.write(f, "")?;
        writeln!(f, "}}")
    }
}

impl fmt::Display for Argument {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}: {}", self.id, self.r#type)?;
        dictionary(f, &self.attributes)
    }
}

impl fmt::Display for Output {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.r#type)?;
        dictionary(f, &self.attributes)
    }
}

/// The lines of the operation, without its indentation.
impl fmt::Display for Operation {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.write(f, 0)
    }
}

impl fmt::Display for Attribute {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.name)?;
        match &self.value {
            Some(value) => write!(f, " = {value}"),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODULE: &str = r#"module attributes {runtime.weights = "m.safetensors"} {
  func.func @main_graph(%arg0: tensor<?x2xf32> {runtime.name = "x"}, %arg1: tensor<*x!runtime.unknown>) -> (tensor<1xf32> {runtime.name = "y"}, none) {
    %none = "runtime.none"() : () -> none
    %0, %1 = "runtime.split"(%arg0, %none) {axis = 0 : i64} : (tensor<?x2xf32>, none) -> (tensor<1xf32>, tensor<1xf32>)
    %2 = "runtime.constant"() {value = dense<"0x00,}"> : tensor<1xi8>, unit} : () -> tensor<1xi8>
    "func.return"(%0, %none) : (tensor<1xf32>, none) -> ()
  }
}
"#;

    #[test]
    fn prints_what_it_read() {
        let module = Module::parse(MODULE).unwrap();
        assert_eq!(module.to_string(), MODULE);
        let bare = MODULE.replace(r#" attributes {runtime.weights = "m.safetensors"}"#, "");
        assert_eq!(Module::parse(&bare).unwrap().to_string(), bare);
    }

    #[test]
    fn holds_each_part() {
        let module = Module::parse(MODULE).unwrap();
        let function = &module.function;
        assert_eq!(function.name, "main_graph");
        assert_eq!(function.arguments[1].id, "%arg1");
        assert_eq!(function.results[1].r#type, "none");
        let split = &function.operations[1];
        assert_eq!(split.name, "runtime.split");
        assert_eq!(split.results, ["%0", "%1"]);
        assert_eq!(split.operands, ["%arg0", "%none"]);
        assert_eq!(split.attributes[0].value.as_deref(), Some("0 : i64"));
        assert_eq!(function.operations[2].attributes[1].value, None);
        assert!(function.operations[3].result_types.is_empty());
    }

    #[test]
    fn reads_what_the_lowering_writes() {
        let directory = std::env::temp_dir().join(format!("onnxtore-ast-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let input = directory.join("m.onnx.mlir");
        let onnx = r#"module attributes {
  onnx.opset_import = [{domain = "", version = 20 : si64}]
} {
  func.func @main_graph(%arg0: tensor<2xf32> {onnx.name = "x"}) -> (tensor<2xf32> {onnx.name = "y"}) {
    %0 = "onnx.Clip"(%arg0) : (tensor<2xf32>) -> tensor<2xf32>
    "onnx.Return"(%0) : (tensor<2xf32>) -> ()
  }
}
"#;
        std::fs::write(&input, onnx).unwrap();
        crate::mlir::lowerings::onnx2runtime::lower(&input, &|_| ()).unwrap();
        let text = std::fs::read_to_string(directory.join("m.runtime.mlir")).unwrap();
        assert_eq!(Module::parse(&text).unwrap().to_string(), text);
        std::fs::remove_dir_all(directory).unwrap();
    }

    const CALLS: &str = r#"module {
  func.func private @double(%arg0: tensor<2xf32>) -> (tensor<2xf32>) attributes {runtime.target = "wgpu"} {
    %0 = "runtime.add"(%arg0, %arg0) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%0) : (tensor<2xf32>) -> ()
  }
  func.func private @twice(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
    %0 = "func.call"(%arg0) {callee = @double} : (tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%0) : (tensor<2xf32>) -> ()
  }
  func.func @main_graph(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
    %0 = "func.call"(%arg0) {callee = @twice} : (tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%0) : (tensor<2xf32>) -> ()
  }
}
"#;

    #[test]
    fn reads_private_functions() {
        let module = Module::parse(CALLS).unwrap();
        assert_eq!(module.to_string(), CALLS);
        let names: Vec<&str> = module.functions().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["double", "twice", "main_graph"]);
        assert_eq!(module.callees.len(), 2);
        assert_eq!(module.callees[0].attributes[0].name, "runtime.target");
        assert!(module.function.attributes.is_empty());
        let call = &module.function.operations[0];
        assert_eq!(call.name, "func.call");
        assert_eq!(call.attributes[0].value.as_deref(), Some("@twice"));
    }

    /// A loop holding a loop, and an operation with two regions, the first
    /// without a header.
    const REGIONS: &str = r#"module {
  func.func @main_graph(%arg0: tensor<i64>, %arg1: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %0, %1 = "test.loop"(%arg0, %arg1, %arg1) ({
    ^bb0(%i: tensor<i64>, %a: tensor<4xf32>, %b: tensor<4xf32>):
      %2 = "test.loop"(%i, %a) ({
      ^bb0(%j: tensor<i64>, %c: tensor<4xf32>):
        %3 = "runtime.add"(%c, %b) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
        "test.yield"(%3) : (tensor<4xf32>) -> ()
      }) : (tensor<i64>, tensor<4xf32>) -> tensor<4xf32>
      "test.yield"(%2, %a) : (tensor<4xf32>, tensor<4xf32>) -> ()
    }) {flag = 1 : i64, text = "}) ({"} : (tensor<i64>, tensor<4xf32>, tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)
    "test.two"() ({
      "test.yield"() : () -> ()
    }, {
    ^other:
    }) : () -> ()
    "func.return"(%0, %1) : (tensor<4xf32>, tensor<4xf32>) -> ()
  }
}
"#;

    #[test]
    fn prints_the_regions_it_read() {
        let module = Module::parse(REGIONS).unwrap();
        assert_eq!(module.to_string(), REGIONS);

        let operations = &module.function.operations;
        // The lines each takes add up to those of the text.
        assert_eq!(module.function.lines() + 2, REGIONS.lines().count());
        let names: Vec<&str> = operations[0]
            .nested()
            .iter()
            .map(|o| o.name.as_str())
            .collect();
        assert_eq!(
            names,
            [
                "test.loop",
                "test.loop",
                "runtime.add",
                "test.yield",
                "test.yield"
            ]
        );
        let mut defined = Vec::new();
        module
            .function
            .definitions(&mut |name, _| defined.push(name));
        assert_eq!(
            defined,
            [
                "%arg0", "%arg1", "%0", "%1", "%i", "%a", "%b", "%2", "%j", "%c", "%3"
            ]
        );
        module.check_names().unwrap();
        let twice = Module::parse(&REGIONS.replace("%c: tensor", "%a: tensor")).unwrap();
        let error = twice.check_names().unwrap_err().to_string();
        assert_eq!(error, "@main_graph: %a is defined twice");
        assert_eq!(operations.len(), 3);
        let outer = &operations[0];
        assert_eq!(outer.results, ["%0", "%1"]);
        assert_eq!(outer.attributes.len(), 2);
        let body = &outer.regions[0];
        assert_eq!(body.label.as_deref(), Some("bb0"));
        assert_eq!(body.arguments[1].id, "%a");
        assert_eq!(body.operations.len(), 2);
        let inner = &body.operations[0].regions[0];
        assert_eq!(inner.operations[0].operands, ["%c", "%b"]);
        let two = &operations[1].regions;
        assert_eq!(two.len(), 2);
        assert_eq!((&two[0].label, two[0].operations.len()), (&None, 1));
        assert_eq!(two[1].label.as_deref(), Some("other"));
        assert!(two[1].operations.is_empty());
        // An operation alone prints its lines from the margin.
        let alone = operations[1].to_string();
        assert!(alone.starts_with("\"test.two\"() ({\n  \"test.yield\""));
        assert!(alone.ends_with("\n}) : () -> ()"), "{alone}");
    }

    #[test]
    fn rejects_broken_regions() {
        for bad in [
            // Never closed, closed twice, a bad header, and counts that differ.
            &REGIONS.replace("    }) : () -> ()\n", ""),
            &REGIONS.replace(
                "    }) : () -> ()\n",
                "    }) : () -> ()\n    }) : () -> ()\n",
            ),
            &REGIONS.replace("^other:", "^other"),
            &REGIONS.replace("-> tensor<4xf32>\n      \"test", "-> ()\n      \"test"),
        ] {
            assert!(Module::parse(bad).is_err(), "{bad}");
        }
        // Too deep to read.
        let open = "\"a\"() ({\n".repeat(DEPTH + 1);
        let close = "}) : () -> ()\n".repeat(DEPTH + 1);
        let deep = format!(
            "module {{\nfunc.func @f() -> () {{\n{open}{close}\"func.return\"() : () -> ()\n}}\n}}\n"
        );
        let error = format!("{:#}", Module::parse(&deep).unwrap_err());
        assert!(error.contains("too deep"), "{error}");
    }

    #[test]
    fn leaves_out_comments_and_blank_lines() {
        let commented = REGIONS.replace('\n', "\n\n  // Said.\n");
        let module = Module::parse(&format!("// First.\n{commented}")).unwrap();
        assert_eq!(module.to_string(), REGIONS);
    }

    #[test]
    fn reads_declarations() {
        let declared = "  func.func private @pick(tensor<2xf32>) -> (tensor<1xi64>)\n  \
                        func.func private @done() -> ()\n";
        let text = CALLS.replacen("module {\n", &format!("module {{\n{declared}"), 1);
        let module = Module::parse(&text).unwrap();
        assert_eq!(module.to_string(), text);
        assert_eq!(module.externals[0].name, "pick");
        assert_eq!(module.externals[0].results, ["tensor<1xi64>"]);
        assert!(module.externals[1].arguments.is_empty());
        assert_eq!(module.callees.len(), 2);
        // After a function.
        let late = CALLS.replace("  func.func @main", &format!("{declared}  func.func @main"));
        assert!(Module::parse(&late).is_err());
    }

    #[test]
    fn rejects_what_is_not_a_module() {
        for bad in [
            "",
            "module {\n}\n",
            &MODULE.replace("  }\n}\n", "  }\n"),
            &format!("{MODULE}more\n"),
            &MODULE.replace("\"runtime.none\"() :", "\"runtime.none\"( :"),
            // No public function, two of them, and one before a private one.
            &CALLS.replace("func.func @main", "func.func private @main"),
            &CALLS.replace("private @twice", "@twice"),
        ] {
            assert!(Module::parse(bad).is_err(), "{bad}");
        }
    }
}
