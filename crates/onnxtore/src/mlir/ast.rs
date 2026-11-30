//! The syntax tree of a `runtime` module, to be rewritten by passes.
//!
//! [`Module::parse`] reads the text this tool writes, and printing the module
//! (`to_string`) writes it back exactly: a module that nothing changed prints as
//! it was read.
//!
//! Names, types and attribute values are kept as they are spelled.

use std::fmt;

use anyhow::{Context, Result, ensure};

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

/// `results = "name"(operands) {attributes} : (types) -> types`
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

impl Function {
    /// Reads the operations after the signature, up to the closing brace.
    fn parse<'a>(
        signature: parse::Signature,
        mut next: impl FnMut() -> Result<(usize, &'a str)>,
    ) -> Result<Self> {
        let arguments = signature
            .arguments
            .into_iter()
            .map(|p| Argument {
                id: p.id.to_string(),
                r#type: p.r#type.to_string(),
                attributes: attributes(p.attributes),
            })
            .collect();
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
            let op = parse::op(line).with_context(|| format!("line {number}"))?;
            operations.push(Operation {
                results: owned(op.results),
                name: op.name.to_string(),
                operands: owned(op.operands),
                attributes: attributes(op.attributes),
                operand_types: owned(op.operand_types),
                result_types: owned(op.result_types),
            });
        }

        Ok(Self {
            name: signature.name.to_string(),
            arguments,
            results,
            attributes: attributes(signature.attributes),
            operations,
        })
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
            writeln!(f, "    {operation}")?;
        }
        writeln!(f, "  }}")
    }
}

impl Module {
    /// The private functions, then the public one.
    pub fn functions(&self) -> impl Iterator<Item = &Function> {
        self.callees.iter().chain([&self.function])
    }

    /// Reads a module of declarations, private functions and one public
    /// function, in that order, with one operation per line. Whether the calls
    /// between them make sense is left to the lowering.
    pub fn parse(text: &str) -> Result<Self> {
        let mut lines = text.lines().enumerate().map(|(i, line)| (i + 1, line));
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

/// The line of the operation, without its indentation.
impl fmt::Display for Operation {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        if !self.results.is_empty() {
            list(f, &self.results)?;
            f.write_str(" = ")?;
        }
        write!(f, "\"{}\"(", self.name)?;
        list(f, &self.operands)?;
        f.write_str(")")?;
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
