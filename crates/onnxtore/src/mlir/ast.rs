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

/// `module attributes {...} { func.func ... }`
#[derive(Clone, Debug, PartialEq)]
pub struct Module {
    pub attributes: Vec<Attribute>,
    /// The one function of the module.
    pub function: Function,
}

/// `func.func @name(arguments) -> (results) { operations }`
#[derive(Clone, Debug, PartialEq)]
pub struct Function {
    /// Without the `@`.
    pub name: String,
    pub arguments: Vec<Argument>,
    pub results: Vec<Output>,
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

impl Module {
    /// Reads a module of one function, with one operation per line.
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

        let (number, line) = next()?;
        let signature = parse::signature(line).with_context(|| format!("line {number}"))?;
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
        let (number, line) = next()?;
        ensure!(line == "}", "line {number}: expected a single function");
        ensure!(next().is_err(), "unexpected text after the module");

        Ok(Self {
            attributes: module_attributes,
            function: Function {
                name: signature.name.to_string(),
                arguments,
                results,
                operations,
            },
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
        self.function.fmt(f)?;
        writeln!(f, "}}")
    }
}

impl fmt::Display for Function {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "  func.func @{}(", self.name)?;
        list(f, &self.arguments)?;
        f.write_str(") -> (")?;
        list(f, &self.results)?;
        writeln!(f, ") {{")?;
        for operation in &self.operations {
            writeln!(f, "    {operation}")?;
        }
        writeln!(f, "  }}")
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

    #[test]
    fn rejects_what_is_not_one_function() {
        for bad in [
            "",
            "module {\n}\n",
            &MODULE.replace("  }\n}\n", "  }\n"),
            &format!("{MODULE}more\n"),
            &MODULE.replace("\"runtime.none\"() :", "\"runtime.none\"( :"),
        ] {
            assert!(Module::parse(bad).is_err(), "{bad}");
        }
    }
}
