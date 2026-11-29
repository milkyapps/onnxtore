//! Lowers `<name>.onnx.mlir` to `<name>.runtime.mlir`.
//!
//! The lowering is one to one: every `onnx` operation becomes one `runtime`
//! operation, with defaults made explicit and ONNX-only bookkeeping dropped
//! (node and value names, apart from the function's inputs and outputs). It
//! never ignores something it does not understand: an unknown operator,
//! attribute or attribute value is an error. The names a function's inputs and
//! outputs carry, `onnx.name` and `onnx.dim_params`, are respelled as
//! `runtime.name` and `runtime.dim_params`.
//!
//! It streams one line at a time, since a single constant can be very large.

use std::borrow::Cow;
use std::io::{BufRead, Write};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};

use crate::mlir;
use crate::mlir::dialects::onnx;
use crate::mlir::dialects::runtime::{self, Kind, OpDef, Operands, Operation};
use crate::mlir::parse::{self, Attributes, Op, Param};

/// The value that stands for every omitted optional operand.
const NONE: &str = "%none";
/// Operator semantics differ outside these versions of the default ONNX opset.
const OPSETS: std::ops::RangeInclusive<i64> = 18..=22;

/// Writes the `runtime` version of `input` next to it.
pub fn lower(input: &Path, report: &dyn Fn(f64)) -> Result<()> {
    let module = mlir::open(input, report)?;
    mlir::generate(&runtime::output_path(input), |out| {
        lower_module(module, out)
    })
}

/// Lowers the module.
fn lower_module(mut input: impl BufRead, out: &mut impl Write) -> Result<()> {
    let mut line = String::new();
    let mut number = 0;
    let mut next = |line: &mut String| -> Result<usize> {
        line.clear();
        number += 1;
        ensure!(
            input.read_line(line)? > 0,
            "line {number}: unexpected end of file"
        );
        Ok(number)
    };

    next(&mut line)?;
    ensure!(line.trim() == "module attributes {", "expected a module");
    let mut opset = None;
    let mut weights = None;
    loop {
        next(&mut line)?;
        if line.trim() == "} {" {
            break;
        }
        if let Some(list) = line.trim().strip_prefix("onnx.opset_import = ") {
            opset = default_opset(list)?;
        }
        if let Some(name) = line.trim().strip_prefix("onnx.weights = ") {
            weights = Some(name.trim_end_matches(',').to_string());
        }
    }
    let opset = opset.context("the module imports no default ONNX opset")?;
    ensure!(
        OPSETS.contains(&opset),
        "ONNX opset {opset} is not supported (only {} to {})",
        OPSETS.start(),
        OPSETS.end()
    );

    next(&mut line)?;
    match weights {
        Some(file) => writeln!(out, "module attributes {{runtime.weights = {file}}} {{")?,
        None => writeln!(out, "module {{")?,
    }
    write_signature(out, &line)?;

    let mut has_none = false;
    let mut returned = false;
    loop {
        let number = next(&mut line)?;
        if line.trim() == "}" {
            break;
        }
        (|| -> Result<()> {
            ensure!(!returned, "operation after the return");
            let op = parse::op(&line)?;
            returned = op.name == "onnx.Return";
            lower_op(out, &op, &mut has_none).with_context(|| format!("lowering {}", op.name))
        })()
        .with_context(|| format!("line {number}"))?;
    }
    ensure!(returned, "the function never returns");
    next(&mut line)?;
    ensure!(line.trim() == "}", "expected a single function");
    writeln!(out, "  }}\n}}")?;
    Ok(())
}

/// The version of `ai.onnx` in `[{domain = "", version = 20 : si64}, ...]`.
fn default_opset(list: &str) -> Result<Option<i64>> {
    let list = list.trim().trim_start_matches('[').trim_end_matches(']');
    for entry in parse::split(list)? {
        let entry = entry.trim_start_matches('{').trim_end_matches('}');
        let fields = parse::attributes(entry)?;
        if matches!(find(&fields, "domain"), Some("\"\"" | "\"ai.onnx\"")) {
            let version = find(&fields, "version").context("opset without a version")?;
            return Ok(Some(integer(version)?));
        }
    }
    Ok(None)
}

fn write_signature(out: &mut impl Write, line: &str) -> Result<()> {
    let signature = parse::signature(line)?;
    let param = |p: &Param| -> Result<String> {
        let mut text = runtime_type(p.r#type)?;
        // The names the model gave this value, respelled for `runtime`.
        let mut attributes = Vec::new();
        if let Some(name) = find(&p.attributes, "onnx.name") {
            attributes.push(format!("runtime.name = {name}"));
        }
        if let Some(dims) = find(&p.attributes, "onnx.dim_params") {
            ensure!(
                dims.starts_with('[') && dims.ends_with(']'),
                "dim_params {dims} is not a list"
            );
            attributes.push(format!("runtime.dim_params = {dims}"));
        }
        if !attributes.is_empty() {
            text += &format!(" {{{}}}", attributes.join(", "));
        }
        Ok(text)
    };
    let arguments = signature
        .arguments
        .iter()
        .map(|p| Ok(format!("{}: {}", p.id, param(p)?)))
        .collect::<Result<Vec<_>>>()?;
    let results = signature
        .results
        .iter()
        .map(param)
        .collect::<Result<Vec<_>>>()?;
    writeln!(
        out,
        "  func.func @{}({}) -> ({}) {{",
        signature.name,
        arguments.join(", "),
        results.join(", ")
    )?;
    Ok(())
}

fn runtime_type(r#type: &str) -> Result<String> {
    let converted = r#type.replace("!onnx.unknown", runtime::UNKNOWN);
    ensure!(
        !converted.contains("!onnx."),
        "type {type} has no runtime equivalent"
    );
    Ok(converted)
}

/// The `runtime` operation for an ONNX operator.
fn target(operator: &str) -> Option<&'static OpDef> {
    Some(match operator {
        "NoValue" => &runtime::NONE,
        "Constant" => &runtime::CONSTANT,
        "Weight" => &runtime::WEIGHT,
        "ConstantOfShape" => &runtime::FULL,
        "Add" => &runtime::ADD,
        "Sub" => &runtime::SUB,
        "Mul" => &runtime::MUL,
        "Div" => &runtime::DIV,
        "Pow" => &runtime::POWF,
        "Max" => &runtime::MAX_PAIR,
        "Neg" => &runtime::NEG,
        "Reciprocal" => &runtime::RECIP,
        "Sqrt" => &runtime::SQRT,
        "Log" => &runtime::LOG,
        "Sin" => &runtime::SIN,
        "Cos" => &runtime::COS,
        "Equal" => &runtime::EQUAL,
        "Less" => &runtime::LOWER,
        "LessOrEqual" => &runtime::LOWER_EQUAL,
        "And" => &runtime::BOOL_AND,
        "Where" => &runtime::SELECT,
        "Clip" => &runtime::CLAMP,
        "Cast" => &runtime::CAST,
        "Relu" => &runtime::RELU,
        "Sigmoid" => &runtime::SIGMOID,
        "Tanh" => &runtime::TANH,
        "Elu" => &runtime::ELU,
        "Gelu" => &runtime::GELU,
        "Softmax" => &runtime::SOFTMAX,
        "ReduceMean" => &runtime::MEAN_DIM,
        "ReduceSum" => &runtime::SUM_DIM,
        "ArgMin" => &runtime::ARGMIN,
        "Shape" => &runtime::SHAPE,
        "Reshape" => &runtime::RESHAPE,
        "Transpose" => &runtime::PERMUTE,
        "Squeeze" => &runtime::SQUEEZE,
        "Unsqueeze" => &runtime::UNSQUEEZE,
        "Expand" => &runtime::EXPAND,
        "Tile" => &runtime::REPEAT,
        "Concat" => &runtime::CAT,
        "Split" => &runtime::SPLIT,
        "Slice" => &runtime::SLICE,
        "Pad" => &runtime::PAD,
        "Gather" => &runtime::TAKE,
        "GatherND" => &runtime::GATHER_ND,
        "ScatterND" => &runtime::SCATTER_ND,
        "Range" => &runtime::RANGE,
        "MatMul" => &runtime::MATMUL,
        "Conv" => &runtime::CONV,
        "ConvTranspose" => &runtime::CONV_TRANSPOSE,
        "LayerNormalization" => &runtime::LAYER_NORM,
        "STFT" => &runtime::STFT,
        "com.microsoft.MatMulNBits" => &runtime::MATMUL_NBITS,
        "com.microsoft.GatherBlockQuantized" => &runtime::GATHER_BLOCK_QUANTIZED,
        _ => return None,
    })
}

/// The ONNX default of an attribute, already spelled for `runtime`. Defaults that
/// depend on the operands are handled by [`derived_default`].
fn default(operator: &str, attribute: &str) -> Option<&'static str> {
    Some(match (operator, attribute) {
        ("ConstantOfShape", "value") => "dense<\"0x00000000\"> : tensor<1xf32>",
        ("Elu", "alpha") => "1.0e0 : f32",
        ("Gelu", "approximate") => "\"none\"",
        ("Softmax" | "LayerNormalization", "axis") => "-1 : i64",
        ("ReduceMean" | "ReduceSum" | "ArgMin", "keepdims") => "1 : i64",
        ("ReduceMean" | "ReduceSum", "noop_with_empty_axes") => "0 : i64",
        ("ArgMin", "axis" | "select_last_index") => "0 : i64",
        ("Shape", "start") => "0 : i64",
        // Ends are clamped to the rank, so the largest value means "all".
        ("Shape", "end") => "9223372036854775807 : i64",
        ("Reshape", "allowzero") => "0 : i64",
        ("Transpose", "perm") => "[]",
        ("Split" | "Gather", "axis") => "0 : i64",
        ("Pad", "mode") => "\"constant\"",
        ("GatherND", "batch_dims") => "0 : i64",
        ("ScatterND", "reduction") => "\"none\"",
        ("Conv" | "ConvTranspose", "group") => "1 : i64",
        ("LayerNormalization", "epsilon") => "1.0e-5 : f32",
        ("STFT", "onesided") => "1 : i64",
        ("com.microsoft.MatMulNBits", "bits") => "4 : i64",
        ("com.microsoft.GatherBlockQuantized", "bits") => "4 : i64",
        ("com.microsoft.GatherBlockQuantized", "block_size") => "128 : i64",
        ("com.microsoft.GatherBlockQuantized", "gather_axis") => "0 : i64",
        ("com.microsoft.GatherBlockQuantized", "quantize_axis") => "1 : i64",
        _ => return None,
    })
}

/// Convolution defaults, whose lengths follow the number of spatial dimensions.
fn derived_default(op: &Op, attribute: &str) -> Option<String> {
    let (value, per_axis) = match attribute {
        "strides" | "dilations" => ("1", 1),
        "pads" => ("0", 2),
        "output_padding" => ("0", 1),
        _ => return None,
    };
    let rank = match find(&op.attributes, "kernel_shape") {
        Some(list) => list.split(',').count(),
        // The weight is `channels x channels x spatial...`.
        None => {
            let weight = op.operand_types.get(1)?.strip_prefix("tensor<")?;
            (!weight.starts_with('*')).then_some(())?;
            weight.matches('x').count().checked_sub(2)?
        }
    };
    Some(format!("[{}]", vec![value; rank * per_axis].join(", ")))
}

/// Whether an attribute with no `runtime` counterpart can be left behind.
fn droppable(operator: &str, name: &str, value: Option<&str>, results: usize) -> bool {
    match (operator, name) {
        // Only explicit padding is representable.
        ("Conv" | "ConvTranspose", "auto_pad") => value == Some("\"NOTSET\""),
        // Implied by the weight's shape.
        ("Conv" | "ConvTranspose", "kernel_shape") => true,
        // Implied by the number of results.
        ("Split", "num_outputs") => value == Some(&format!("{results} : si64")),
        ("Cast", "saturate") => value == Some("1 : si64"),
        // Normalization statistics in f32.
        ("LayerNormalization", "stash_type") => value == Some("1 : si64"),
        // A performance hint to ONNX Runtime.
        ("com.microsoft.MatMulNBits", "accuracy_level") => true,
        ("NoValue", "value") => value.is_none(),
        ("com.microsoft.MatMulNBits" | "com.microsoft.GatherBlockQuantized", _) => {
            matches!(name, "domain_name" | "function_name")
        }
        _ => false,
    }
}

fn lower_op(out: &mut impl Write, op: &Op, has_none: &mut bool) -> Result<()> {
    let name = op
        .name
        .strip_prefix("onnx.")
        .context("not an onnx operation")?;
    let mut operand_types = op
        .operand_types
        .iter()
        .map(|t| runtime_type(t))
        .collect::<Result<Vec<_>>>()?;
    if name == "Return" {
        let types = operand_types.join(", ");
        writeln!(
            out,
            "    \"func.return\"({}) : ({types}) -> ()",
            op.operands.join(", ")
        )?;
        return Ok(());
    }

    // Custom operators are identified by domain and name.
    let custom;
    let operator = if name == "Custom" {
        let text = |key| {
            find(&op.attributes, key)
                .map(|v| v.trim_matches('"'))
                .with_context(|| format!("custom operation without {key}"))
        };
        custom = format!("{}.{}", text("domain_name")?, text("function_name")?);
        custom.as_str()
    } else {
        name
    };
    // A constant that refers to the weights file is its own operation.
    let operator = match operator {
        "Constant" if find(&op.attributes, "weight").is_some() => "Weight",
        other => other,
    };
    let def = target(operator).with_context(|| format!("no runtime operation for {operator}"))?;

    let mut results = op.results.clone();
    let mut result_types = op
        .result_types
        .iter()
        .map(|t| runtime_type(t))
        .collect::<Result<Vec<_>>>()?;
    // Optional outputs the model does not ask for.
    if let Some(count) = def.results {
        while results.len() > count && result_types.last().is_some_and(|t| t == "none") {
            results.pop();
            result_types.pop();
        }
    }

    // Every attribute the definition lists, in its order.
    let mut values = Vec::with_capacity(def.attributes.len());
    let mut consumed = Vec::new();
    for attribute in def.attributes {
        // `Cast` names its target with an ONNX type number.
        let source = match (operator, attribute.name) {
            ("Cast", "dtype") => "to",
            ("Weight", "name") => "weight",
            (_, other) => other,
        };
        let value = match find(&op.attributes, source) {
            Some(value) => {
                consumed.push(source);
                convert(value, attribute.kind)?
            }
            None => match default(operator, attribute.name) {
                Some(value) => value.into(),
                None => derived_default(op, attribute.name)
                    .with_context(|| format!("missing attribute `{source}`"))?
                    .into(),
            },
        };
        values.push((attribute.name, value));
    }
    for &(key, value) in &op.attributes {
        // `onnx...` attributes only record names from the source model.
        ensure!(
            consumed.contains(&key)
                || key.starts_with("onnx")
                || droppable(operator, key, value, results.len()),
            "attribute `{key}` is not supported"
        );
    }

    let mut operands = op.operands.clone();
    // The fifth input of `MatMulNBits` is a deprecated group index, before the
    // bias.
    if operator == "com.microsoft.MatMulNBits" && operands.len() > 4 {
        ensure!(operand_types[4] == "none", "`g_idx` is not supported");
        operands.remove(4);
        operand_types.remove(4);
    }
    if let Operands::Fixed { required, optional } = def.operands {
        let arity = required + optional;
        ensure!(
            (required..=arity).contains(&operands.len()),
            "expected {required} to {arity} operands, found {}",
            operands.len()
        );
        if operands.len() < arity {
            if !*has_none {
                Operation {
                    def: &runtime::NONE,
                    results: &[NONE],
                    operands: &[],
                    attributes: &[],
                    operand_types: &[],
                    result_types: &["none"],
                }
                .write(out)?;
                *has_none = true;
            }
            operands.resize(arity, NONE);
            operand_types.resize(arity, "none".into());
        }
    }

    let attributes: Vec<(&str, &str)> = values.iter().map(|(n, v)| (*n, v.as_ref())).collect();
    let operand_types: Vec<&str> = operand_types.iter().map(String::as_str).collect();
    let result_types: Vec<&str> = result_types.iter().map(String::as_str).collect();
    Operation {
        def,
        results: &results,
        operands: &operands,
        attributes: &attributes,
        operand_types: &operand_types,
        result_types: &result_types,
    }
    .write(out)
}

/// Respells an `onnx` attribute value for `runtime`. Large values are borrowed.
fn convert(value: &str, kind: Kind) -> Result<Cow<'_, str>> {
    Ok(match kind {
        Kind::Int => format!("{} : i64", integer(value)?).into(),
        Kind::Type => {
            let code = i32::try_from(integer(value)?)?;
            onnx::element_type(code)?.0.into()
        }
        Kind::Float | Kind::Str | Kind::Ints | Kind::Dense => value.into(),
    })
}

/// Reads `5 : si64`.
fn integer(value: &str) -> Result<i64> {
    match value.strip_suffix(" : si64") {
        Some(number) => number.parse().context("bad integer"),
        None => bail!("expected an si64 integer, found {value:.40}"),
    }
}

/// The value of the attribute `name`, if present and not a unit attribute.
fn find<'a>(attributes: &Attributes<'a>, name: &str) -> Option<&'a str> {
    attributes
        .iter()
        .find(|(key, _)| *key == name)
        .and_then(|(_, value)| *value)
}

#[cfg(test)]
mod tests;
