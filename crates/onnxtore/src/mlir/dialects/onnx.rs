//! The `onnx` dialect: writes an ONNX model as textual MLIR.
//!
//! The mapping follows onnx-mlir's dialect and changes nothing in the graph:
//!
//! | ONNX                     | MLIR                                  |
//! |--------------------------|---------------------------------------|
//! | model                    | `module`                              |
//! | graph                    | `func.func @main_graph`               |
//! | graph input / output     | function argument / `onnx.Return`     |
//! | initializer              | `onnx.Constant`                       |
//! | large constant           | `onnx.Constant {weight}` + weights    |
//! | node                     | one `onnx.<OpType>` operation         |
//! | node outside `ai.onnx`   | one `onnx.Custom` operation           |
//! | omitted optional value   | `onnx.NoValue`, or a `none` result    |
//!
//! Operations use MLIR's generic syntax. Types come only from what the model
//! declares: there is no shape inference, so an undeclared one is
//! `tensor<*x!onnx.unknown>`.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail, ensure};
use prost::Message;

use crate::hub;
use crate::mlir::{self, float, is_identifier, key, quote, ranked};
use crate::onnx::{self, attribute_type};
use crate::weights::{self, Weight};

/// For values whose type the model leaves out. A made-up dialect type, because
/// MLIR has no "unknown element type" and guessing one would change the model.
const UNKNOWN: &str = "tensor<*x!onnx.unknown>";

/// `<name>.<dialect>.mlir`
pub fn output_path(path: &Path) -> PathBuf {
    path.with_extension("onnx.mlir")
}

/// From the model at `path`, writes `dest` (an `.onnx.mlir` file) and the
/// model's weights, `pack` (a `.safetensors` file), creating their directories if needed.
/// The text names the weights by the pack's file name. `report` is told the
/// fraction done.
pub fn convert(path: &Path, dest: &Path, pack: &Path, report: &dyn Fn(f64)) -> Result<()> {
    for directory in [dest, pack].into_iter().filter_map(Path::parent) {
        fs::create_dir_all(directory)
            .with_context(|| format!("creating {}", directory.display()))?;
    }
    mlir::generate(dest, |out| {
        let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        report(0.1);
        let mut model = onnx::Model::decode(bytes.as_slice()).context("not a valid ONNX model")?;
        drop(bytes);
        report(0.2);
        // External data sits beside the model.
        let models = path.parent().unwrap_or(Path::new("."));
        let weights = take_weights(&mut model, models)?;
        report(0.35);
        weights::write(pack, weights)?;
        report(0.6);
        let pack_name = pack.file_name().context("model without a file name")?;
        let rest = |done: f64| report(0.6 + 0.4 * done);
        write_model(out, &model, models, &pack_name.to_string_lossy(), &rest)
    })
}

/// Whether a constant is stored in the weights file rather than inline.
fn is_weight(tensor: &onnx::Tensor) -> bool {
    element_type(tensor.data_type).is_ok_and(|(_, size)| {
        let bytes = tensor
            .dims
            .iter()
            .fold(size as i64, |n, d| n.saturating_mul(*d));
        bytes > weights::INLINE_LIMIT as i64
    })
}

/// The tensor held by a `Constant` node.
fn constant_value(node: &onnx::Node) -> Option<&onnx::Tensor> {
    (node.op_type == "Constant" && matches!(node.domain.as_str(), "" | "ai.onnx"))
        .then(|| node.attribute.iter().find(|a| a.name == "value"))
        .flatten()
        .and_then(|a| a.t.as_ref())
}

/// Moves the data of every large constant out of the model, named after the
/// value it defines. Shapes and types stay.
fn take_weights(model: &mut onnx::Model, directory: &Path) -> Result<Vec<Weight>> {
    let mut found = Vec::new();
    let mut take = |name: &str, tensor: &mut onnx::Tensor| -> Result<()> {
        // `None` when the bytes are the tensor's own `raw_data`.
        let converted = match tensor_bytes(tensor, directory)? {
            Cow::Owned(bytes) => Some(bytes),
            Cow::Borrowed(_) => None,
        };
        let bytes = converted.unwrap_or_else(|| std::mem::take(&mut tensor.raw_data));
        found.push(Weight {
            name: name.to_string(),
            element: element_type(tensor.data_type)?.0,
            shape: tensor
                .dims
                .iter()
                .map(|d| usize::try_from(*d))
                .collect::<Result<_, _>>()?,
            bytes,
        });
        Ok(())
    };
    let Some(graph) = &mut model.graph else {
        return Ok(found);
    };
    for tensor in graph.initializer.iter_mut().filter(|t| is_weight(t)) {
        let name = tensor.name.clone();
        take(&name, tensor)?;
    }
    for node in &mut graph.node {
        if !constant_value(node).is_some_and(is_weight) {
            continue;
        }
        let name = node.output.first().context("constant without an output")?;
        let value = node.attribute.iter_mut().find(|a| a.name == "value");
        if let Some(tensor) = value.and_then(|a| a.t.as_mut()) {
            take(name, tensor)?;
        }
    }
    Ok(found)
}

/// An SSA value that has been defined.
#[derive(Clone)]
struct Value {
    id: String,
    r#type: String,
}

/// `pack` is the file name of the weights taken out by [`take_weights`].
fn write_model(
    out: &mut impl Write,
    model: &onnx::Model,
    directory: &Path,
    pack: &str,
    report: &dyn Fn(f64),
) -> Result<()> {
    let graph = model.graph.as_ref().context("the model has no graph")?;
    ensure!(
        model.functions.is_empty(),
        "model-local functions are not supported"
    );
    ensure!(
        graph.sparse_initializer.is_empty(),
        "sparse initializers are not supported"
    );

    // Types the model declares, by value name.
    let mut declared: HashMap<&str, (String, Option<String>)> = HashMap::new();
    for info in graph
        .value_info
        .iter()
        .chain(&graph.input)
        .chain(&graph.output)
    {
        declared.insert(&info.name, declared_type(info)?);
    }

    writeln!(out, "module attributes {{")?;
    writeln!(out, "  onnx.ir_version = {} : si64,", model.ir_version)?;
    writeln!(
        out,
        "  onnx.producer_name = {},",
        quote(model.producer_name.as_bytes())
    )?;
    writeln!(
        out,
        "  onnx.producer_version = {},",
        quote(model.producer_version.as_bytes())
    )?;
    writeln!(out, "  onnx.domain = {},", quote(model.domain.as_bytes()))?;
    writeln!(
        out,
        "  onnx.model_version = {} : si64,",
        model.model_version
    )?;
    writeln!(out, "  onnx.graph_name = {},", quote(graph.name.as_bytes()))?;
    let opsets: Vec<String> = model
        .opset_import
        .iter()
        .map(|o| {
            format!(
                "{{domain = {}, version = {} : si64}}",
                quote(o.domain.as_bytes()),
                o.version
            )
        })
        .collect();
    writeln!(out, "  onnx.weights = {},", quote(pack.as_bytes()))?;
    writeln!(out, "  onnx.opset_import = [{}]", opsets.join(", "))?;
    writeln!(out, "}} {{")?;

    let initialized: HashSet<&str> = graph.initializer.iter().map(|t| t.name.as_str()).collect();
    let mut values: HashMap<&str, Value> = HashMap::new();
    let mut arguments = Vec::new();
    // An input that has an initializer is only a default value: emit a constant.
    for info in graph
        .input
        .iter()
        .filter(|i| !initialized.contains(i.name.as_str()))
    {
        let id = format!("%arg{}", arguments.len());
        let (r#type, dims) = declared[info.name.as_str()].clone();
        let mut attributes = format!("onnx.name = {}", quote(info.name.as_bytes()));
        if let Some(dims) = dims {
            attributes += &format!(", onnx.dim_params = {dims}");
        }
        arguments.push(format!("{id}: {type} {{{attributes}}}"));
        define(&mut values, &info.name, Value { id, r#type })?;
    }

    // The signature needs the result types, which are all declared up front.
    let results: Vec<String> = graph
        .output
        .iter()
        .map(|info| {
            let name = info.name.as_str();
            let r#type = match graph.initializer.iter().find(|t| t.name == name) {
                Some(tensor) => tensor_type(tensor)?,
                None => declared[name].0.clone(),
            };
            let mut attributes = format!("onnx.name = {}", quote(name.as_bytes()));
            if let Some(dims) = &declared[name].1 {
                attributes += &format!(", onnx.dim_params = {dims}");
            }
            Ok(format!("{type} {{{attributes}}}"))
        })
        .collect::<Result<_>>()?;
    writeln!(
        out,
        "  func.func @main_graph({}) -> ({}) {{",
        arguments.join(", "),
        results.join(", ")
    )?;

    let mut next = 0;
    let mut fresh = move || {
        next += 1;
        format!("%{}", next - 1)
    };

    for tensor in &graph.initializer {
        let id = fresh();
        let r#type = tensor_type(tensor)?;
        let name = quote(tensor.name.as_bytes());
        write!(
            out,
            "    {id} = \"onnx.Constant\"() {{onnx.output_names = [{name}], "
        )?;
        if is_weight(tensor) {
            write!(out, "weight = {name}")?;
        } else {
            write!(out, "value = ")?;
            write_tensor(out, tensor, directory)?;
        }
        writeln!(out, "}} : () -> {type}")?;
        define(&mut values, &tensor.name, Value { id, r#type })?;
    }

    let mut no_value = None;
    for (index, node) in graph.node.iter().enumerate() {
        report(index as f64 / graph.node.len() as f64);
        let label = format!("node {:?} ({})", node.name, node.op_type);
        ensure!(
            node.overload.is_empty(),
            "{label}: overloads are not supported"
        );

        let mut operands = Vec::new();
        for name in &node.input {
            let value = if name.is_empty() {
                if no_value.is_none() {
                    let id = fresh();
                    writeln!(out, "    {id} = \"onnx.NoValue\"() {{value}} : () -> none")?;
                    no_value = Some(Value {
                        id,
                        r#type: "none".into(),
                    });
                }
                no_value.clone().unwrap()
            } else {
                values
                    .get(name.as_str())
                    .cloned()
                    .with_context(|| format!("{label}: {name:?} is used before it is defined"))?
            };
            operands.push(value);
        }

        // A Constant node states its own type.
        let constant = (node.op_type == "Constant")
            .then(|| node.attribute.iter().find_map(|a| a.t.as_ref()))
            .flatten();
        let mut outputs = Vec::new();
        let mut dim_params = Vec::new();
        for name in &node.output {
            let id = fresh();
            let (r#type, dims) = match (name.is_empty(), declared.get(name.as_str())) {
                (true, _) => ("none".to_string(), None),
                (false, Some(found)) => found.clone(),
                (false, None) => match constant {
                    Some(tensor) => (tensor_type(tensor)?, None),
                    None => (UNKNOWN.to_string(), None),
                },
            };
            dim_params.push(dims.unwrap_or_else(|| "[]".into()));
            let value = Value { id, r#type };
            if !name.is_empty() {
                define(&mut values, name, value.clone())?;
            }
            outputs.push(value);
        }
        ensure!(!outputs.is_empty(), "{label}: has no outputs");

        let standard = matches!(node.domain.as_str(), "" | "ai.onnx");
        let operation = if standard {
            ensure!(
                is_identifier(&node.op_type),
                "{label}: invalid operator name"
            );
            format!("onnx.{}", node.op_type)
        } else {
            "onnx.Custom".to_string()
        };
        let ids = |list: &[Value]| {
            list.iter()
                .map(|v| v.id.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        };
        let types = |list: &[Value]| {
            list.iter()
                .map(|v| v.r#type.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        };
        write!(
            out,
            "    {} = \"{operation}\"({}) {{",
            ids(&outputs),
            ids(&operands)
        )?;

        let names: Vec<String> = node.output.iter().map(|n| quote(n.as_bytes())).collect();
        write!(out, "onnx.output_names = [{}]", names.join(", "))?;
        let mut used = HashSet::from(["onnx.output_names"]);
        if dim_params.iter().any(|d| d != "[]") {
            write!(
                out,
                ", onnx.output_dim_params = [{}]",
                dim_params.join(", ")
            )?;
            used.insert("onnx.output_dim_params");
        }
        if !node.name.is_empty() {
            write!(out, ", onnx_node_name = {}", quote(node.name.as_bytes()))?;
            used.insert("onnx_node_name");
        }
        if !standard {
            write!(
                out,
                ", domain_name = {}, function_name = {}",
                quote(node.domain.as_bytes()),
                quote(node.op_type.as_bytes())
            )?;
            used.extend(["domain_name", "function_name"]);
        }
        for attribute in &node.attribute {
            ensure!(
                used.insert(&attribute.name),
                "{label}: attribute {:?} appears twice or is reserved",
                attribute.name
            );
            if attribute.name == "value" && constant_value(node).is_some_and(is_weight) {
                let name = node.output.first().context("constant without an output")?;
                write!(out, ", weight = {}", quote(name.as_bytes()))?;
                continue;
            }
            write!(out, ", {} = ", key(&attribute.name))?;
            write_attribute(out, attribute, directory)
                .with_context(|| format!("{label}: attribute {:?}", attribute.name))?;
        }
        // The parentheses are required around zero or several result types.
        let result_types = match outputs.as_slice() {
            [one] => one.r#type.clone(),
            many => format!("({})", types(many)),
        };
        writeln!(out, "}} : ({}) -> {result_types}", types(&operands))?;
    }

    let returned: Vec<&Value> = graph
        .output
        .iter()
        .map(|o| {
            values
                .get(o.name.as_str())
                .ok_or_else(|| anyhow!("graph output {:?} is never produced", o.name))
        })
        .collect::<Result<_>>()?;
    let ids: Vec<&str> = returned.iter().map(|v| v.id.as_str()).collect();
    let types: Vec<&str> = returned.iter().map(|v| v.r#type.as_str()).collect();
    writeln!(
        out,
        "    \"onnx.Return\"({}) : ({}) -> ()",
        ids.join(", "),
        types.join(", ")
    )?;
    writeln!(out, "  }}\n}}")?;
    Ok(())
}

fn define<'a>(values: &mut HashMap<&'a str, Value>, name: &'a str, value: Value) -> Result<()> {
    ensure!(
        values.insert(name, value).is_none(),
        "value {name:?} is defined twice"
    );
    Ok(())
}

/// The MLIR type of a declared value, plus its symbolic dimension names as an
/// array attribute when it has any.
fn declared_type(info: &onnx::ValueInfo) -> Result<(String, Option<String>)> {
    let Some(r#type) = &info.r#type else {
        return Ok((UNKNOWN.to_string(), None));
    };
    let tensor = r#type
        .tensor_type
        .as_ref()
        .with_context(|| format!("{:?}: only tensor values are supported", info.name))?;
    let element = element_type(tensor.elem_type)?.0;
    let Some(shape) = &tensor.shape else {
        return Ok((format!("tensor<*x{element}>"), None));
    };
    let dims = shape.dim.iter().map(|d| d.dim_value.filter(|v| *v >= 0));
    let params: Vec<&str> = shape
        .dim
        .iter()
        .map(|d| d.dim_param.as_deref().unwrap_or_default())
        .collect();
    let names = params.iter().any(|p| !p.is_empty()).then(|| {
        let quoted: Vec<String> = params.iter().map(|p| quote(p.as_bytes())).collect();
        format!("[{}]", quoted.join(", "))
    });
    Ok((ranked(dims, element), names))
}

fn tensor_type(tensor: &onnx::Tensor) -> Result<String> {
    let element = element_type(tensor.data_type)?.0;
    Ok(ranked(tensor.dims.iter().map(|d| Some(*d)), element))
}

/// MLIR spelling and size in bytes of an ONNX element type.
pub(crate) fn element_type(data_type: i32) -> Result<(&'static str, usize)> {
    Ok(match data_type {
        1 => ("f32", 4),
        2 => ("ui8", 1),
        3 => ("i8", 1),
        4 => ("ui16", 2),
        5 => ("i16", 2),
        6 => ("i32", 4),
        7 => ("i64", 8),
        9 => ("i1", 1),
        10 => ("f16", 2),
        11 => ("f64", 8),
        12 => ("ui32", 4),
        13 => ("ui64", 8),
        16 => ("bf16", 2),
        other => bail!("ONNX element type {other} is not supported"),
    })
}

/// The tensor's elements as little-endian bytes, wherever the model keeps them.
fn tensor_bytes<'a>(tensor: &'a onnx::Tensor, directory: &Path) -> Result<Cow<'a, [u8]>> {
    let size = element_type(tensor.data_type)?.1;
    let bytes: Cow<[u8]> = if tensor.data_location == 1 {
        read_external(tensor, directory)?.into()
    } else if !tensor.raw_data.is_empty() {
        Cow::Borrowed(&tensor.raw_data)
    } else {
        typed_bytes(tensor, size).into()
    };
    let count = tensor.dims.iter().try_fold(1usize, |n, d| {
        usize::try_from(*d).ok().and_then(|d| n.checked_mul(d))
    });
    ensure!(
        count.and_then(|n| n.checked_mul(size)) == Some(bytes.len()),
        "tensor {:?}: {} bytes do not match shape {:?}",
        tensor.name,
        bytes.len(),
        tensor.dims
    );
    Ok(bytes)
}

/// Elements stored in the typed repeated fields instead of `raw_data`.
fn typed_bytes(tensor: &onnx::Tensor, size: usize) -> Vec<u8> {
    if !tensor.float_data.is_empty() {
        tensor
            .float_data
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect()
    } else if !tensor.int64_data.is_empty() {
        tensor
            .int64_data
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect()
    } else if !tensor.double_data.is_empty() {
        tensor
            .double_data
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect()
    } else if !tensor.uint64_data.is_empty() {
        // Also carries uint32.
        tensor
            .uint64_data
            .iter()
            .flat_map(|v| v.to_le_bytes().into_iter().take(size))
            .collect()
    } else {
        // Carries every type of 32 bits or less, one element per entry.
        tensor
            .int32_data
            .iter()
            .flat_map(|v| v.to_le_bytes().into_iter().take(size))
            .collect()
    }
}

fn read_external(tensor: &onnx::Tensor, directory: &Path) -> Result<Vec<u8>> {
    let entry = |key: &str| {
        let found = tensor.external_data.iter().find(|e| e.key == key);
        found.map(|e| e.value.as_str())
    };
    let location = entry("location").context("external data without a location")?;
    hub::check_path(location)?;
    let path = directory.join(location);
    let mut file = File::open(&path)
        .with_context(|| format!("external data {} is missing", path.display()))?;
    let offset: u64 = entry("offset").map_or(Ok(0), str::parse)?;
    file.seek(SeekFrom::Start(offset))?;
    let length: u64 = entry("length").map_or(Ok(u64::MAX), str::parse)?;
    let mut bytes = Vec::new();
    file.take(length).read_to_end(&mut bytes)?;
    Ok(bytes)
}

/// `dense<...> : tensor<...>`
fn write_tensor(out: &mut impl Write, tensor: &onnx::Tensor, directory: &Path) -> Result<()> {
    let r#type = tensor_type(tensor)?;
    let bytes = tensor_bytes(tensor, directory)?;
    let boolean = tensor.data_type == 9;
    mlir::write_dense(out, &r#type, &tensor.dims, &bytes, boolean)?;
    Ok(())
}

fn write_attribute(
    out: &mut impl Write,
    attribute: &onnx::Attribute,
    directory: &Path,
) -> Result<()> {
    ensure!(
        attribute.ref_attr_name.is_empty(),
        "attribute references are not supported"
    );
    let list = |items: Vec<String>| format!("[{}]", items.join(", "));
    let text = match attribute.r#type {
        attribute_type::FLOAT => format!("{} : f32", float(attribute.f)),
        attribute_type::INT => format!("{} : si64", attribute.i),
        attribute_type::STRING => quote(&attribute.s),
        attribute_type::TENSOR => {
            let tensor = attribute.t.as_ref().context("missing tensor")?;
            return write_tensor(out, tensor, directory);
        }
        attribute_type::FLOATS => list(
            attribute
                .floats
                .iter()
                .map(|f| format!("{} : f32", float(*f)))
                .collect(),
        ),
        attribute_type::INTS => list(attribute.ints.iter().map(i64::to_string).collect()),
        attribute_type::STRINGS => list(attribute.strings.iter().map(|s| quote(s)).collect()),
        // Includes subgraphs (If, Loop, Scan).
        other => bail!("attribute type {other} is not supported"),
    };
    out.write_all(text.as_bytes())?;
    Ok(())
}

#[cfg(test)]
mod tests;
