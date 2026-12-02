//! The C signatures of the `runtime` functions that compiled models call,
//! derived from the dialect so that the two cannot drift apart.

use anyhow::{Result, bail};

use crate::mlir::dialects::runtime::{Kind, OpDef, Operands};

/// A C type, as far as this ABI needs one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Type {
    Void,
    Ptr,
    I32,
    I64,
    F32,
}

impl Type {
    pub fn llvm(self) -> &'static str {
        match self {
            Type::Void => "void",
            Type::Ptr => "ptr",
            Type::I32 => "i32",
            Type::I64 => "i64",
            Type::F32 => "float",
        }
    }
}

#[derive(Debug, PartialEq)]
pub struct Function {
    pub name: String,
    pub parameters: Vec<Type>,
    pub returns: Type,
}

/// `runtime.add` is implemented by `runtime_add`.
pub fn symbol(def: &OpDef) -> String {
    format!("runtime_{}", def.name.trim_start_matches("runtime."))
}

fn function(name: &str, parameters: &[Type], returns: Type) -> Function {
    Function {
        name: name.to_string(),
        parameters: parameters.to_vec(),
        returns,
    }
}

pub fn retain() -> Function {
    function("runtime_retain", &[Type::Ptr, Type::Ptr], Type::Ptr)
}

pub fn release() -> Function {
    function("runtime_release", &[Type::Ptr, Type::Ptr], Type::Void)
}

/// A tensor copied from memory, as `tensor.from_elements` makes: the runtime,
/// dtype, rank, dims, data and bytes.
pub fn tensor_new() -> Function {
    use Type::{I32, I64, Ptr};
    let parameters = [Ptr, I32, I64, Ptr, Ptr, I64];
    function("runtime_tensor_new", &parameters, Ptr)
}

/// The host function `name`, which the program defines: the runtime, the
/// inputs and the outputs, as every compiled function takes them.
pub fn host(name: &str) -> Function {
    let name = format!("onnxtore_host_{name}");
    function(&name, &[Type::Ptr, Type::Ptr, Type::Ptr], Type::Void)
}

/// Calls a function the first time only, keeping its results: the runtime, the
/// function, the outputs and their count.
pub fn once() -> Function {
    use Type::{I64, Ptr};
    function("runtime_once", &[Ptr, Ptr, Ptr, I64], Type::Void)
}

/// Lets the next operation run in parts: the runtime and the grain.
pub fn split_next() -> Function {
    function("runtime_split_next", &[Type::Ptr, Type::I64], Type::Void)
}

/// Computes a function on the GPU, or returns 0: the runtime, then the shaders,
/// the program, the inputs and the outputs, each with its length.
pub fn run() -> Function {
    use Type::{I32, I64, Ptr};
    let parameters = [Ptr, Ptr, I64, Ptr, I64, Ptr, I64, Ptr, I64];
    function("runtime_wgpu_run", &parameters, I32)
}

/// The function behind an operation; `None` for `runtime.none`, which is just a
/// null pointer.
///
/// The parameters are the runtime, then the operands, then the attributes in
/// the order of the definition.
pub fn operation(def: &OpDef) -> Option<Function> {
    use Type::{F32, I32, I64, Ptr, Void};
    let name = symbol(def);
    let parameters: Vec<Type> = match def.name {
        "runtime.none" => return None,
        // runtime, dtype, rank, dims, data, bytes
        "runtime.constant" => vec![Ptr, I32, I64, Ptr, Ptr, I64],
        // runtime, file name, tensor name
        "runtime.weight" => vec![Ptr, Ptr, Ptr],
        // runtime, inputs, count, axis
        "runtime.cat" => vec![Ptr, Ptr, I64, I64],
        // runtime, input, sizes, axis, outputs, count
        "runtime.split" => return Some(function(&name, &[Ptr, Ptr, Ptr, I64, Ptr, I64], Void)),
        _ => {
            let operands = match def.operands {
                Operands::Fixed { required, optional } => required + optional,
                Operands::Variadic => 0,
            };
            let mut parameters = vec![Ptr; 1 + operands];
            for attribute in def.attributes {
                parameters.extend_from_slice(match attribute.kind {
                    Kind::Int => &[I64],
                    Kind::Float => &[F32],
                    // An enumeration code.
                    Kind::Str | Kind::Type => &[I32],
                    // Elements and length.
                    Kind::Ints => &[Ptr, I64],
                    // Element type, elements and length in bytes.
                    Kind::Dense => &[I32, Ptr, I64],
                });
            }
            parameters
        }
    };
    Some(function(&name, &parameters, Ptr))
}

/// The element type code shared with the runtime (the ONNX numbering).
pub fn dtype(element: &str) -> Result<i32> {
    Ok(match element {
        "f32" => 1,
        "ui8" => 2,
        "i8" => 3,
        "ui16" => 4,
        "i16" => 5,
        "i32" => 6,
        "i64" => 7,
        "i1" => 9,
        "f16" => 10,
        "f64" => 11,
        "ui32" => 12,
        "ui64" => 13,
        "bf16" => 16,
        other => bail!("unsupported element type {other}"),
    })
}

/// The code the runtime uses for the value of a string attribute.
pub fn code(attribute: &str, value: &str) -> Result<i32> {
    let values: &[&str] = match attribute {
        "approximate" => &["none", "tanh"],
        "mode" => &["constant", "reflect", "edge", "wrap"],
        "reduction" => &["none", "add", "mul", "max", "min"],
        _ => &[],
    };
    match values.iter().position(|v| *v == value) {
        Some(index) => Ok(i32::try_from(index)?),
        None => bail!("unsupported value {value:?} for `{attribute}`"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mlir::dialects::runtime;

    const RUNTIME: &str = include_str!("../../../../../runtime/src/lib.rs");

    /// The signature of an exported function, read from the runtime's source.
    fn exported(name: &str) -> Function {
        let start = format!("#[unsafe(no_mangle)]\npub unsafe extern \"C\" fn {name}(");
        let (_, rest) = RUNTIME
            .split_once(&start)
            .unwrap_or_else(|| panic!("runtime does not export {name}"));
        let (parameters, rest) = rest.split_once(')').unwrap();
        let (returns, _) = rest.split_once('{').unwrap();
        let kind = |text: &str| match text.trim() {
            "" => Type::Void,
            "i32" => Type::I32,
            "i64" => Type::I64,
            "f32" => Type::F32,
            pointer if pointer.starts_with('*') => Type::Ptr,
            other => panic!("{name}: unexpected type {other}"),
        };
        Function {
            name: name.to_string(),
            parameters: parameters
                .split(',')
                .filter_map(|p| p.split_once(':'))
                .map(|(_, r#type)| kind(r#type))
                .collect(),
            returns: kind(returns.trim().trim_start_matches("->")),
        }
    }

    #[test]
    fn matches_the_runtime() {
        let expected: Vec<Function> = runtime::all()
            .filter_map(operation)
            .chain([
                retain(),
                release(),
                tensor_new(),
                once(),
                split_next(),
                run(),
            ])
            .collect();
        for function in &expected {
            assert_eq!(&exported(&function.name), function);
        }
        // Everything else the runtime exports is for the host.
        let host = [
            "new",
            "load_weights",
            "destroy",
            "tensor_dtype",
            "tensor_rank",
            "tensor_dims",
            "tensor_read",
        ];
        let count = RUNTIME.matches("#[unsafe(no_mangle)]").count();
        assert_eq!(count, expected.len() + host.len());
    }
}
