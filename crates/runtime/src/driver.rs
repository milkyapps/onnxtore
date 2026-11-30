//! The command line of a compiled model: loads its weights, builds its inputs,
//! calls it, and saves what it returns.
//!
//! Every executable shares this code; what differs is the model description the
//! compiled module carries.

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

use clap::error::ErrorKind;
use clap::{Arg, ArgAction, Command, value_parser};

use crate::{Runtime, Tensor, dtype, element_size, gpu, linked, timings};

/// `onnxtore_model_run`
pub type Run = unsafe extern "C" fn(*mut Runtime, *const *mut Tensor, *mut *mut Tensor);

/// One input or output of a model.
#[derive(Debug, PartialEq)]
struct Port {
    name: String,
    element: String,
    /// `None` is dynamic.
    dims: Vec<Option<i64>>,
}

impl Port {
    fn describe(&self) -> String {
        let mut text: Vec<String> = self
            .dims
            .iter()
            .map(|d| d.map_or("?".into(), |d| d.to_string()))
            .collect();
        text.push(self.element.clone());
        format!("{}  {}", text.join("x"), self.name)
    }
}

#[derive(Debug, Default)]
struct Model {
    /// The files it fetches its weights from.
    weights: Vec<String>,
    inputs: Vec<Port>,
    outputs: Vec<Port>,
}

impl Model {
    /// Reads the tab-separated description embedded by the compiler.
    fn parse(info: &str) -> Result<Self, String> {
        let mut model = Self::default();
        for line in info.lines() {
            let fields: Vec<&str> = line.split('\t').collect();
            match fields.as_slice() {
                ["weights", file] => model.weights.push(file.to_string()),
                // For drivers that show progress.
                ["operations", _] => {}
                [kind @ ("input" | "output"), element, dims, name] => {
                    let port = Port {
                        name: name.to_string(),
                        element: element.to_string(),
                        dims: dims
                            .split(',')
                            .filter(|d| !d.is_empty())
                            .map(|d| d.parse().ok())
                            .collect(),
                    };
                    match *kind {
                        "input" => model.inputs.push(port),
                        _ => model.outputs.push(port),
                    }
                }
                _ => return Err(format!("bad model description line {line:?}")),
            }
        }
        Ok(model)
    }

    fn help(&self) -> String {
        let list = |title: &str, ports: &[Port]| {
            let lines: String = ports
                .iter()
                .map(|p| format!("\n  {}", p.describe()))
                .collect();
            format!("{title}:{lines}")
        };
        format!(
            "{}\n\n{}\n\nTensor files hold raw little-endian elements in row-major order.",
            list("Model inputs", &self.inputs),
            list("Model outputs", &self.outputs)
        )
    }
}

fn command(name: &str, model: &Model) -> Command {
    Command::new(name.to_string())
        .about(format!(
            "Runs the ONNX model `{name}`, compiled to native code"
        ))
        .after_help(model.help())
        .arg(
            Arg::new("input")
                .short('i')
                .long("input")
                .value_name("NAME=FILE")
                .action(ArgAction::Append)
                .help("Read an input from a file; inputs not given are all zeros"),
        )
        .arg(
            Arg::new("shape")
                .short('s')
                .long("shape")
                .value_name("NAME=DIMS")
                .action(ArgAction::Append)
                .help("Set the shape of an input, such as 1x16"),
        )
        .arg(
            Arg::new("dim")
                .short('d')
                .long("dim")
                .value_name("SIZE")
                .default_value("1")
                .value_parser(value_parser!(u32))
                .help("Size of the dynamic dimensions of inputs without --shape"),
        )
        .arg(
            Arg::new("weights")
                .short('w')
                .long("weights")
                .value_name("FILE")
                .value_parser(value_parser!(PathBuf))
                .help("Weights file [default: the one beside this executable]"),
        )
        .arg(
            Arg::new("output")
                .short('o')
                .long("output")
                .value_name("DIR")
                .value_parser(value_parser!(PathBuf))
                .help("Save each output as a file in this directory"),
        )
        .arg(
            Arg::new("timings")
                .long("timings")
                .action(ArgAction::SetTrue)
                .help("Time every operation and write an HTML report here"),
        )
        .arg(
            Arg::new("gpu-check")
                .long("gpu-check")
                .action(ArgAction::SetTrue)
                .help("Run a small shader on the GPU instead of the model"),
        )
}

/// `NAME=VALUE` pairs, each naming an input of the model.
fn assignments(values: Vec<&String>, model: &Model) -> Result<HashMap<String, String>, String> {
    let mut found = HashMap::new();
    for value in values {
        // Names may contain `=`; the value is after the last one.
        let (name, value) = value
            .rsplit_once('=')
            .ok_or_else(|| format!("expected NAME=VALUE, found {value:?}"))?;
        if !model.inputs.iter().any(|i| i.name == name) {
            return Err(format!("the model has no input {name:?}"));
        }
        if found.insert(name.to_string(), value.to_string()).is_some() {
            return Err(format!("{name:?} is given twice"));
        }
    }
    Ok(found)
}

/// The concrete shape of an input.
fn shape(port: &Port, given: Option<&String>, dynamic: i64) -> Result<Vec<i64>, String> {
    let Some(given) = given else {
        return Ok(port.dims.iter().map(|d| d.unwrap_or(dynamic)).collect());
    };
    let shape = given
        .split('x')
        .filter(|d| !d.is_empty())
        .map(|d| d.parse::<u32>().map(i64::from))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| format!("{}: bad shape {given:?}", port.name))?;
    let fits = shape.len() == port.dims.len()
        && port
            .dims
            .iter()
            .zip(&shape)
            .all(|(declared, d)| declared.is_none_or(|n| n == *d));
    match fits {
        true => Ok(shape),
        false => Err(format!("shape {given} does not fit {}", port.describe())),
    }
}

fn element_code(element: &str) -> Option<i32> {
    Some(match element {
        "f32" => dtype::F32,
        "ui8" => dtype::U8,
        "i8" => dtype::I8,
        "ui16" => dtype::U16,
        "i16" => dtype::I16,
        "i32" => dtype::I32,
        "i64" => dtype::I64,
        "i1" => dtype::BOOL,
        "f16" => dtype::F16,
        "f64" => dtype::F64,
        "ui32" => dtype::U32,
        "ui64" => dtype::U64,
        "bf16" => dtype::BF16,
        _ => return None,
    })
}

/// An input ready to become a tensor.
struct Value {
    dtype: i32,
    dims: Vec<i64>,
    data: Vec<u8>,
}

fn input(port: &Port, dims: Vec<i64>, file: Option<&String>) -> Result<Value, String> {
    let name = &port.name;
    let dtype =
        element_code(&port.element).ok_or_else(|| format!("{name}: unknown element type"))?;
    let bytes = dims
        .iter()
        .try_fold(element_size(dtype).unwrap_or(0), |n, d| {
            usize::try_from(*d).ok().and_then(|d| n.checked_mul(d))
        })
        .ok_or_else(|| format!("{name}: too large"))?;
    let data = match file {
        Some(file) => fs::read(file).map_err(|e| format!("{file}: {e}"))?,
        None => vec![0; bytes],
    };
    if data.len() != bytes {
        return Err(format!(
            "{name}: the shape needs {bytes} bytes, the file has {}",
            data.len()
        ));
    }
    Ok(Value { dtype, dims, data })
}

/// The command line of a program of one model, which its IR starts.
///
/// # Safety
///
/// `models` holds one entry, as [`linked::models`] reads it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn onnxtore_driver_single(models: *const linked::Entry) {
    let [model] = unsafe { linked::models(models) };
    main(&model)
}

fn main(linked: &linked::Model) {
    let model = Model::parse(linked.info).unwrap_or_else(|e| panic!("{e}"));
    let executable = std::env::current_exe().unwrap_or_default();
    // The name has dots, so only the platform's suffix is removed.
    let name = executable.file_name().map_or("model".into(), |s| {
        let name = s.to_string_lossy();
        name.trim_end_matches(std::env::consts::EXE_SUFFIX)
            .to_string()
    });
    let mut command = command(&name, &model);
    let matches = command.get_matches_mut();
    let mut fail = |kind, message: String| -> ! { command.error(kind, message).exit() };

    if matches.get_flag("gpu-check") {
        match gpu::check() {
            Ok(report) => println!("{report}"),
            Err(error) => fail(ErrorKind::Io, error),
        }
        return;
    }

    let strings = |id| {
        matches
            .get_many::<String>(id)
            .into_iter()
            .flatten()
            .collect()
    };
    let files = assignments(strings("input"), &model)
        .unwrap_or_else(|e| fail(ErrorKind::ValueValidation, e));
    let shapes = assignments(strings("shape"), &model)
        .unwrap_or_else(|e| fail(ErrorKind::ValueValidation, e));
    let dynamic = i64::from(*matches.get_one::<u32>("dim").unwrap_or(&1));
    let inputs: Vec<Value> = model
        .inputs
        .iter()
        .map(|port| {
            let dims = shape(port, shapes.get(&port.name), dynamic)?;
            input(port, dims, files.get(&port.name))
        })
        .collect::<Result<_, String>>()
        .unwrap_or_else(|e| fail(ErrorKind::ValueValidation, e));

    // Before the runtime, so as to be dropped, and write its report, after it.
    let _timings = matches
        .get_flag("timings")
        .then(|| timings::record(std::slice::from_ref(linked)));
    let mut runtime = Runtime::default();
    // The model asks for its weights by the original file name.
    let given = matches.get_one::<PathBuf>("weights");
    let is = |path: &PathBuf, file: &str| path.file_name().is_some_and(|n| n == file);
    if let Some(path) = given
        && !model.weights.is_empty()
        && !model.weights.iter().any(|file| is(path, file))
    {
        let names = model.weights.join(" or ");
        fail(
            ErrorKind::ValueValidation,
            format!("the weights file must be called {names}"),
        );
    }
    for file in &model.weights {
        let path = given
            .filter(|path| is(path, file))
            .cloned()
            .unwrap_or_else(|| executable.with_file_name(file));
        let count = runtime
            .load_weights(&path)
            .unwrap_or_else(|e| fail(ErrorKind::Io, e));
        eprintln!("loaded {count} weights from {}", path.display());
    }

    let rt = &raw mut runtime;
    let tensors: Vec<*mut Tensor> = inputs
        .iter()
        .map(|v| unsafe {
            crate::runtime_tensor_new(
                rt,
                v.dtype,
                v.dims.len() as i64,
                v.dims.as_ptr(),
                v.data.as_ptr(),
                v.data.len() as i64,
            )
        })
        .collect();
    let mut outputs = vec![std::ptr::null_mut(); model.outputs.len()];
    eprintln!("calling the model");
    // SAFETY: the inputs and outputs are those the model's description lists.
    let running = timings::run(linked.run as usize);
    unsafe { (linked.run)(rt, tensors.as_ptr(), outputs.as_mut_ptr()) };
    drop(running);

    let directory = matches.get_one::<PathBuf>("output");
    if let Some(directory) = directory {
        fs::create_dir_all(directory).unwrap_or_else(|e| fail(ErrorKind::Io, e.to_string()));
    }
    for (index, (port, tensor)) in model.outputs.iter().zip(&outputs).enumerate() {
        let tensor = *tensor;
        let result = unsafe { &*tensor };
        println!(
            "{}: {:?}, {} bytes",
            port.name,
            result.dims,
            result.data.len()
        );
        if let Some(directory) = directory {
            let safe: String = port
                .name
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                .collect();
            let path = directory.join(format!("{index}-{safe}.bin"));
            fs::write(&path, result.data.as_slice())
                .unwrap_or_else(|e| fail(ErrorKind::Io, e.to_string()));
        }
    }
    for tensor in tensors.into_iter().chain(outputs) {
        unsafe { crate::runtime_release(rt, tensor) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const INFO: &str = "weights\tm.safetensors\ninput\ti64\t?,2\tids\noutput\t?\t\ty\n";

    #[test]
    fn reads_the_description() {
        let model = Model::parse(INFO).unwrap();
        assert_eq!(model.weights, ["m.safetensors"]);
        let two = Model::parse(&format!("{INFO}weights\tn.safetensors\n")).unwrap();
        assert_eq!(two.weights, ["m.safetensors", "n.safetensors"]);
        assert_eq!(model.inputs[0].dims, [None, Some(2)]);
        assert_eq!(model.inputs[0].describe(), "?x2xi64  ids");
        assert!(model.outputs[0].dims.is_empty());
        assert!(Model::parse("nonsense").is_err());
        command("m", &model).debug_assert();
    }

    #[test]
    fn builds_inputs() {
        let model = Model::parse(INFO).unwrap();
        let port = &model.inputs[0];
        assert_eq!(shape(port, None, 3).unwrap(), [3, 2]);
        assert_eq!(shape(port, Some(&"5x2".into()), 3).unwrap(), [5, 2]);
        assert!(shape(port, Some(&"5x4".into()), 3).is_err());
        assert!(shape(port, Some(&"5".into()), 3).is_err());
        assert_eq!(input(port, vec![3, 2], None).unwrap().data, [0; 48]);
        let given = |text: &str| assignments(vec![&text.to_string()], &model);
        assert!(given("ids=1x2").is_ok());
        assert!(given("nope=1").is_err());
    }
}
