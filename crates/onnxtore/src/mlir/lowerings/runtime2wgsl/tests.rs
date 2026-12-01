use std::ffi::{CString, c_char};

use naga::valid::{Capabilities, ValidationFlags, Validator};
// The crate, which the dialect of the same name would otherwise hide.
use ::runtime::{Runtime, Tensor};

use super::*;
use crate::mlir::parse;

/// Every operation with a shader: its name, operands and attributes.
const OPERATIONS: &[(&str, usize, &str)] = &[
    ("matmul", 2, ""),
    ("add", 2, ""),
    ("sub", 2, ""),
    ("mul", 2, ""),
    ("div", 2, ""),
    ("neg", 1, ""),
    ("recip", 1, ""),
    ("sqrt", 1, ""),
    ("relu", 1, ""),
    ("sigmoid", 1, ""),
    ("tanh", 1, ""),
    ("elu", 1, " {alpha = 5.0e-1 : f32}"),
    ("gelu", 1, " {approximate = \"none\"}"),
    ("gelu", 1, " {approximate = \"tanh\"}"),
    ("softmax", 1, " {axis = -1 : i64}"),
];

/// Every shader there is for copies.
const COPIES: [&str; 2] = [COPY, CONCAT];

#[test]
fn the_copying_shaders_are_valid() {
    for shader in COPIES {
        validate(shader);
    }
}

/// The line of an operation on `tensor<?x?xf32>` values.
fn line(result: &str, name: &str, operands: &[&str], attributes: &str) -> String {
    let matrix = "tensor<?x?xf32>";
    format!(
        "{result} = \"runtime.{name}\"({}){attributes} : ({}) -> {matrix}",
        operands.join(", "),
        vec![matrix; operands.len()].join(", ")
    )
}

/// The kernel of a function taking `arguments`, running `lines` and returning
/// `returned`.
fn build(arguments: &[&str], lines: &[String], returned: &[&str]) -> Result<Kernel> {
    let mut builder = Builder::new(arguments);
    for line in lines {
        builder.add(&parse::op(line).unwrap())?;
    }
    builder.finish(returned)
}

fn validate(shader: &str) {
    let module = naga::front::wgsl::parse_str(shader)
        .unwrap_or_else(|e| panic!("{}\n{shader}", e.emit_to_string(shader)));
    // Nothing beyond what every GPU has.
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}\n{shader}", e.emit_to_string(shader)));
}

#[test]
fn every_supported_operation_has_a_valid_shader() {
    for &(name, operands, attributes) in OPERATIONS {
        let arguments = &["%a", "%b"][..operands];
        let kernel = build(
            arguments,
            &[line("%0", name, arguments, attributes)],
            &["%0"],
        )
        .unwrap();
        assert_eq!(kernel.shaders.len(), 1);
        validate(&kernel.shaders[0]);
    }
    // Nothing `supports` accepts is left out.
    for def in runtime::all() {
        let matrix = "tensor<2x2xf32>";
        if wgpu::supports(def.name, &[matrix, matrix], &[matrix], |_| None) {
            let short = def.name.trim_start_matches("runtime.");
            assert!(OPERATIONS.iter().any(|o| o.0 == short), "{short}");
        }
    }
}

#[test]
fn the_tiles_follow_from_the_workgroups() {
    for (shader, tile, columns) in [
        (MATMUL.to_string(), MATMUL_TILE, 4),
        (
            quantized_kernel(16, 8, true).shaders.remove(0),
            MATMUL_TILE,
            4,
        ),
        (SOFTMAX.to_string(), LINE_TILE, 1),
        (MEAN.to_string(), LINE_TILE, 1),
        (
            build(&["%a"], &[line("%0", "neg", &["%a"], "")], &["%0"])
                .unwrap()
                .shaders
                .remove(0),
            ELEMENTWISE_TILE,
            1,
        ),
    ] {
        let module = naga::front::wgsl::parse_str(&shader).unwrap();
        let [x, y, 1] = module.entry_points[0].workgroup_size else {
            panic!("expected a flat workgroup");
        };
        assert_eq!(tile, [i64::from(y), columns * i64::from(x)]);
    }
}

#[test]
fn numbers_the_values_and_shares_the_shaders() {
    let kernel = build(
        &["%a", "%b"],
        &[
            line("%0", "matmul", &["%a", "%b"], ""),
            line("%1", "relu", &["%0"], ""),
            line("%2", "matmul", &["%1", "%b"], ""),
            line("%3", "add", &["%2", "%0"], ""),
        ],
        &["%3", "%1"],
    )
    .unwrap();
    assert_eq!(kernel.shaders.len(), 3);
    assert_eq!((kernel.dispatches.len(), kernel.outputs()), (4, 2));
    #[rustfmt::skip]
    let expected = [
        4,
        // shader, rule, tile, inputs
        0, 0, 8, 32, 0, 2, 0, 1,
        1, 1, 1, 64, 0, 1, 2,
        0, 0, 8, 32, 0, 2, 3, 1,
        2, 1, 1, 64, 0, 2, 4, 2,
        // outputs
        2, 5, 3,
    ];
    assert_eq!(kernel.program(), expected);
}

#[test]
fn refuses_what_the_gpu_cannot_run() {
    let one = |text: &str| {
        let arguments = &["%a", "%b"];
        build(arguments, &[text.to_string()], &["%0"])
    };
    let norm = line("%0", "layer_norm", &["%a"], "");
    let vector = line("%0", "matmul", &["%a", "%b"], "").replace("?x?x", "?x");
    let half = line("%0", "add", &["%a", "%b"], "").replace("f32", "f16");
    let unknown = line("%0", "add", &["%a", "%c"], "");
    for (text, reason) in [
        (norm, "no shader"),
        (vector, "no shader"),
        (half, "no shader"),
        (unknown, "before it is defined"),
    ] {
        let error = format!("{:#}", one(&text).unwrap_err());
        assert!(error.contains(reason), "{reason}: {error}");
    }
    let relu = [line("%0", "relu", &["%a"], "")];
    assert!(build(&["%a"], &relu, &["%a"]).is_err());
    assert!(build(&["%a"], &relu, &[]).is_err());
}

/// The line of a product by quantized weights, `K` in blocks of `block`.
fn quantized_line(k: i64, n: i64, block: i64, zeros: bool) -> String {
    let zeros = if zeros { "tensor<?xui8>" } else { "none" };
    format!(
        "%0 = \"runtime.matmul_nbits\"(%a, %w, %s, %z, %b) \
         {{K = {k} : i64, N = {n} : i64, bits = 4 : i64, block_size = {block} : i64}} : \
         (tensor<?x?xf32>, tensor<?x?x?xui8>, tensor<?xf32>, {zeros}, none) -> tensor<?x?xf32>"
    )
}

/// The kernel of that product, a function of its five operands.
fn quantized_kernel(block: i64, n: i64, zeros: bool) -> Kernel {
    build(
        &["%a", "%w", "%s", "%z", "%b"],
        &[quantized_line(4 * block, n, block, zeros)],
        &["%0"],
    )
    .unwrap()
}

#[test]
fn products_by_quantized_weights_leave_out_what_is_absent() {
    for (zeros, inputs) in [(true, vec![0, 1, 2, 3]), (false, vec![0, 1, 2])] {
        let kernel = quantized_kernel(32, 24, zeros);
        validate(&kernel.shaders[0]);
        assert_eq!(kernel.arguments, 5);
        let [dispatch] = &kernel.dispatches[..] else {
            panic!("expected one dispatch");
        };
        assert_eq!(dispatch.rule, QUANTIZED_PRODUCT);
        assert_eq!(dispatch.parameters, [128, 24, 32]);
        assert_eq!(dispatch.inputs, inputs);
        assert_eq!(kernel.shaders[0].contains("zeros"), zeros);
    }
}

// ---- On the GPU, against the same operations on the CPU ----

/// A tensor of the runtime.
struct Value {
    dims: Vec<i64>,
    data: Vec<f32>,
}

fn upload(rt: &mut Runtime, value: &Value) -> *mut Tensor {
    let bytes: Vec<u8> = value.data.iter().flat_map(|v| v.to_le_bytes()).collect();
    unsafe {
        ::runtime::runtime_tensor_new(
            rt,
            ::runtime::dtype::F32,
            value.dims.len() as i64,
            value.dims.as_ptr(),
            bytes.as_ptr(),
            bytes.len() as i64,
        )
    }
}

/// Reads a tensor of the runtime and releases it.
fn take(rt: &mut Runtime, tensor: *mut Tensor) -> Value {
    unsafe {
        let mut dims = vec![0; ::runtime::runtime_tensor_rank(rt, tensor) as usize];
        ::runtime::runtime_tensor_dims(rt, tensor, dims.as_mut_ptr());
        let mut bytes = vec![0u8; 4 * dims.iter().product::<i64>() as usize];
        ::runtime::runtime_tensor_read(rt, tensor, bytes.as_mut_ptr(), bytes.len() as i64);
        ::runtime::runtime_release(rt, tensor);
        let (words, _) = bytes.as_chunks();
        let data = words.iter().map(|w| f32::from_le_bytes(*w)).collect();
        Value { dims, data }
    }
}

/// Runs `kernel` as compiled code does. `None` if the runtime declined.
fn on_the_gpu(rt: &mut Runtime, kernel: &Kernel, arguments: &[Value]) -> Option<Vec<Value>> {
    let inputs: Vec<*const Tensor> = arguments
        .iter()
        .map(|v| upload(rt, v).cast_const())
        .collect();
    run(rt, kernel, &inputs)
}

/// As [`on_the_gpu`], on tensors, which it releases.
fn run(rt: &mut Runtime, kernel: &Kernel, inputs: &[*const Tensor]) -> Option<Vec<Value>> {
    let shaders: Vec<CString> = kernel
        .shaders
        .iter()
        .map(|s| CString::new(s.as_str()).unwrap())
        .collect();
    let shaders: Vec<*const c_char> = shaders.iter().map(|s| s.as_ptr()).collect();
    let program = kernel.program();
    let mut outputs = vec![std::ptr::null_mut(); kernel.outputs()];
    let ran = unsafe {
        ::runtime::runtime_wgpu_run(
            rt,
            shaders.as_ptr(),
            shaders.len() as i64,
            program.as_ptr(),
            program.len() as i64,
            inputs.as_ptr(),
            inputs.len() as i64,
            outputs.as_mut_ptr(),
            outputs.len() as i64,
        )
    };
    for input in inputs.iter().filter(|input| !input.is_null()) {
        unsafe { ::runtime::runtime_release(rt, input.cast_mut()) };
    }
    (ran != 0).then(|| outputs.into_iter().map(|t| take(rt, t)).collect())
}

/// One operation on the CPU, as compiled code calls it.
fn on_the_cpu(rt: &mut Runtime, name: &str, attributes: &str, operands: &[&Value]) -> Value {
    let inputs: Vec<*mut Tensor> = operands.iter().map(|v| upload(rt, v)).collect();
    let x = inputs[0].cast_const();
    let y = inputs.get(1).map_or(std::ptr::null(), |y| y.cast_const());
    let result = unsafe {
        use ::runtime::*;
        match name {
            "matmul" => runtime_matmul(rt, x, y),
            "add" => runtime_add(rt, x, y),
            "sub" => runtime_sub(rt, x, y),
            "mul" => runtime_mul(rt, x, y),
            "div" => runtime_div(rt, x, y),
            "neg" => runtime_neg(rt, x),
            "recip" => runtime_recip(rt, x),
            "sqrt" => runtime_sqrt(rt, x),
            "relu" => runtime_relu(rt, x),
            "sigmoid" => runtime_sigmoid(rt, x),
            "tanh" => runtime_tanh(rt, x),
            "elu" => runtime_elu(rt, x, 0.5),
            "gelu" => runtime_gelu(rt, x, i32::from(attributes.contains("tanh"))),
            "softmax" => runtime_softmax(rt, x, -1),
            other => panic!("{other}"),
        }
    };
    for input in inputs {
        unsafe { ::runtime::runtime_release(rt, input) };
    }
    take(rt, result)
}

/// A pseudo-random generator, the same sequence for the same seed.
struct Random(u64);

impl Random {
    fn below(&mut self, limit: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize % limit
    }

    /// A tensor with values from `low` to `low + 2`.
    fn value(&mut self, dims: &[i64], low: f32) -> Value {
        let count = dims.iter().product::<i64>() as usize;
        let data = (0..count)
            .map(|_| low + self.below(20_000) as f32 / 10_000.0)
            .collect();
        Value {
            dims: dims.to_vec(),
            data,
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn each_operation_agrees_with_the_cpu() {
    let mut rt = Runtime::default();
    // From -8 to 8, densest around zero.
    let x: Vec<f32> = (-2000..=2000)
        .map(|i| {
            let t = i as f32 / 2000.0;
            8.0 * t * t * t
        })
        .collect();
    for &(name, operands, attributes) in &OPERATIONS[1..] {
        let make = || {
            // Away from zero where it is divided by, and from the negatives of
            // a square root.
            let data = match name {
                "recip" | "sqrt" => x.iter().map(|v| v.abs() + 0.01).collect(),
                _ => x.clone(),
            };
            let first = Value {
                dims: vec![1, x.len() as i64],
                data,
            };
            let second = Value {
                dims: first.dims.clone(),
                data: x.iter().rev().map(|v| v.abs() + 0.5).collect(),
            };
            let mut all = vec![first, second];
            all.truncate(operands);
            all
        };
        let arguments = &["%a", "%b"][..operands];
        let kernel = build(
            arguments,
            &[line("%0", name, arguments, attributes)],
            &["%0"],
        )
        .unwrap();
        let values = make();
        let expected = on_the_cpu(
            &mut rt,
            name,
            attributes,
            &values.iter().collect::<Vec<_>>(),
        );
        let result = on_the_gpu(&mut rt, &kernel, &values).unwrap().remove(0);
        assert_eq!(result.dims, expected.dims);
        for (index, (got, want)) in result.data.iter().zip(&expected.data).enumerate() {
            assert!(
                (got - want).abs() <= 1e-6 + 4e-6 * want.abs(),
                "{name}{attributes} of {}: {got}, not {want}",
                values[0].data[index]
            );
        }
    }
}

/// A random function and arguments for it, with what the CPU computes: the
/// operations broadcast, and the products are batched or not.
fn random_function(rt: &mut Runtime, seed: u64) -> (Kernel, Vec<Value>, Vec<Value>) {
    let mut random = Random(seed);
    let side = |random: &mut Random| [1, 2, 3, 5, 9, 33][random.below(6)];
    let dims: Vec<i64> = (0..2 + random.below(3))
        .map(|_| side(&mut random))
        .collect();
    let mut arguments = vec![random.value(&dims, -1.0)];
    // The values by name, as the CPU computes them.
    let mut values: Vec<(String, Value)> = vec![(
        "%a0".into(),
        Value {
            dims: arguments[0].dims.clone(),
            data: arguments[0].data.clone(),
        },
    )];
    let mut lines = Vec::new();
    for index in 0..8 {
        let &(name, operands, attributes) = &OPERATIONS[match random.below(3) {
            0 => 0,
            1 => 1 + random.below(4),
            _ => 5 + random.below(OPERATIONS.len() - 5),
        }];
        // A recent value that a product can take, having two dimensions or more.
        let matrices: Vec<usize> = (0..values.len())
            .filter(|&at| values[at].1.dims.len() >= 2)
            .collect();
        let recent = matrices[matrices.len() - 1 - random.below(matrices.len().min(3))];
        // What is divided by or rooted is a new argument, which is positive.
        let positive = matches!(name, "recip" | "sqrt");
        let shape = values[recent].1.dims.clone();
        let mut read = Vec::new();
        let mut fresh = |random: &mut Random, dims: &[i64], low| {
            let name = format!("%a{}", arguments.len());
            let value = random.value(dims, low);
            let copy = Value {
                dims: value.dims.clone(),
                data: value.data.clone(),
            };
            arguments.push(value);
            values.push((name, copy));
            values.len() - 1
        };
        if positive {
            read.push(fresh(&mut random, &shape, 0.5));
        } else {
            read.push(recent);
        }
        if name == "matmul" {
            let (inner, columns) = (shape[shape.len() - 1], side(&mut random));
            let mut right = vec![inner, columns];
            // A batch shared with the left, repeated along some dimensions.
            if random.below(2) == 0 {
                let batch = shape[..shape.len() - 2].to_vec();
                if random.below(3) != 0 {
                    right = [batch.clone(), right].concat();
                } else {
                    right = [vec![1; batch.len()], right].concat();
                }
            }
            read.push(fresh(&mut random, &right, -1.0));
        } else if operands == 2 {
            // Broadcast: leading dimensions dropped, and others of size one.
            let mut other: Vec<i64> = shape[random.below(shape.len())..].to_vec();
            for d in &mut other {
                if random.below(3) == 0 {
                    *d = 1;
                }
            }
            let low = if name == "div" { 0.5 } else { -1.0 };
            read.push(fresh(&mut random, &other, low));
            if name != "div" && random.below(2) == 0 {
                read.reverse();
            }
        }
        let operands: Vec<&Value> = read.iter().map(|&at| &values[at].1).collect();
        let mut result = on_the_cpu(rt, name, attributes, &operands);
        // Keeps sums of many products from growing without bound.
        if name == "matmul" {
            let largest = result.data.iter().fold(1f32, |m, v| m.max(v.abs()));
            if largest > 100.0 {
                result = on_the_cpu(rt, "tanh", "", &[&result]);
                let names: Vec<&str> = read.iter().map(|&at| values[at].0.as_str()).collect();
                lines.push(line(&format!("%m{index}"), name, &names, attributes));
                lines.push(line(
                    &format!("%{index}"),
                    "tanh",
                    &[&format!("%m{index}")],
                    "",
                ));
                values.push((format!("%{index}"), result));
                continue;
            }
        }
        let names: Vec<&str> = read.iter().map(|&at| values[at].0.as_str()).collect();
        let mut text = line(&format!("%{index}"), name, &names, attributes);
        // An axis is counted by the rank its type says.
        if name == "softmax" {
            text = text.replace("?x?x", &"?x".repeat(result.dims.len()));
        }
        lines.push(text);
        values.push((format!("%{index}"), result));
    }
    let names: Vec<String> = (0..arguments.len()).map(|i| format!("%a{i}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    // The last result and one from the middle.
    let computed: Vec<usize> = (0..values.len())
        .filter(|&at| !values[at].0.starts_with("%a"))
        .collect();
    let chosen = [computed[computed.len() - 1], computed[computed.len() / 2]];
    let returned: Vec<&str> = chosen.iter().map(|&at| values[at].0.as_str()).collect();
    let kernel = build(&names, &lines, &returned).unwrap();
    let expected = chosen
        .map(|at| Value {
            dims: values[at].1.dims.clone(),
            data: values[at].1.data.clone(),
        })
        .into_iter()
        .collect();
    (kernel, arguments, expected)
}

#[test]
#[ignore = "needs a GPU"]
fn random_functions_agree_with_the_cpu() {
    let mut rt = Runtime::default();
    let mut ran = 0;
    for seed in 0..300 {
        let (kernel, arguments, expected) = random_function(&mut rt, seed);
        let result = on_the_gpu(&mut rt, &kernel, &arguments)
            .unwrap_or_else(|| panic!("seed {seed}: declined"));
        for (result, expected) in result.iter().zip(&expected) {
            assert_eq!(result.dims, expected.dims, "seed {seed}");
            let largest = expected.data.iter().fold(1f32, |m, v| m.max(v.abs()));
            for (got, want) in result.data.iter().zip(&expected.data) {
                assert!(
                    (got - want).abs() <= 1e-4 * largest,
                    "seed {seed}: {got}, not {want}, among values up to {largest}"
                );
            }
        }
        ran += 1;
    }
    assert_eq!(ran, 300);
}

#[test]
#[ignore = "needs a GPU"]
fn softmax_agrees_with_the_cpu_along_every_axis() {
    let mut rt = Runtime::default();
    let mut random = Random(3);
    let tensor = "tensor<?x?x?xf32>";
    // Lines of one element, of a few, and more of them than a workgroup takes.
    for dims in [[2, 3, 5], [1, 70, 9], [3, 1, 200], [67, 4, 2]] {
        for axis in [0i64, 1, 2, -1] {
            let text = format!(
                "%0 = \"runtime.softmax\"(%a) {{axis = {axis} : i64}} : ({tensor}) -> {tensor}"
            );
            let kernel = build(&["%a"], &[text], &["%0"]).unwrap();
            let mut x = random.value(&dims, -1.0);
            // As a mask hides elements, and values whose exponentials overflow.
            for (index, v) in x.data.iter_mut().enumerate() {
                match index % 11 {
                    3 => *v = f32::NEG_INFINITY,
                    5 => *v = f32::MIN,
                    7 => *v += 200.0,
                    _ => {}
                }
            }
            let input = upload(&mut rt, &x);
            let expected = unsafe { ::runtime::runtime_softmax(&mut rt, input, axis) };
            unsafe { ::runtime::runtime_release(&mut rt, input) };
            let expected = take(&mut rt, expected);
            let result = on_the_gpu(&mut rt, &kernel, &[x]).unwrap().remove(0);
            assert_eq!(result.dims, expected.dims);
            for (index, (got, want)) in result.data.iter().zip(&expected.data).enumerate() {
                // A line with every element hidden has no softmax.
                let agree = want.is_nan() || (got - want).abs() <= 1e-6 + 2e-5 * want.abs();
                assert!(
                    agree,
                    "{dims:?} along {axis}: element {index} is {got}, not {want}"
                );
            }
        }
    }
}

/// The kernel of a function that permutes `%a`, reshapes that and `%a` itself
/// to what `%s` and `%t` hold, and goes on from the first.
fn reshaping_kernel(rank: usize, order: &str) -> Kernel {
    let ranked = |rank: usize| format!("tensor<{}f32>", "?x".repeat(rank));
    let from = ranked(rank);
    let permute = format!("%0 = \"runtime.permute\"(%a) {{perm = {order}}} : ({from}) -> {from}");
    let reshape = |result: &str, input: &str, shape: &str| {
        format!(
            "{result} = \"runtime.reshape\"({input}, {shape}) {{allowzero = 0 : i64}} : \
             ({from}, tensor<?xi64>) -> tensor<?x?xf32>"
        )
    };
    let lines = [
        permute,
        reshape("%1", "%0", "%s"),
        reshape("%2", "%a", "%t"),
        line("%3", "relu", &["%1"], ""),
    ];
    // A view of a result, one of an argument, and what reads a view.
    build(&["%a", "%s", "%t"], &lines, &["%3", "%1", "%2", "%0"]).unwrap()
}

#[test]
fn reshapes_run_no_shader() {
    let kernel = reshaping_kernel(3, "[0, 2, 1]");
    // The permute and the relu.
    assert_eq!(kernel.shaders.len(), 2);
    kernel.shaders.iter().for_each(|shader| validate(shader));
    #[rustfmt::skip]
    let expected = [
        4,
        // shader, rule, tile, parameters, inputs
        0, 4, 1, 64, 3, 0, 2, 1, 1, 0,
        2, 5, 1, 1, 1, 0, 2, 3, 1,
        2, 5, 1, 1, 1, 0, 2, 0, 2,
        1, 1, 1, 64, 0, 1, 4,
        // outputs
        4, 6, 4, 5, 3,
    ];
    assert_eq!(kernel.program(), expected);
}

#[test]
#[ignore = "needs a GPU"]
fn permutes_and_reshapes_agree_with_the_cpu() {
    let mut rt = Runtime::default();
    let mut random = Random(11);
    for case in 0..200 {
        let rank = 1 + random.below(5);
        let dims: Vec<i64> = (0..rank)
            .map(|_| [1, 2, 3, 5, 8][random.below(5)])
            .collect();
        let mut order: Vec<i64> = (0..rank as i64).collect();
        for at in (1..rank).rev() {
            order.swap(at, random.below(at + 1));
        }
        // Sometimes the order that reverses, spelled by leaving it out.
        if random.below(8) == 0 {
            order.clear();
        }
        let listed: Vec<String> = order.iter().map(i64::to_string).collect();
        let kernel = reshaping_kernel(rank, &format!("[{}]", listed.join(", ")));
        let elements: i64 = dims.iter().product();
        let x = random.value(&dims, -1.0);
        // The first dimension kept or inferred, and the rest as one.
        let first = |random: &mut Random, of: i64| match random.below(3) {
            0 => vec![-1, elements / of],
            1 => vec![of, -1],
            _ => vec![elements, 1],
        };
        let permuted_first = match order.first() {
            Some(&d) => dims[d as usize],
            None => dims[rank - 1],
        };
        let s = first(&mut random, permuted_first);
        let t = first(&mut random, dims[0]);

        let shape = |rt: &mut Runtime, values: &[i64]| {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            upload_bytes(rt, ::runtime::dtype::I64, &[2], &bytes).cast_const()
        };
        let a = upload(&mut rt, &x);
        let (s, t) = (shape(&mut rt, &s), shape(&mut rt, &t));
        let expected = unsafe {
            use ::runtime::*;
            let permuted = runtime_permute(&mut rt, a, order.as_ptr(), order.len() as i64);
            let reshaped = runtime_reshape(&mut rt, permuted, s, 0);
            let argument = runtime_reshape(&mut rt, a, t, 0);
            let relu = runtime_relu(&mut rt, reshaped);
            [relu, reshaped, argument, permuted].map(|t| take(&mut rt, t))
        };
        let what = format!("case {case}: {dims:?} ordered {order:?}");
        let results = run(&mut rt, &kernel, &[a.cast_const(), s, t])
            .unwrap_or_else(|| panic!("{what}: declined"));
        assert_eq!(results.len(), expected.len());
        for (output, (result, expected)) in results.iter().zip(&expected).enumerate() {
            assert_eq!(result.dims, expected.dims, "{what}, output {output}");
            // Data only moves, or goes through a relu.
            assert_eq!(result.data, expected.data, "{what}, output {output}");
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn means_agree_with_the_cpu() {
    let mut rt = Runtime::default();
    let mut random = Random(5);
    let tensor = "tensor<?x?x?xf32>";
    // Lines shorter and longer than a step, and more of them than a workgroup
    // takes.
    for dims in [[2, 3, 5], [1, 16, 1024], [3, 70, 17], [67, 4, 33]] {
        for (axis, keepdims) in [(0i64, 1i64), (1, 0), (2, 1), (-1, 1), (-1, 0)] {
            let result = if keepdims == 1 {
                tensor
            } else {
                "tensor<?x?xf32>"
            };
            let text = format!(
                "%0 = \"runtime.mean_dim\"(%a, %x) \
                 {{keepdims = {keepdims} : i64, noop_with_empty_axes = 0 : i64}} : \
                 ({tensor}, tensor<1xi64>) -> {result}"
            );
            let kernel = build(&["%a", "%x"], &[text], &["%0"]).unwrap();
            // Squares, as normalizations average, and values that cancel.
            for low in [0.5, -1.0] {
                let x = random.value(&dims, low);
                let a = upload(&mut rt, &x);
                let bytes = axis.to_le_bytes();
                let axes = upload_bytes(&mut rt, ::runtime::dtype::I64, &[1], &bytes);
                let expected =
                    unsafe { ::runtime::runtime_mean_dim(&mut rt, a, axes, keepdims, 0) };
                let expected = take(&mut rt, expected);
                let inputs = [a.cast_const(), axes.cast_const()];
                let result = run(&mut rt, &kernel, &inputs).unwrap().remove(0);
                let what = format!("{dims:?} along {axis}, keeping {keepdims}, from {low}");
                assert_eq!(result.dims, expected.dims, "{what}");
                for (got, want) in result.data.iter().zip(&expected.data) {
                    // The terms are within 2.5 of zero.
                    assert!((got - want).abs() <= 2e-6, "{what}: {got}, not {want}");
                }
            }
        }
    }
}

fn upload_bytes(rt: &mut Runtime, dtype: i32, dims: &[i64], bytes: &[u8]) -> *mut Tensor {
    unsafe {
        ::runtime::runtime_tensor_new(
            rt,
            dtype,
            dims.len() as i64,
            dims.as_ptr(),
            bytes.as_ptr(),
            bytes.len() as i64,
        )
    }
}

#[test]
#[ignore = "needs a GPU"]
fn products_by_quantized_weights_agree_with_the_cpu() {
    let mut rt = Runtime::default();
    let mut random = Random(7);
    for case in 0..120 {
        let block = [16, 32, 64, 128][random.below(4)];
        // Odd numbers of blocks leave half a byte of zero points over, and
        // some numbers of columns bytes that do not make whole words.
        let blocks = 1 + random.below(5) as i64;
        let k = block * blocks;
        let n = [1, 2, 3, 5, 31, 33, 70][random.below(7)];
        let rows = [1, 2, 7, 8, 9, 20][random.below(6)];
        let zeros = random.below(3) != 0;
        let kernel = build(
            &["%a", "%w", "%s", "%z", "%b"],
            &[quantized_line(k, n, block, zeros)],
            &["%0"],
        )
        .unwrap();

        let a = random.value(&[rows, k], -1.0);
        let mut byte = |_| random.below(256) as u8;
        let weights_dims = [n, blocks, block / 2];
        let weights: Vec<u8> = (0..n * blocks * block / 2).map(&mut byte).collect();
        let zero_dims = [n * ((blocks + 1) / 2)];
        let zero_points: Vec<u8> = (0..zero_dims[0]).map(&mut byte).collect();
        let scales: Vec<u8> = (0..n * blocks)
            .flat_map(|_| (0.001 + random.below(100) as f32 / 10_000.0).to_le_bytes())
            .collect();

        let a = upload(&mut rt, &a).cast_const();
        let weights = upload_bytes(&mut rt, ::runtime::dtype::U8, &weights_dims, &weights);
        let f32 = ::runtime::dtype::F32;
        let scales = upload_bytes(&mut rt, f32, &[n * blocks], &scales);
        let zero_points = if zeros {
            upload_bytes(&mut rt, ::runtime::dtype::U8, &zero_dims, &zero_points)
        } else {
            std::ptr::null_mut()
        };
        let operands = [a, weights, scales, zero_points, std::ptr::null()];

        let expected = unsafe {
            let [a, w, s, z, b] = operands;
            ::runtime::runtime_matmul_nbits(&mut rt, a, w, s, z, b, k, n, 4, block)
        };
        let expected = take(&mut rt, expected);
        let what = format!("case {case}: {rows} x {k} x {n}, blocks of {block}, {zeros}");
        let result = run(&mut rt, &kernel, &operands)
            .unwrap_or_else(|| panic!("{what}: declined"))
            .remove(0);
        assert_eq!(result.dims, expected.dims, "{what}");
        let largest = expected.data.iter().fold(1f32, |m, v| m.max(v.abs()));
        for (got, want) in result.data.iter().zip(&expected.data) {
            assert!(
                (got - want).abs() <= 1e-4 * largest,
                "{what}: {got}, not {want}, among values up to {largest}"
            );
        }
    }
}

/// An operation copying elements, with the tensors it reads, those of integers
/// given as their dimensions and values.
struct Copying {
    name: &'static str,
    input: Value,
    other: Option<Value>,
    /// The integer operands, `None` being one left out.
    integers: Vec<Option<(Vec<i64>, Vec<i64>)>>,
    attributes: String,
}

fn typed(dims: &[i64], element: &str) -> String {
    let shape: String = dims.iter().map(|d| format!("{d}x")).collect();
    format!("tensor<{shape}{element}>")
}

impl Copying {
    /// The line computing `result` from the arguments named, and the result
    /// being of `dims`.
    fn line(&self, names: &[String], result: &str, dims: &[i64]) -> String {
        let mut named = names.iter();
        let mut operands = vec![named.next().unwrap().clone()];
        let mut types = vec![typed(&self.input.dims, "f32")];
        if let Some(other) = &self.other {
            operands.push(named.next().unwrap().clone());
            types.push(typed(&other.dims, "f32"));
        }
        for integers in &self.integers {
            match integers {
                Some((dims, _)) => {
                    operands.push(named.next().unwrap().clone());
                    types.push(typed(dims, "i64"));
                }
                None => {
                    operands.push("%none".into());
                    types.push("none".into());
                }
            }
        }
        format!(
            "{result} = \"runtime.{}\"({}){} : ({}) -> {}",
            self.name,
            operands.join(", "),
            self.attributes,
            types.join(", "),
            typed(dims, "f32")
        )
    }

    fn upload(&self, rt: &mut Runtime) -> Vec<*const Tensor> {
        let mut found = vec![upload(rt, &self.input).cast_const()];
        found.extend(self.other.iter().map(|o| upload(rt, o).cast_const()));
        for (dims, values) in self.integers.iter().flatten() {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            found.push(upload_bytes(rt, ::runtime::dtype::I64, dims, &bytes));
        }
        found
    }

    fn on_the_cpu(&self, rt: &mut Runtime) -> Value {
        let uploaded = self.upload(rt);
        let mut at = uploaded.iter().copied();
        let x = at.next().unwrap();
        let y = self.other.as_ref().map(|_| at.next().unwrap());
        let integers: Vec<*const Tensor> = self
            .integers
            .iter()
            .map(|i| i.as_ref().map_or(std::ptr::null(), |_| at.next().unwrap()))
            .collect();
        let axis = self
            .attributes
            .split([' ', '}'])
            .filter_map(|w| w.parse().ok())
            .next();
        let result = unsafe {
            use ::runtime::*;
            match self.name {
                "slice" => {
                    let [starts, ends, axes, steps] = integers[..] else {
                        panic!("four operands")
                    };
                    runtime_slice(rt, x, starts, ends, axes, steps)
                }
                "take" => runtime_take(rt, x, integers[0], axis.unwrap()),
                "expand" => runtime_expand(rt, x, integers[0]),
                "unsqueeze_dims" => runtime_unsqueeze_dims(rt, x, integers[0]),
                "squeeze_dims" => runtime_squeeze_dims(rt, x, integers[0]),
                "cat" => runtime_cat(rt, [x, y.unwrap()].as_ptr(), 2, axis.unwrap()),
                other => panic!("{other}"),
            }
        };
        for input in uploaded {
            unsafe { ::runtime::runtime_release(rt, input.cast_mut()) };
        }
        take(rt, result)
    }
}

/// A random use of an operation copying elements.
fn copying(random: &mut Random, name: &'static str) -> Copying {
    let rank = 1 + random.below(4);
    let mut dims: Vec<i64> = (0..rank).map(|_| 1 + random.below(6) as i64).collect();
    let axis = random.below(rank);
    // An axis counted from the end, now and then.
    let spelled = |random: &mut Random, axis: usize, rank: usize| {
        axis as i64 - if random.below(3) == 0 { rank as i64 } else { 0 }
    };
    if name == "squeeze_dims" {
        dims[axis] = 1;
    }
    let input = random.value(&dims, -1.0);
    let vector = |values: Vec<i64>| Some((vec![values.len() as i64], values));
    let mut other = None;
    let mut attributes = String::new();
    let integers = match name {
        "slice" => {
            let axes: Vec<usize> = (0..rank).filter(|_| random.below(2) == 0).collect();
            let axes = if axes.is_empty() { vec![axis] } else { axes };
            let (mut starts, mut ends, mut steps) = (Vec::new(), Vec::new(), Vec::new());
            for &d in &axes {
                let size = dims[d];
                let start = random.below(size as usize) as i64;
                let step = [1, 1, 2, -1, -2][random.below(5)];
                // At least the element it starts at.
                let end = match step > 0 {
                    true => start + 1 + random.below(size as usize) as i64,
                    false if random.below(2) == 0 => -100,
                    false => start - 1 - size,
                };
                starts.push(start - if random.below(3) == 0 { size } else { 0 });
                ends.push(end);
                steps.push(step);
            }
            // Without axes, those taken are the first.
            let leading = axes.iter().copied().eq(0..axes.len()) && random.below(2) == 0;
            let axes: Vec<i64> = axes.iter().map(|&d| spelled(random, d, rank)).collect();
            let all = steps.iter().all(|&s| s == 1) && random.below(2) == 0;
            vec![
                vector(starts),
                vector(ends),
                if leading { None } else { vector(axes) },
                if all { None } else { vector(steps) },
            ]
        }
        "take" => {
            let size = dims[axis];
            let first = random.below(size as usize) as i64;
            let count = 1 + random.below((size - first) as usize) as i64;
            let back = if random.below(3) == 0 { size } else { 0 };
            attributes = format!(" {{axis = {} : i64}}", spelled(random, axis, rank));
            match random.below(4) {
                0 => vec![Some((Vec::new(), vec![first - back]))],
                _ => vec![vector((first..first + count).map(|i| i - back).collect())],
            }
        }
        "expand" => {
            let mut shape: Vec<i64> = (0..random.below(3))
                .map(|_| 1 + random.below(3) as i64)
                .collect();
            shape.extend(dims.iter().map(|&d| match d {
                1 => 1 + random.below(4) as i64,
                d if random.below(3) == 0 => d,
                _ => 1,
            }));
            vec![vector(shape)]
        }
        "unsqueeze_dims" => {
            let added = random.below(rank + 1);
            vec![vector(vec![spelled(random, added, rank + 1)])]
        }
        "squeeze_dims" => vec![vector(vec![spelled(random, axis, rank)])],
        "cat" => {
            let mut second = dims.clone();
            second[axis] = 1 + random.below(6) as i64;
            other = Some(random.value(&second, -1.0));
            attributes = format!(" {{axis = {} : i64}}", spelled(random, axis, rank));
            Vec::new()
        }
        other => panic!("{other}"),
    };
    Copying {
        name,
        input,
        other,
        integers,
        attributes,
    }
}

#[test]
#[ignore = "needs a GPU"]
fn copies_agree_with_the_cpu() {
    let mut rt = Runtime::default();
    let mut random = Random(11);
    let names = [
        "slice",
        "take",
        "expand",
        "unsqueeze_dims",
        "squeeze_dims",
        "cat",
    ];
    for name in names {
        for case in 0..150 {
            let copy = copying(&mut random, name);
            let expected = copy.on_the_cpu(&mut rt);
            let given =
                1 + usize::from(copy.other.is_some()) + copy.integers.iter().flatten().count();
            let arguments: Vec<String> = (0..given).map(|i| format!("%a{i}")).collect();
            let line = copy.line(&arguments, "%0", &expected.dims);
            // The copy, and its result read once more, from where it is.
            let again = format!(
                "%1 = \"runtime.neg\"(%0) : ({0}) -> {0}",
                typed(&expected.dims, "f32")
            );
            let named: Vec<&str> = arguments.iter().map(String::as_str).collect();
            let kernel = build(&named, &[line.clone(), again], &["%0", "%1"]).unwrap();
            let inputs = copy.upload(&mut rt);
            let mut found = run(&mut rt, &kernel, &inputs)
                .unwrap_or_else(|| panic!("{name} {case} declined: {line}"));
            let (negated, copied) = (found.remove(1), found.remove(0));
            let context = || format!("{name} {case}: {line}\n{:?}", copy.integers);
            assert_eq!(copied.dims, expected.dims, "{}", context());
            assert_eq!(copied.data, expected.data, "{}", context());
            let expected: Vec<f32> = expected.data.iter().map(|v| -v).collect();
            assert_eq!(negated.data, expected, "{}", context());
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn declines_a_take_of_indices_apart() {
    let mut rt = Runtime::default();
    let line = "%0 = \"runtime.take\"(%a, %i) {axis = 0 : i64} : (tensor<4xf32>, tensor<2xi64>) -> tensor<2xf32>";
    let kernel = build(&["%a", "%i"], &[line.to_string()], &["%0"]).unwrap();
    let copy = Copying {
        name: "take",
        input: Value {
            dims: vec![4],
            data: vec![1.0, 2.0, 3.0, 4.0],
        },
        other: None,
        integers: vec![Some((vec![2], vec![0, 2]))],
        attributes: String::new(),
    };
    let inputs = copy.upload(&mut rt);
    assert!(run(&mut rt, &kernel, &inputs).is_none());
}

#[test]
#[ignore = "needs a GPU"]
fn declines_a_function_whole() {
    let mut rt = Runtime::default();
    let mut random = Random(1);
    // The second operation's shapes do not broadcast.
    let kernel = build(
        &["%a", "%b"],
        &[
            line("%0", "relu", &["%a"], ""),
            line("%1", "add", &["%0", "%b"], ""),
        ],
        &["%1"],
    )
    .unwrap();
    let arguments = [random.value(&[2, 3], 0.0), random.value(&[2, 4], 0.0)];
    assert!(on_the_gpu(&mut rt, &kernel, &arguments).is_none());
}
