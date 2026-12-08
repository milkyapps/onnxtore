//! The compute shaders of the functions meant for the GPU (see [`wgpu`]).
//!
//! Each operation of such a function becomes one dispatch of a shader, and the
//! dispatches run one after another in a single submission, with the values
//! between them staying on the GPU. Every operation [`wgpu::supports`] accepts
//! has a shader, except `reshape`, `squeeze_dims` and `unsqueeze_dims`: their
//! dispatches only give the same data other dimensions, which the runtime
//! derives from their second operand. `slice`, `take` and `expand` share one
//! shader copying elements, which the runtime tells where from.
//!
//! A shader binds, in group 0, its operands as read-only storage buffers, those
//! of type `none` left out, then its result, then a uniform buffer describing the
//! shapes, as the runtime's `runtime_wgpu_run` sets them up. Shapes are only known when running, so the
//! runtime derives them by the rule of each dispatch, and declines the whole
//! function if one is beyond its shader.

use std::collections::HashMap;

use anyhow::{Context, Result, bail, ensure};

use crate::mlir::dialects::runtime;
use crate::mlir::dialects::wgpu;
use crate::mlir::parse::Op;

/// The runtime's rules for the shape of a result and the shader's uniforms:
/// `runtime::gpu::shape_rule`.
const MATRIX_PRODUCT: i64 = 0;
const ELEMENTWISE: i64 = 1;
const QUANTIZED_PRODUCT: i64 = 2;
const SOFTMAX_LINES: i64 = 3;
const PERMUTED: i64 = 4;
const RESHAPED: i64 = 5;
const MEAN_LINES: i64 = 6;
const SLICED: i64 = 7;
const TAKEN: i64 = 8;
const EXPANDED: i64 = 9;
const UNSQUEEZED: i64 = 10;
const SQUEEZED: i64 = 11;
const CONCATENATED: i64 = 12;

const MATMUL: &str = include_str!("runtime2wgsl/matmul.wgsl");
const QUANTIZED: &str = include_str!("runtime2wgsl/matmul_nbits.wgsl");
const SOFTMAX: &str = include_str!("runtime2wgsl/softmax.wgsl");
const MEAN: &str = include_str!("runtime2wgsl/mean.wgsl");
const TEMPLATE: &str = include_str!("runtime2wgsl/elementwise.wgsl");
const COPY: &str = include_str!("runtime2wgsl/copy.wgsl");
const CONCAT: &str = include_str!("runtime2wgsl/concat.wgsl");

/// The rows and columns of a matrix product one workgroup computes: 8x8
/// invocations, each doing four columns of a row.
const MATMUL_TILE: [i64; 2] = [8, 32];
/// The elements one workgroup of an element-wise shader computes.
const ELEMENTWISE_TILE: [i64; 2] = [1, 64];
/// The lines one workgroup of a softmax or a mean computes.
const LINE_TILE: [i64; 2] = [1, 64];

/// `1 - erf(z)`, with a relative error below 2e-7 (Numerical Recipes, `erfcc`).
const ERFC: &str = "
fn complementary_error(z: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.5 * abs(z));
    let poly = -1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418
        + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587
        + t * (-0.82215223 + t * 0.17087277))))))));
    let positive = t * exp(-z * z + poly);
    return select(2.0 - positive, positive, z >= 0.0);
}
";

/// `exp(x) - 1`, which subtracting loses for small `x`.
const EXPM1: &str = "
fn exp_minus_one(x: f32) -> f32 {
    if abs(x) < 0.1 {
        return x * (1.0 + x / 2.0 * (1.0 + x / 3.0 * (1.0 + x / 4.0 * (1.0 + x / 5.0))));
    }
    return exp(x) - 1.0;
}
";

/// How to run a function on the GPU.
#[derive(Debug, Default, PartialEq)]
pub struct Kernel {
    /// The WGSL of the distinct shaders, each with the entry point `main`.
    pub shaders: Vec<String>,
    /// How many arguments the function takes.
    pub arguments: usize,
    /// One for each operation, in order.
    dispatches: Vec<Dispatch>,
    /// The values returned.
    outputs: Vec<usize>,
}

/// A value is numbered: the arguments come first, then the result of each
/// dispatch.
#[derive(Debug, PartialEq)]
struct Dispatch {
    /// The shader it runs, if any.
    shader: Option<usize>,
    rule: i64,
    tile: [i64; 2],
    /// What the shape rule needs to know beyond the shapes.
    parameters: Vec<i64>,
    inputs: Vec<usize>,
}

impl Kernel {
    pub fn outputs(&self) -> usize {
        self.outputs.len()
    }

    /// The dispatches as `runtime_wgpu_run` reads them: their count; for each
    /// one its shader, shape rule, tile rows and columns, how many parameters
    /// the rule takes and which, how many values it reads and which; then how
    /// many values are returned and which.
    pub fn program(&self) -> Vec<i64> {
        // Counts of things held in memory.
        let number = |n: usize| n as i64;
        let mut program = vec![number(self.dispatches.len())];
        for dispatch in &self.dispatches {
            let [rows, columns] = dispatch.tile;
            // One past the shaders stands for none.
            let shader = dispatch.shader.unwrap_or(self.shaders.len());
            program.extend([number(shader), dispatch.rule, rows, columns]);
            program.push(number(dispatch.parameters.len()));
            program.extend(&dispatch.parameters);
            program.push(number(dispatch.inputs.len()));
            program.extend(dispatch.inputs.iter().map(|&v| number(v)));
        }
        program.push(number(self.outputs.len()));
        program.extend(self.outputs.iter().map(|&v| number(v)));
        program
    }
}

/// Makes the kernel of a function, given its operations one at a time.
#[derive(Debug, Default)]
pub struct Builder {
    kernel: Kernel,
    /// The number of each value, by name.
    values: HashMap<String, usize>,
}

impl Builder {
    /// For a function taking the values called `arguments`.
    pub fn new(arguments: &[&str]) -> Self {
        let values = arguments
            .iter()
            .enumerate()
            .map(|(number, name)| (name.to_string(), number))
            .collect();
        let kernel = Kernel {
            arguments: arguments.len(),
            ..Kernel::default()
        };
        Self { kernel, values }
    }

    /// Adds the next operation of the function. Fails if the GPU cannot run it.
    pub fn add(&mut self, op: &Op) -> Result<()> {
        let attribute = |name: &str| attribute(op, name).ok();
        ensure!(
            op.results.len() == 1
                && wgpu::supports(op.name, &op.operand_types, &op.result_types, attribute),
            "no shader computes {} of these types",
            op.name
        );
        // Operands left out are not bound.
        let operands: Vec<&str> = op
            .operands
            .iter()
            .zip(&op.operand_types)
            .filter(|(_, r#type)| **r#type != "none")
            .map(|(&name, _)| name)
            .collect();
        let (shader, rule, tile, parameters) = if op.name == runtime::MATMUL.name {
            let shader = Some(MATMUL.to_string());
            (shader, MATRIX_PRODUCT, MATMUL_TILE, Vec::new())
        } else if op.name == runtime::MATMUL_NBITS.name {
            let (shader, parameters) = quantized_product(op, operands.len())?;
            (Some(shader), QUANTIZED_PRODUCT, MATMUL_TILE, parameters)
        } else if op.name == runtime::SOFTMAX.name {
            let parameters = vec![softmax_axis(op)?];
            let shader = Some(SOFTMAX.to_string());
            (shader, SOFTMAX_LINES, LINE_TILE, parameters)
        } else if op.name == runtime::MEAN_DIM.name {
            let keepdims = i64::from(attribute("keepdims") == Some("1 : i64"));
            let shader = Some(MEAN.to_string());
            (shader, MEAN_LINES, LINE_TILE, vec![keepdims])
        } else if op.name == runtime::PERMUTE.name {
            let parameters = permute_order(op)?;
            let shader = Some(elementwise(op)?);
            (shader, PERMUTED, ELEMENTWISE_TILE, parameters)
        } else if op.name == runtime::RESHAPE.name {
            let allowzero = i64::from(attribute("allowzero") == Some("1 : i64"));
            (None, RESHAPED, [1, 1], vec![allowzero])
        } else if op.name == runtime::UNSQUEEZE.name {
            (None, UNSQUEEZED, [1, 1], Vec::new())
        } else if op.name == runtime::SQUEEZE.name {
            (None, SQUEEZED, [1, 1], Vec::new())
        } else if op.name == runtime::SLICE.name {
            // Which of the operands that may be left out are given.
            let given = |at: usize| i64::from(op.operand_types.get(at) != Some(&"none"));
            let shader = Some(COPY.to_string());
            (shader, SLICED, ELEMENTWISE_TILE, vec![given(3), given(4)])
        } else if op.name == runtime::TAKE.name {
            let parameters = vec![axis(op, 0)?];
            (Some(COPY.to_string()), TAKEN, ELEMENTWISE_TILE, parameters)
        } else if op.name == runtime::EXPAND.name {
            let shader = Some(COPY.to_string());
            (shader, EXPANDED, ELEMENTWISE_TILE, Vec::new())
        } else if op.name == runtime::CAT.name {
            let parameters = vec![axis(op, 0)?];
            let shader = Some(CONCAT.to_string());
            (shader, CONCATENATED, ELEMENTWISE_TILE, parameters)
        } else {
            let shader = Some(elementwise(op)?);
            (shader, ELEMENTWISE, ELEMENTWISE_TILE, Vec::new())
        };
        let inputs = operands
            .iter()
            .map(|name| self.value(name))
            .collect::<Result<_>>()?;
        let kernel = &mut self.kernel;
        let shader = shader.map(|shader| {
            let found = kernel.shaders.iter().position(|s| *s == shader);
            found.unwrap_or_else(|| {
                kernel.shaders.push(shader);
                kernel.shaders.len() - 1
            })
        });
        let number = kernel.arguments + kernel.dispatches.len();
        kernel.dispatches.push(Dispatch {
            shader,
            rule,
            tile,
            parameters,
            inputs,
        });
        ensure!(
            self.values
                .insert(op.results[0].to_string(), number)
                .is_none(),
            "{} is defined twice",
            op.results[0]
        );
        Ok(())
    }

    /// The kernel of a function that returns `returned`.
    pub fn finish(mut self, returned: &[&str]) -> Result<Kernel> {
        ensure!(!returned.is_empty(), "nothing is returned");
        for name in returned {
            let value = self.value(name)?;
            ensure!(
                value >= self.kernel.arguments,
                "{name} is returned without being computed"
            );
            self.kernel.outputs.push(value);
        }
        Ok(self.kernel)
    }

    fn value(&self, name: &str) -> Result<usize> {
        self.values
            .get(name)
            .copied()
            .with_context(|| format!("{name} is used before it is defined"))
    }
}

/// The value of an attribute of `op`.
fn attribute<'a>(op: &Op<'a>, name: &str) -> Result<&'a str> {
    op.attributes
        .iter()
        .find(|a| a.0 == name)
        .and_then(|a| a.1)
        .with_context(|| format!("missing attribute `{name}`"))
}

/// The order of a permute: the parameters of its shape rule.
fn permute_order(op: &Op) -> Result<Vec<i64>> {
    // `tensor<?x4xf32>` has as many dimensions as it has an `x`.
    let rank = op
        .operand_types
        .first()
        .map_or(0, |t| t.matches('x').count());
    let value = attribute(op, "perm")?;
    wgpu::permutation(value, rank)
        .and_then(|order| order.into_iter().map(|d| i64::try_from(d).ok()).collect())
        .with_context(|| format!("{value} does not order {rank} dimensions"))
}

/// The axis attribute of `op`, counted from the start of the dimensions of its
/// operand `operand`.
fn axis(op: &Op, operand: usize) -> Result<i64> {
    // `tensor<?x4xf32>` has as many dimensions as it has an `x`.
    let rank = op
        .operand_types
        .get(operand)
        .map_or(0, |t| t.matches('x').count());
    let value = attribute(op, "axis")?;
    wgpu::axis_from_start(value, rank)
        .and_then(|axis| i64::try_from(axis).ok())
        .with_context(|| format!("{value} is no axis of {rank} dimensions"))
}

/// The axis of a softmax, counted from the start: the parameter of its shape
/// rule.
fn softmax_axis(op: &Op) -> Result<i64> {
    // `tensor<?x4xf32>` has as many dimensions as it has an `x`.
    let rank = op
        .operand_types
        .first()
        .map_or(0, |t| t.matches('x').count());
    let value = attribute(op, "axis")?;
    wgpu::axis_from_start(value, rank)
        .and_then(|axis| i64::try_from(axis).ok())
        .with_context(|| format!("no axis {value} among {rank} dimensions"))
}

/// The shader of a product by quantized weights, which reads `operands` values,
/// and the parameters of its shape rule: K, N and the block size.
fn quantized_product(op: &Op, operands: usize) -> Result<(String, Vec<i64>)> {
    let parameters = ["K", "N", "block_size"]
        .iter()
        .map(|name| {
            let value = attribute(op, name)?;
            value
                .strip_suffix(" : i64")
                .and_then(|n| n.parse().ok())
                .filter(|n| *n >= 0)
                .with_context(|| format!("`{name}` cannot be {value}"))
        })
        .collect::<Result<_>>()?;
    let bind = |binding: usize, what: &str| format!("@group(0) @binding({binding}) var<{what};\n");
    let mut bindings = String::new();
    // The zero points are the last operand, when there are any.
    let zero_point = match operands {
        3 => "fn zero_point(column: vec4<u32>, block: u32) -> vec4<f32> {\n    \
              return vec4<f32>(8.0);\n}"
            .to_string(),
        4 => {
            bindings += &bind(3, "storage, read> zeros: array<u32>");
            ZERO_POINTS.trim().to_string()
        }
        other => bail!("{}: {other} operands", op.name),
    };
    bindings += &bind(operands, "storage, read_write> product: array<f32>");
    bindings += &bind(operands + 1, "uniform> shape: Shape");
    let shader = QUANTIZED
        .replace("//=bindings\n", &bindings)
        .replace("//=zero_point", &zero_point);
    Ok((shader, parameters))
}

/// The zero point of a block of four columns, packed two to a byte.
const ZERO_POINTS: &str = "
fn zero_point(column: vec4<u32>, block: u32) -> vec4<f32> {
    let byte = column * shape.zero_stride + vec4<u32>(block / 2u);
    let shift = (byte % vec4<u32>(4u)) * 8u + vec4<u32>((block % 2u) * 4u);
    let word = byte / vec4<u32>(4u);
    let words = vec4<u32>(zeros[word.x], zeros[word.y], zeros[word.z], zeros[word.w]);
    return vec4<f32>((words >> shift) & vec4<u32>(15u));
}
";

/// The shader of an element-wise operation.
fn elementwise(op: &Op) -> Result<String> {
    let attribute = |name: &str| attribute(op, name);
    let is = |def: &runtime::OpDef| def.name == op.name;
    let mut helpers = "";
    // Of `x`, and `y` if there are two operands.
    let expression: String = if is(&runtime::ADD) {
        "x + y".into()
    } else if is(&runtime::SUB) {
        "x - y".into()
    } else if is(&runtime::MUL) {
        "x * y".into()
    } else if is(&runtime::DIV) {
        "x / y".into()
    } else if is(&runtime::PERMUTE) {
        // Its shape rule steps through the operand in another order.
        "x".into()
    } else if is(&runtime::NEG) {
        "-x".into()
    } else if is(&runtime::RECIP) {
        "1.0 / x".into()
    } else if is(&runtime::SQRT) {
        "sqrt(x)".into()
    } else if is(&runtime::RELU) {
        "select(x, 0.0, x < 0.0)".into()
    } else if is(&runtime::SIGMOID) {
        "1.0 / (1.0 + exp(-x))".into()
    } else if is(&runtime::TANH) {
        "tanh(x)".into()
    } else if is(&runtime::ELU) {
        helpers = EXPM1;
        let alpha = float(attribute("alpha")?)?;
        // By its bits, to be exactly the same number.
        format!(
            "select(x, bitcast<f32>({}u) * exp_minus_one(x), x < 0.0)",
            alpha.to_bits()
        )
    } else if is(&runtime::GELU) {
        match attribute("approximate")? {
            "\"none\"" => {
                helpers = ERFC;
                "0.5 * x * complementary_error(-x * 0.70710678)".into()
            }
            "\"tanh\"" => "0.5 * x * (1.0 + tanh(0.79788456 * (x + 0.044715 * x * x * x)))".into(),
            other => bail!("unknown approximation {other}"),
        }
    } else {
        bail!("no shader computes {}", op.name)
    };

    let operands = op.operands.len();
    ensure!(
        (1..=2).contains(&operands),
        "{}: {operands} operands",
        op.name
    );
    let mut bindings = String::new();
    let mut loads = String::new();
    for (binding, (operand, value)) in [("a", "x"), ("b", "y")].iter().take(operands).enumerate() {
        bindings +=
            &format!("@group(0) @binding({binding}) var<storage, read> {operand}: array<f32>;\n");
        loads += &format!("let {value} = {operand}[at_{operand}];\n    ");
    }
    bindings += &format!(
        "@group(0) @binding({operands}) var<storage, read_write> computed: array<f32>;\n\
         @group(0) @binding({}) var<uniform> shape: Shape;\n",
        operands + 1
    );
    // Named first, so that a report of what runs can say which operation it is.
    let shader = TEMPLATE
        .replace("//=bindings\n", &bindings)
        .replace("//=helpers\n", helpers)
        .replace("//=body", &format!("{loads}computed[id.x] = {expression};"));
    Ok(format!("// {}\n{shader}", op.name))
}

/// Reads `1.0e-5 : f32`, or its bits as `0x... : f32`.
fn float(value: &str) -> Result<f32> {
    let number = value.strip_suffix(" : f32").context("expected an f32")?;
    let number = match number.strip_prefix("0x") {
        Some(bits) => f32::from_bits(u32::from_str_radix(bits, 16)?),
        None => number.parse()?,
    };
    ensure!(number.is_finite(), "{value} is not a finite number");
    Ok(number)
}

#[cfg(test)]
mod tests;
