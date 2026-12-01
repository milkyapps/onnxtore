//! The facts about elements hold of what is computed: random modules masking
//! scores and weighing them are run, and every claim is checked against what
//! they give.

use super::demand::Choices;
use super::*;
use crate::mlir::ast::Module;
use crate::mlir::opt::facts::{Fact, ORDINARY, analyze};
use std::collections::BTreeMap;

fn typed(dims: &[i64], element: &str) -> String {
    let shape: String = dims.iter().map(|d| format!("{d}x")).collect();
    format!("tensor<{shape}{element}>")
}

fn count(dims: &[i64]) -> usize {
    dims.iter().product::<i64>() as usize
}

/// A module being written, and the values it computes.
#[derive(Default)]
struct Program {
    lines: Vec<String>,
    /// Each value, its dimensions and the operation giving it.
    values: Vec<(String, Vec<i64>, &'static str)>,
    arguments: Vec<String>,
    inputs: Vec<Value>,
}

impl Program {
    fn name(&self) -> String {
        format!("%v{}", self.lines.len())
    }

    /// A constant of floats, given as their bits.
    fn floats(&mut self, dims: &[i64], values: &[f32]) -> String {
        let bytes: String = values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .map(|b| format!("{b:02X}"))
            .collect();
        self.constant(dims, "f32", &bytes)
    }

    fn integers(&mut self, dims: &[i64], values: &[i64]) -> String {
        let bytes: String = values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .map(|b| format!("{b:02X}"))
            .collect();
        self.constant(dims, "i64", &bytes)
    }

    fn constant(&mut self, dims: &[i64], element: &str, bytes: &str) -> String {
        let (name, r#type) = (self.name(), typed(dims, element));
        self.lines.push(format!(
            "{name} = \"runtime.constant\"() {{value = dense<\"0x{bytes}\"> : {type}}} : () -> {type}"
        ));
        name
    }

    /// An argument of floats from -4 to 4.
    fn argument(&mut self, choices: &mut Choices, dims: &[i64]) -> String {
        let data: Vec<f32> = (0..count(dims))
            .map(|_| choices.between(-400, 400) as f32 / 100.0)
            .collect();
        let name = format!("%a{}", self.inputs.len());
        self.arguments
            .push(format!("{name}: {}", typed(dims, "f32")));
        self.inputs.push(Tensor::from_f32(dims, &data));
        name
    }

    /// An operation on `operands`, each with its type, giving floats of `dims`.
    fn operation(
        &mut self,
        op: &'static str,
        operands: &[(&str, String)],
        attributes: &str,
        dims: Vec<i64>,
        element: &str,
    ) -> (String, Vec<i64>) {
        let name = self.name();
        let (values, types): (Vec<&str>, Vec<String>) = operands.iter().cloned().unzip();
        self.lines.push(format!(
            "{name} = \"runtime.{op}\"({}){attributes} : ({}) -> {}",
            values.join(", "),
            types.join(", "),
            typed(&dims, element)
        ));
        if element == "f32" {
            self.values.push((name.clone(), dims.clone(), op));
        }
        (name, dims)
    }

    fn text(&self) -> String {
        let any = "tensor<*xf32>";
        let returned: Vec<&str> = self.values.iter().map(|v| v.0.as_str()).collect();
        let casts: Vec<String> = self
            .values
            .iter()
            .enumerate()
            .map(|(i, (value, dims, _))| {
                let r#type = typed(dims, "f32");
                format!("%f{i} = \"runtime.cast\"({value}) {{dtype = f32}} : ({type}) -> {any}")
            })
            .collect();
        let results: Vec<String> = (0..returned.len()).map(|i| format!("%f{i}")).collect();
        let types = vec![any; returned.len()].join(", ");
        format!(
            "module {{\nfunc.func @main_graph({}) -> ({types}) attributes {{runtime.assume_finite}} {{\n\
             {}\n{}\n\"func.return\"({}) : ({types}) -> ()\n}}\n}}\n",
            self.arguments.join(", "),
            self.lines.join("\n"),
            casts.join("\n"),
            results.join(", ")
        )
    }
}

/// The value after an operation moving its elements, or leaving them where they
/// are under another type.
fn moved(
    choices: &mut Choices,
    program: &mut Program,
    value: String,
    dims: Vec<i64>,
) -> (String, Vec<i64>) {
    let rank = dims.len();
    let of = |value: &str, dims: &[i64]| (value.to_string(), typed(dims, "f32"));
    let whole = of(&value, &dims);
    let input = (value.as_str(), whole.1);
    match choices.below(9) {
        0 => {
            let d = choices.below(rank);
            let size = dims[d];
            let start = choices.between(0, size - 1);
            let end = choices.between(start + 1, size);
            // Forwards, or the same elements backwards.
            let (from, to, step) = match choices.one_in(3) {
                true => (end - 1, if start == 0 { -1000 } else { start - 1 }, -1),
                false => (start, end, 1),
            };
            let vectors = [from, to, d as i64, step].map(|v| program.integers(&[1], &[v]));
            let mut operands = vec![input];
            operands.extend(vectors.iter().map(|v| (v.as_str(), typed(&[1], "i64"))));
            let mut result = dims.clone();
            result[d] = end - start;
            program.operation("slice", &operands, "", result, "f32")
        }
        1 if rank > 1 => {
            let mut perm: Vec<usize> = (0..rank).collect();
            // Twice, so that some are not their own inverse.
            for _ in 0..2 {
                perm.swap(choices.below(rank), choices.below(rank));
            }
            let result = perm.iter().map(|&d| dims[d]).collect();
            let perm: Vec<String> = perm.iter().map(usize::to_string).collect();
            let attributes = format!(" {{perm = [{}]}}", perm.join(", "));
            program.operation("permute", &[input], &attributes, result, "f32")
        }
        2 => {
            let d = choices.below(rank);
            let size = dims[d];
            let many = choices.below(2) as i64;
            let shape: Vec<i64> = if many == 0 {
                vec![]
            } else {
                vec![choices.between(1, 3)]
            };
            let indices: Vec<i64> = (0..count(&shape))
                .map(|_| choices.between(-size, size - 1))
                .collect();
            let name = program.integers(&shape, &indices);
            let mut result = dims.clone();
            result.splice(d..=d, shape.clone());
            if result.is_empty() {
                return (value, dims);
            }
            let operands = [input, (name.as_str(), typed(&shape, "i64"))];
            let attributes = format!(" {{axis = {d} : i64}}");
            program.operation("take", &operands, &attributes, result, "f32")
        }
        3 if rank < 4 => {
            let d = choices.below(rank + 1);
            let axes = program.integers(&[1], &[d as i64]);
            let mut result = dims.clone();
            result.insert(d, 1);
            let operands = [input, (axes.as_str(), typed(&[1], "i64"))];
            program.operation("unsqueeze_dims", &operands, "", result, "f32")
        }
        4 if rank > 1 => {
            // Two dimensions merged, or one of one put in.
            let mut result = dims.clone();
            let d = choices.below(rank - 1);
            if choices.one_in(2) && rank < 4 {
                result.insert(d, 1);
            } else {
                let merged = result.remove(d + 1);
                result[d] *= merged;
            }
            let length = result.len() as i64;
            let shape = program.integers(&[length], &result);
            let operands = [input, (shape.as_str(), typed(&[length], "i64"))];
            program.operation(
                "reshape",
                &operands,
                " {allowzero = 0 : i64}",
                result,
                "f32",
            )
        }
        5 if rank < 4 => {
            let result = [&[2][..], &dims].concat();
            let length = result.len() as i64;
            let shape = program.integers(&[length], &result);
            let operands = [input, (shape.as_str(), typed(&[length], "i64"))];
            program.operation("expand", &operands, "", result, "f32")
        }
        6 => {
            let d = choices.below(rank);
            let mut result = dims.clone();
            result[d] *= 2;
            let attributes = format!(" {{axis = {d} : i64}}");
            program.operation("cat", &[input.clone(), input], &attributes, result, "f32")
        }
        _ => {
            let to = ["f64", "f16", "i64"][choices.below(3)];
            let attributes = format!(" {{dtype = {to}}}");
            let (cast, _) = program.operation("cast", &[input], &attributes, dims.clone(), to);
            let back = [(cast.as_str(), typed(&dims, to))];
            program.operation("cast", &back, " {dtype = f32}", dims, "f32")
        }
    }
}

/// A random module hiding some of the scores it weighs.
fn program(choices: &mut Choices) -> Program {
    let mut program = Program::default();
    // The mask: nothing added, the lowest, or something.
    let mut dims = vec![choices.between(2, 4), choices.between(2, 4)];
    let kinds = [
        0.0,
        0.0,
        0.0,
        f32::MIN,
        f32::MIN,
        f32::NEG_INFINITY,
        1.5,
        -2.0,
    ];
    let kind = |choices: &mut Choices| kinds[choices.below(kinds.len())];
    // Rows now and then alike, so that some facts are kept once.
    let mut elements: Vec<f32> = (0..count(&dims)).map(|_| kind(choices)).collect();
    if choices.one_in(4) {
        let row = elements[..dims[1] as usize].to_vec();
        elements = row.repeat(dims[0] as usize);
    }
    let mut value = program.floats(&dims, &elements);
    program
        .values
        .push((value.clone(), dims.clone(), "constant"));
    for _ in 0..choices.below(4) {
        (value, dims) = moved(choices, &mut program, value, dims);
    }
    while dims.len() < 2 {
        let axes = program.integers(&[1], &[0]);
        let operands = [
            (value.as_str(), typed(&dims, "f32")),
            (axes.as_str(), typed(&[1], "i64")),
        ];
        dims.insert(0, 1);
        (value, dims) = program.operation("unsqueeze_dims", &operands, "", dims, "f32");
    }
    let rank = dims.len();

    // The scores, a product, of the shape of the mask.
    let mut left = dims[..rank - 1].to_vec();
    left.push(3);
    let q = program.argument(choices, &left);
    let k = program.argument(choices, &[3, dims[rank - 1]]);
    let operands = [
        (q.as_str(), typed(&left, "f32")),
        (k.as_str(), typed(&[3, dims[rank - 1]], "f32")),
    ];
    let (scores, _) = program.operation("matmul", &operands, "", dims.clone(), "f32");
    let of = typed(&dims, "f32");
    let operands = [(scores.as_str(), of.clone()), (value.as_str(), of.clone())];
    let (sum, _) = program.operation("add", &operands, "", dims.clone(), "f32");
    let axis = match choices.one_in(3) {
        true => choices.below(rank),
        false => rank - 1,
    };
    let attributes = format!(" {{axis = {axis} : i64}}");
    let operands = [(sum.as_str(), of.clone())];
    let (weights, _) = program.operation("softmax", &operands, &attributes, dims.clone(), "f32");

    // What follows may be zero where the weights are, or where a constant is.
    let last = dims[rank - 1];
    let others: Vec<f32> = (0..last)
        .map(|_| [0.0, -0.0, 1.0, 2.5, f32::MIN][choices.below(5)])
        .collect();
    let others = program.floats(&[last], &others);
    for _ in 0..3 {
        let a = (weights.as_str(), of.clone());
        let b = match choices.below(3) {
            0 => (others.as_str(), typed(&[last], "f32")),
            1 => (value.as_str(), of.clone()),
            _ => (sum.as_str(), of.clone()),
        };
        let op = ["mul", "add", "sub"][choices.below(3)];
        let operands = match choices.one_in(2) {
            true => [a, b],
            false => [b, a],
        };
        // The result has the dimensions of the weights, which the other
        // operand broadcasts to.
        program.operation(op, &operands, "", dims.clone(), "f32");
    }
    let negated = [(weights.as_str(), of.clone())];
    program.operation("neg", &negated, "", dims.clone(), "f32");
    moved(choices, &mut program, weights, dims);
    program
}

#[test]
fn what_is_claimed_of_elements_holds_of_those_computed() {
    let mut choices = Choices(0x3C6E_F372_FE94_F82B);
    // For each operation, the elements claimed to be each of the facts.
    let mut claimed: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    let (mut ran, cases) = (0, 1500);
    for number in 0..cases {
        let program = program(&mut choices);
        let text = program.text();
        let inputs: Vec<&Value> = program.inputs.iter().collect();
        let found = run_in_process(&text, &inputs, program.values.len());
        let found: Vec<Vec<f32>> = found.iter().map(|v| v.to_f32().unwrap()).collect();
        // A module making no number, or an infinity of its own, is not what
        // the declaration is of.
        let broken = found.iter().zip(&program.values).any(|(data, value)| {
            let infinite = value.2 != "constant" && data.contains(&f32::INFINITY);
            infinite || data.iter().any(|v| v.is_nan())
        });
        if broken {
            continue;
        }
        ran += 1;
        let module = Module::parse(&text).unwrap();
        let facts = analyze(&module.function);
        for ((value, dims, op), data) in program.values.iter().zip(&found) {
            let Some(facts) = facts.get(value.as_str()) else {
                continue;
            };
            for (index, &element) in data.iter().enumerate() {
                let mut rest = index;
                let mut place = vec![0; dims.len()];
                for (d, &size) in dims.iter().enumerate().rev() {
                    place[d] = rest % size as usize;
                    rest /= size as usize;
                }
                let (name, holds) = match facts.get(&place) {
                    Fact::Zero => ("zero", element == 0.0),
                    Fact::Low => ("low", element <= f32::MIN * 0.999),
                    Fact::Ordinary => ("ordinary", f64::from(element).abs() < ORDINARY),
                    Fact::Unknown => continue,
                };
                assert!(
                    holds,
                    "case {number}: {value} at {place:?} is {element}, claimed {name}\n{text}"
                );
                *claimed.entry((op, name)).or_default() += 1;
            }
        }
    }
    assert!(ran >= cases / 2, "{ran} of {cases}");
    // Each claim is made often enough to be tried.
    for key in [
        ("softmax", "zero"),
        ("softmax", "ordinary"),
        ("add", "low"),
        ("mul", "zero"),
        ("slice", "low"),
        ("permute", "low"),
        ("take", "low"),
        ("reshape", "low"),
        ("expand", "low"),
        ("cast", "low"),
        ("unsqueeze_dims", "zero"),
    ] {
        let times = claimed.get(&key).copied().unwrap_or(0);
        assert!(times >= 100, "{key:?}: {times}\n{claimed:?}");
    }
}
