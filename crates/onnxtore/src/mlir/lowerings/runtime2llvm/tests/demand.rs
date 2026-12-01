//! The rules of demanded elements ask for enough: changing the elements a rule
//! says an operation does not read, and running it again, changes none of those
//! needed of its results. And narrowing a module by what is taken of its
//! results changes none of what is taken.

use super::*;
use crate::mlir::ast::Module;
use crate::mlir::opt::demand::{Along, Demand, operands};
use crate::mlir::opt::infer::Infer;
use crate::mlir::opt::narrow::Narrow;
use crate::mlir::opt::{OptContext, Pass};
use std::collections::{BTreeMap, HashMap};

/// A reproducible source of choices.
pub(super) struct Choices(pub(super) u64);

impl Choices {
    pub(super) fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % limit as u64) as usize
    }

    /// From `low` to `high`, both included.
    pub(super) fn between(&mut self, low: i64, high: i64) -> i64 {
        low + self.below((high - low + 1) as usize) as i64
    }

    pub(super) fn one_in(&mut self, count: usize) -> bool {
        self.below(count) == 0
    }

    /// Up to three dimensions of up to four.
    fn shape(&mut self) -> Vec<i64> {
        (0..self.below(4)).map(|_| self.between(1, 4)).collect()
    }

    /// A value unlike its neighbours, to be told apart.
    pub(super) fn float(&mut self) -> f32 {
        self.between(-2000, 2000) as f32 / 256.0
    }
}

fn count(dims: &[i64]) -> usize {
    dims.iter().product::<i64>() as usize
}

/// What an input holds, and so what it may be changed to.
enum Holds {
    Floats(Vec<f32>),
    /// Floats the module makes booleans of.
    Flags(Vec<f32>),
    /// Floats from 0 to 255 the module makes bytes of.
    Bytes(Vec<f32>),
    /// Integers, each of which may be changed to one from the low to the high
    /// bound beside it.
    Integers(Vec<(i64, i64, i64)>),
}

struct Input {
    dims: Vec<i64>,
    holds: Holds,
}

impl Input {
    fn floats(choices: &mut Choices, dims: Vec<i64>) -> Self {
        let data = (0..count(&dims)).map(|_| choices.float()).collect();
        Self {
            dims,
            holds: Holds::Floats(data),
        }
    }

    fn flags(choices: &mut Choices, dims: Vec<i64>) -> Self {
        let data = (0..count(&dims)).map(|_| choices.below(2) as f32).collect();
        Self {
            dims,
            holds: Holds::Flags(data),
        }
    }

    fn bytes(choices: &mut Choices, dims: Vec<i64>) -> Self {
        let data = (0..count(&dims))
            .map(|_| choices.below(256) as f32)
            .collect();
        Self {
            dims,
            holds: Holds::Bytes(data),
        }
    }

    /// A vector of integers a shape follows from, which every rule is to need.
    fn fixed(values: Vec<i64>) -> Self {
        Self {
            dims: vec![values.len() as i64],
            holds: Holds::Integers(values.into_iter().map(|v| (v, v, v)).collect()),
        }
    }

    fn element(&self) -> &'static str {
        match self.holds {
            Holds::Floats(_) => "f32",
            Holds::Flags(_) => "i1",
            Holds::Bytes(_) => "ui8",
            Holds::Integers(_) => "i64",
        }
    }

    fn tensor(&self) -> Value {
        match &self.holds {
            Holds::Floats(data) | Holds::Flags(data) | Holds::Bytes(data) => {
                Tensor::from_f32(&self.dims, data)
            }
            Holds::Integers(data) => {
                let values: Vec<i64> = data.iter().map(|d| d.0).collect();
                Tensor::from_i64(&self.dims, &values)
            }
        }
    }

    /// A copy with the elements `demand` leaves out changed, and how many were.
    fn changed(&self, choices: &mut Choices, demand: &Demand) -> (Self, usize) {
        let mut changed = 0;
        let mut unread = |place: usize| {
            let unread = !within(demand, &self.dims, place);
            changed += usize::from(unread);
            unread
        };
        let holds = match &self.holds {
            Holds::Floats(data) => Holds::Floats(
                data.iter()
                    .enumerate()
                    .map(|(i, &v)| {
                        if unread(i) {
                            v + 17.5 + choices.float().abs()
                        } else {
                            v
                        }
                    })
                    .collect(),
            ),
            Holds::Flags(data) => Holds::Flags(
                data.iter()
                    .enumerate()
                    .map(|(i, &v)| if unread(i) { 1.0 - v } else { v })
                    .collect(),
            ),
            Holds::Bytes(data) => Holds::Bytes(
                data.iter()
                    .enumerate()
                    .map(|(i, &v)| match unread(i) {
                        true => (v + 1.0 + choices.below(255) as f32) % 256.0,
                        false => v,
                    })
                    .collect(),
            ),
            Holds::Integers(data) => Holds::Integers(
                data.iter()
                    .enumerate()
                    .map(|(i, &(v, low, high))| match unread(i) {
                        true => (choices.between(low, high), low, high),
                        false => (v, low, high),
                    })
                    .collect(),
            ),
        };
        let dims = self.dims.clone();
        (Self { dims, holds }, changed)
    }
}

/// Whether the element at `place`, counted in order, is one `demand` names.
pub(super) fn within(demand: &Demand, dims: &[i64], mut place: usize) -> bool {
    let sets = match demand {
        Demand::Nothing => return false,
        Demand::All => return true,
        Demand::Box(sets) => sets,
    };
    assert_eq!(sets.len(), dims.len(), "a box of another rank");
    sets.iter().zip(dims).rev().all(|(set, &size)| {
        let index = (place % size as usize) as i64;
        place /= size as usize;
        match set {
            Along::All => true,
            Along::These(these) => these.contains(&index),
        }
    })
}

/// An operation on some inputs.
struct Case {
    name: &'static str,
    inputs: Vec<Input>,
    /// Whether each operand is an input, in order, or omitted.
    given: Vec<bool>,
    attributes: String,
    results: usize,
}

impl Case {
    fn new(name: &'static str, inputs: Vec<Input>) -> Self {
        Self {
            name,
            given: vec![true; inputs.len()],
            inputs,
            attributes: String::new(),
            results: 1,
        }
    }

    fn with(mut self, attributes: impl Into<String>) -> Self {
        self.attributes = format!(" {{{}}}", attributes.into());
        self
    }

    /// The line of the operation, its operands and results of `types`.
    fn line(&self, operand_types: &[String], result_types: &[String]) -> String {
        let mut inputs = 0..;
        let operands: Vec<String> = self
            .given
            .iter()
            .map(|&given| match given {
                true => format!("%x{}", inputs.next().unwrap()),
                false => "%none".into(),
            })
            .collect();
        let results: Vec<String> = (0..self.results).map(|r| format!("%r{r}")).collect();
        let result_list = match result_types {
            [one] => one.clone(),
            several => format!("({})", several.join(", ")),
        };
        format!(
            "{} = \"runtime.{}\"({}){} : ({}) -> {result_list}",
            results.join(", "),
            self.name,
            operands.join(", "),
            self.attributes,
            operand_types.join(", "),
        )
    }

    /// The operand types as the module spells them, `dims` saying each
    /// dimension.
    fn operand_types(&self, mut dims: impl FnMut(i64) -> String) -> Vec<String> {
        let mut inputs = self.inputs.iter();
        self.given
            .iter()
            .map(|&given| match given {
                true => {
                    let input = inputs.next().unwrap();
                    let shape: String = input.dims.iter().map(|&d| dims(d)).collect();
                    format!("tensor<{shape}{}>", input.element())
                }
                false => "none".into(),
            })
            .collect()
    }

    /// A module computing the operation, returning its results as floats.
    fn module(&self) -> String {
        let any = "tensor<*xf32>";
        let arguments: Vec<String> = (0..self.inputs.len())
            .map(|i| format!("%a{i}: {any}"))
            .collect();
        let mut body = "%none = \"runtime.none\"() : () -> none\n".to_string();
        for (i, input) in self.inputs.iter().enumerate() {
            body += &match input.holds {
                Holds::Flags(_) => {
                    format!("%x{i} = \"runtime.cast\"(%a{i}) {{dtype = i1}} : ({any}) -> {any}\n")
                }
                _ => format!(
                    "%x{i} = \"runtime.cast\"(%a{i}) {{dtype = {}}} : ({any}) -> {any}\n",
                    input.element()
                ),
            };
        }
        let operand_types = self.operand_types(|_| "?x".into());
        body += &self.line(&operand_types, &vec![any.to_string(); self.results]);
        body += "\n";
        for r in 0..self.results {
            body +=
                &format!("%f{r} = \"runtime.cast\"(%r{r}) {{dtype = f32}} : ({any}) -> {any}\n");
        }
        let returned: Vec<String> = (0..self.results).map(|r| format!("%f{r}")).collect();
        let types = vec![any; self.results].join(", ");
        format!(
            "module {{\nfunc.func @main_graph({}) -> ({types}) {{\n{body}\
             \"func.return\"({}) : ({types}) -> ()\n}}\n}}\n",
            arguments.join(", "),
            returned.join(", ")
        )
    }

    fn run(&self, inputs: &[Input]) -> Vec<Value> {
        let tensors: Vec<Value> = inputs.iter().map(Input::tensor).collect();
        let tensors: Vec<&Value> = tensors.iter().collect();
        run_in_process(&self.module(), &tensors, self.results)
    }
}

const UNARY: [&str; 11] = [
    "neg", "recip", "sqrt", "log", "sin", "cos", "relu", "sigmoid", "tanh", "elu", "gelu",
];
const BINARY: [&str; 10] = [
    "add",
    "sub",
    "mul",
    "div",
    "powf",
    "max_pair",
    "equal",
    "lower",
    "lower_equal",
    "bool_and",
];
const OTHERS: [&str; 15] = [
    "cast",
    "select",
    "clamp",
    "shape",
    "full",
    "permute",
    "reshape",
    "squeeze_dims",
    "unsqueeze_dims",
    "expand",
    "slice",
    "take",
    "cat",
    "split",
    "update_slice",
];
const PRODUCTS: [&str; 7] = [
    "matmul",
    "matmul_nbits",
    "softmax",
    "argmin",
    "mean_dim",
    "sum_dim",
    "gather_block_quantized",
];

/// `shape` with some of its sizes one, to broadcast along them, and perhaps
/// without some of the first.
fn broadcasting(choices: &mut Choices, shape: &[i64]) -> Vec<i64> {
    let from = if choices.one_in(3) {
        choices.below(shape.len() + 1)
    } else {
        0
    };
    shape[from..]
        .iter()
        .map(|&d| if choices.one_in(4) { 1 } else { d })
        .collect()
}

/// A random shape holding the elements of `shape`: its prime factors, grouped
/// anew.
fn regrouped(choices: &mut Choices, shape: &[i64]) -> Vec<i64> {
    let mut factors = Vec::new();
    for &size in shape {
        let (mut left, mut prime) = (size, 2);
        while left > 1 {
            if left % prime == 0 {
                factors.push(prime);
                left /= prime;
            } else {
                prime += 1;
            }
        }
        // Keeping some of the sizes as they are.
        if choices.one_in(2) {
            factors.push(0);
        }
    }
    let mut found = Vec::new();
    let mut size = 1;
    for factor in factors {
        if factor == 0 || choices.one_in(3) {
            found.push(size);
            size = 1;
        }
        size *= factor.max(1);
    }
    if size > 1 || choices.one_in(4) {
        found.push(size);
    }
    if count(&found) != count(shape) {
        found = vec![count(shape) as i64];
    }
    found
}

/// A random use of the operation `name`.
fn case(choices: &mut Choices, name: &'static str) -> Case {
    let mut shape = choices.shape();
    // Operations along an axis need one.
    let along = [
        "take", "cat", "split", "slice", "softmax", "argmin", "mean_dim", "sum_dim",
    ];
    if shape.is_empty() && along.contains(&name) {
        shape = vec![choices.between(1, 4)];
    }
    let rank = shape.len();
    let axis = |choices: &mut Choices| choices.below(rank.max(1)) as i64;
    // An axis, perhaps counted from the end.
    let spelled = |choices: &mut Choices, axis: i64| {
        if choices.one_in(3) {
            axis - rank as i64
        } else {
            axis
        }
    };
    if UNARY.contains(&name) {
        let case = Case::new(name, vec![Input::floats(choices, shape)]);
        return match name {
            "elu" => case.with("alpha = 1.0 : f32"),
            "gelu" => case.with("approximate = \"none\""),
            _ => case,
        };
    }
    if BINARY.contains(&name) {
        let mut shapes = [broadcasting(choices, &shape), shape];
        if choices.one_in(2) {
            shapes.swap(0, 1);
        }
        let inputs = shapes.map(|shape| match name {
            "bool_and" => Input::flags(choices, shape),
            _ => Input::floats(choices, shape),
        });
        return Case::new(name, inputs.into());
    }
    match name {
        "cast" => Case::new(name, vec![Input::floats(choices, shape)]).with("dtype = i64"),
        "select" => {
            let flags = broadcasting(choices, &shape);
            let other = broadcasting(choices, &shape);
            let inputs = vec![
                Input::flags(choices, flags),
                Input::floats(choices, shape),
                Input::floats(choices, other),
            ];
            Case::new(name, inputs)
        }
        "clamp" => {
            let given = vec![true, !choices.one_in(3), !choices.one_in(3)];
            let mut inputs = vec![Input::floats(choices, shape)];
            for _ in given[1..].iter().filter(|g| **g) {
                inputs.push(Input::floats(choices, Vec::new()));
            }
            Case {
                given,
                ..Case::new(name, inputs)
            }
        }
        "shape" => Case::new(name, vec![Input::floats(choices, shape)])
            .with(format!("start = 0 : i64, end = {rank} : i64")),
        "full" => Case::new(name, vec![Input::fixed(shape)])
            .with("value = dense<\"0x0000803E\"> : tensor<1xf32>"),
        "permute" => {
            // Enough dimensions for an order that is not its own inverse.
            let shape: Vec<i64> = (0..choices.between(2, 4))
                .map(|_| choices.between(1, 4))
                .collect();
            let rank = shape.len();
            let mut order: Vec<usize> = (0..rank).collect();
            for i in (1..rank).rev() {
                order.swap(i, choices.below(i + 1));
            }
            if choices.one_in(5) {
                order.clear();
            }
            let order: Vec<String> = order.iter().map(usize::to_string).collect();
            Case::new(name, vec![Input::floats(choices, shape)])
                .with(format!("perm = [{}]", order.join(", ")))
        }
        "reshape" => {
            // Sizes with factors to take apart.
            let shape: Vec<i64> = (0..choices.between(1, 3))
                .map(|_| [2, 3, 4, 6][choices.below(4)])
                .collect();
            let target = regrouped(choices, &shape);
            let inputs = vec![Input::floats(choices, shape), Input::fixed(target)];
            Case::new(name, inputs).with("allowzero = 0 : i64")
        }
        "squeeze_dims" => {
            let shape: Vec<i64> = shape
                .into_iter()
                .map(|d| if choices.one_in(2) { 1 } else { d })
                .collect();
            let ones: Vec<i64> = (0..rank as i64)
                .filter(|&d| shape[d as usize] == 1)
                .collect();
            let input = Input::floats(choices, shape);
            if choices.one_in(3) {
                return Case {
                    given: vec![true, false],
                    ..Case::new(name, vec![input])
                };
            }
            let axes = ones.into_iter().filter(|_| !choices.one_in(3)).collect();
            Case::new(name, vec![input, Input::fixed(axes)])
        }
        "unsqueeze_dims" => {
            let added = choices.between(1, 2);
            let all = rank as i64 + added;
            let mut axes: Vec<i64> = Vec::new();
            while (axes.len() as i64) < added {
                let axis = choices.between(0, all - 1);
                if !axes.contains(&axis) {
                    axes.push(axis);
                }
            }
            let inputs = vec![Input::floats(choices, shape), Input::fixed(axes)];
            Case::new(name, inputs)
        }
        "expand" => {
            let input = broadcasting(choices, &shape);
            let inputs = vec![Input::floats(choices, input), Input::fixed(shape)];
            Case::new(name, inputs)
        }
        "slice" => {
            // Long enough along each dimension for steps to matter.
            let shape: Vec<i64> = (0..choices.between(1, 3))
                .map(|_| choices.between(2, 6))
                .collect();
            let rank = shape.len();
            let spelled = |choices: &mut Choices, axis: i64| {
                if choices.one_in(3) {
                    axis - rank as i64
                } else {
                    axis
                }
            };
            let named = !choices.one_in(3);
            let axes: Vec<i64> = match named {
                true => (0..rank as i64).filter(|_| !choices.one_in(3)).collect(),
                false => (0..rank as i64).collect(),
            };
            let stepped = !choices.one_in(3);
            let steps: Vec<i64> = axes
                .iter()
                .map(|_| match stepped {
                    true => [-2, -1, 1, 2, 3][choices.below(5)],
                    false => 1,
                })
                .collect();
            // Mostly from near where a walk of that direction begins to near
            // where it ends, and now and then anywhere.
            let (starts, ends): (Vec<i64>, Vec<i64>) = steps
                .iter()
                .map(|&step| {
                    let (near, far) = (choices.between(0, 1), choices.between(4, 8));
                    match (choices.one_in(4), step > 0) {
                        (true, _) => (choices.between(-8, 8), choices.between(-8, 8)),
                        (false, true) => (near, far),
                        (false, false) => (far, -far - 1),
                    }
                })
                .unzip();
            let spelled: Vec<i64> = axes.iter().map(|&a| spelled(choices, a)).collect();
            let mut inputs = vec![
                Input::floats(choices, shape),
                Input::fixed(starts),
                Input::fixed(ends),
            ];
            // Without the axes, the starts are of the first dimensions.
            if named {
                inputs.push(Input::fixed(spelled));
            }
            if stepped {
                inputs.push(Input::fixed(steps));
            }
            Case {
                given: vec![true, true, true, named, stepped],
                ..Case::new(name, inputs)
            }
        }
        "take" => {
            let axis = axis(choices);
            let size = shape[axis as usize];
            let dims: Vec<i64> = (0..choices.below(3))
                .map(|_| choices.between(1, 3))
                .collect();
            let indices = (0..count(&dims))
                .map(|_| (choices.between(-size, size - 1), -size, size - 1))
                .collect();
            let indices = Input {
                dims,
                holds: Holds::Integers(indices),
            };
            let inputs = vec![Input::floats(choices, shape), indices];
            Case::new(name, inputs).with(format!("axis = {} : i64", spelled(choices, axis)))
        }
        "cat" => {
            let axis = axis(choices);
            let inputs = (0..2 + choices.below(2))
                .map(|_| {
                    let mut shape = shape.clone();
                    shape[axis as usize] = choices.between(1, 3);
                    Input::floats(choices, shape)
                })
                .collect();
            Case::new(name, inputs).with(format!("axis = {} : i64", spelled(choices, axis)))
        }
        "split" => {
            let axis = axis(choices);
            let sizes: Vec<i64> = (0..2 + choices.below(2))
                .map(|_| choices.between(1, 3))
                .collect();
            let mut shape = shape;
            shape[axis as usize] = sizes.iter().sum();
            let results = sizes.len();
            let inputs = vec![Input::floats(choices, shape), Input::fixed(sizes)];
            Case {
                results,
                ..Case::new(name, inputs).with(format!("axis = {} : i64", spelled(choices, axis)))
            }
        }
        "update_slice" => {
            let update: Vec<i64> = shape.iter().map(|&d| choices.between(1, d)).collect();
            let starts = shape
                .iter()
                .zip(&update)
                .map(|(&d, &u)| (choices.between(0, d - u), 0, d - u))
                .collect();
            let starts = Input {
                dims: vec![rank as i64],
                holds: Holds::Integers(starts),
            };
            let inputs = vec![
                Input::floats(choices, shape),
                Input::floats(choices, update),
                starts,
            ];
            Case::new(name, inputs)
        }
        "matmul" => {
            let mut size = || choices.between(1, 4);
            let (rows, inner, columns) = (size(), size(), size());
            let batch: Vec<i64> = (0..choices.below(3))
                .map(|_| choices.between(1, 3))
                .collect();
            // A vector now and then, which has no batch.
            let mut left = broadcasting(choices, &batch);
            left.extend([rows, inner]);
            if choices.one_in(5) {
                left = vec![inner];
            }
            let mut right = broadcasting(choices, &batch);
            right.extend([inner, columns]);
            if choices.one_in(5) {
                right = vec![inner];
            }
            let inputs = vec![Input::floats(choices, left), Input::floats(choices, right)];
            Case::new(name, inputs)
        }
        "matmul_nbits" => {
            let bits = [2, 4, 8][choices.below(3)];
            let (inner, columns) = (choices.between(1, 40), choices.between(1, 4));
            let blocks = (inner + 15) / 16;
            let mut shape: Vec<i64> = (0..choices.below(2))
                .map(|_| choices.between(1, 3))
                .collect();
            shape.push(inner);
            let mut inputs = vec![
                Input::floats(choices, shape),
                Input::bytes(choices, vec![columns, blocks, 16 * bits / 8]),
            ];
            // Flat, as exported, or a row for each column.
            let scales = match choices.one_in(2) {
                true => vec![columns * blocks],
                false => vec![columns, blocks],
            };
            inputs.push(Input::floats(choices, scales));
            // None, packed as the weights are, or floats.
            let zeros = choices.below(3);
            if zeros == 1 {
                let packed = (blocks * bits + 7) / 8;
                inputs.push(Input::bytes(choices, vec![columns * packed]));
            } else if zeros == 2 {
                inputs.push(Input::floats(choices, vec![columns * blocks]));
            }
            let bias = !choices.one_in(3);
            if bias {
                inputs.push(Input::floats(choices, vec![columns]));
            }
            let case = Case::new(name, inputs).with(format!(
                "K = {inner} : i64, N = {columns} : i64, bits = {bits} : i64, \
                 block_size = 16 : i64"
            ));
            Case {
                given: vec![true, true, true, zeros != 0, bias],
                ..case
            }
        }
        "softmax" => {
            let axis = axis(choices);
            let axis = spelled(choices, axis);
            Case::new(name, vec![Input::floats(choices, shape)])
                .with(format!("axis = {axis} : i64"))
        }
        "argmin" => {
            let axis = axis(choices);
            let axis = spelled(choices, axis);
            let (keep, last) = (choices.below(2), choices.below(2));
            Case::new(name, vec![Input::floats(choices, shape)]).with(format!(
                "axis = {axis} : i64, keepdims = {keep} : i64, select_last_index = {last} : i64"
            ))
        }
        "mean_dim" | "sum_dim" => {
            let axes: Vec<i64> = (0..rank as i64).filter(|_| choices.one_in(3)).collect();
            let axes: Vec<i64> = axes.into_iter().map(|a| spelled(choices, a)).collect();
            let attributes = format!(
                "keepdims = {} : i64, noop_with_empty_axes = {} : i64",
                choices.below(2),
                usize::from(choices.one_in(4))
            );
            let input = Input::floats(choices, shape);
            if choices.one_in(5) {
                return Case {
                    given: vec![true, false],
                    ..Case::new(name, vec![input]).with(attributes)
                };
            }
            Case::new(name, vec![input, Input::fixed(axes)]).with(attributes)
        }
        "gather_block_quantized" => {
            let bits = [2, 4, 8][choices.below(3)];
            let (rows, bytes) = (choices.between(1, 4), choices.between(1, 10));
            let packed = 8 / bits;
            let blocks = (bytes * packed + 15) / 16;
            let middle: Vec<i64> = (0..choices.below(2))
                .map(|_| choices.between(1, 3))
                .collect();
            let of = |last: i64| [&[rows][..], &middle, &[last]].concat();
            let dims: Vec<i64> = (0..choices.below(3))
                .map(|_| choices.between(1, 3))
                .collect();
            // Now and then past the table, which gives zeros.
            let indices = (0..count(&dims))
                .map(|_| (choices.between(-rows, rows), -rows, rows))
                .collect();
            let indices = Input {
                dims,
                holds: Holds::Integers(indices),
            };
            let mut inputs = vec![
                Input::bytes(choices, of(bytes)),
                indices,
                Input::floats(choices, of(blocks)),
            ];
            let zeros = choices.one_in(2);
            if zeros {
                let last = (blocks + packed - 1) / packed;
                inputs.push(Input::bytes(choices, of(last)));
            }
            let case = Case::new(name, inputs).with(format!(
                "bits = {bits} : i64, block_size = 16 : i64, gather_axis = 0 : i64, \
                 quantize_axis = -1 : i64"
            ));
            Case {
                given: vec![true, true, true, zeros],
                ..case
            }
        }
        other => panic!("no case for {other}"),
    }
}

/// A module computing the case, whose integers are constants, and returning of
/// each result a few indices along one dimension; now and then through another
/// operation, reading the inputs through others, or returning a result whole as
/// well. With it, the inputs it takes and how many values it returns.
fn taken(choices: &mut Choices, case: &Case, results: &[Vec<i64>]) -> (String, Vec<Value>, usize) {
    let any = "tensor<*xf32>";
    let typed = |dims: &[i64], element: &str| {
        let shape: String = dims.iter().map(|d| format!("{d}x")).collect();
        format!("tensor<{shape}{element}>")
    };
    let constant = |name: &str, dims: &[i64], values: &[i64]| {
        let bytes: String = values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .map(|byte| format!("{byte:02X}"))
            .collect();
        let r#type = typed(dims, "i64");
        // No data is written as nothing.
        let data = match values.is_empty() {
            true => String::new(),
            false => format!("\"0x{bytes}\""),
        };
        format!(
            "{name} = \"runtime.constant\"() {{value = dense<{data}> : {type}}} : () -> {type}\n"
        )
    };
    let negated = |to: &str, from: &str, r#type: &str| {
        format!("{to} = \"runtime.neg\"({from}) : ({type}) -> {type}\n")
    };
    let (mut arguments, mut tensors) = (Vec::new(), Vec::new());
    let mut body = "%none = \"runtime.none\"() : () -> none\n".to_string();
    for (i, input) in case.inputs.iter().enumerate() {
        let r#type = typed(&input.dims, input.element());
        // The shape of a `reshape` or an `expand` is now and then not known
        // while compiling.
        let unknown = ["reshape", "expand"].contains(&case.name) && choices.one_in(3);
        if let Holds::Integers(data) = &input.holds
            && !unknown
        {
            let values: Vec<i64> = data.iter().map(|d| d.0).collect();
            body += &constant(&format!("%x{i}"), &input.dims, &values);
            continue;
        }
        arguments.push(format!("%a{i}: {any}"));
        tensors.push(input.tensor());
        let element = match input.holds {
            Holds::Flags(_) => "i1",
            _ => input.element(),
        };
        // Twice negated, it is what it was, by operations that can be narrowed.
        let twice = matches!(input.holds, Holds::Floats(_)) && choices.one_in(3);
        let first = if twice {
            format!("%c{i}")
        } else {
            format!("%x{i}")
        };
        body += &format!(
            "{first} = \"runtime.cast\"(%a{i}) {{dtype = {element}}} : ({any}) -> {type}\n"
        );
        if twice {
            body += &negated(&format!("%n{i}"), &first, &r#type);
            body += &negated(&format!("%x{i}"), &format!("%n{i}"), &r#type);
        }
    }
    let element = |name: &str| match name {
        "equal" | "lower" | "lower_equal" | "bool_and" => "i1",
        "argmin" => "i64",
        _ => "f32",
    };
    // A cast gives the type it says, and a selection that of what it selects.
    let element = match case.name {
        "cast" => case
            .attributes
            .split([' ', '}'])
            .find(|word| ["f32", "f16", "i64", "i32"].contains(word))
            .unwrap(),
        name => element(name),
    };
    let result_types: Vec<String> = results.iter().map(|dims| typed(dims, element)).collect();
    let operand_types = case.operand_types(|d| format!("{d}x"));
    body += &case.line(&operand_types, &result_types);
    body += "\n";

    let mut returned = Vec::new();
    let give = |body: &mut String, returned: &mut Vec<String>, value: &str, r#type: &str| {
        let name = format!("%f{}", returned.len());
        *body +=
            &format!("{name} = \"runtime.cast\"({value}) {{dtype = f32}} : ({type}) -> {any}\n");
        returned.push(name);
    };
    for (r, dims) in results.iter().enumerate() {
        let (mut value, r#type) = (format!("%r{r}"), &result_types[r]);
        if element == "f32" && choices.one_in(3) {
            body += &negated(&format!("%m{r}"), &value, r#type);
            value = format!("%m{r}");
        }
        let long: Vec<usize> = (0..dims.len()).filter(|&d| dims[d] > 1).collect();
        if long.is_empty() || choices.one_in(10) {
            give(&mut body, &mut returned, &value, r#type);
            continue;
        }
        let axis = long[choices.below(long.len())];
        let size = dims[axis];
        let indices: Vec<i64> = (0..1 + choices.below(2))
            .map(|_| {
                let index = choices.between(0, size - 1);
                if choices.one_in(3) {
                    index - size
                } else {
                    index
                }
            })
            .collect();
        let count = indices.len() as i64;
        body += &constant(&format!("%i{r}"), &[count], &indices);
        let mut dims = dims.clone();
        dims[axis] = count;
        let of = typed(&dims, element);
        body += &format!(
            "%t{r} = \"runtime.take\"({value}, %i{r}) {{axis = {axis} : i64}} : ({type}, tensor<{count}xi64>) -> {of}\n"
        );
        give(&mut body, &mut returned, &format!("%t{r}"), &of);
        if choices.one_in(12) {
            give(&mut body, &mut returned, &value, r#type);
        }
    }
    let types = vec![any; returned.len()].join(", ");
    let text = format!(
        "module {{\nfunc.func @main_graph({}) -> ({types}) {{\n{body}\
         \"func.return\"({}) : ({types}) -> ()\n}}\n}}\n",
        arguments.join(", "),
        returned.join(", ")
    );
    (text, tensors, returned.len())
}

/// The operations that are narrowed.
fn narrowed() -> impl Iterator<Item = &'static str> {
    let others = [
        "cast",
        "select",
        "clamp",
        "permute",
        "reshape",
        "expand",
        "squeeze_dims",
        "unsqueeze_dims",
        "slice",
        "take",
        "cat",
        "matmul",
        "matmul_nbits",
        "softmax",
        "mean_dim",
        "sum_dim",
    ];
    UNARY.into_iter().chain(BINARY).chain(others)
}

/// The type of each value an operation of the module's function gives.
fn types(module: &Module) -> HashMap<String, String> {
    let operations = module.function.operations.iter();
    operations
        .flat_map(|op| op.results.iter().zip(&op.result_types))
        .map(|(value, r#type)| (value.clone(), r#type.clone()))
        .collect()
}

#[test]
fn narrowing_changes_nothing_computed() {
    let mut choices = Choices(0xBB67_AE85_84CA_A73B);
    for name in narrowed() {
        let mut changed = 0;
        for number in 0..CASES {
            let case = case(&mut choices, name);
            let results: Vec<Vec<i64>> = case
                .run(&case.inputs)
                .iter()
                .map(|r| r.dims().to_vec())
                .collect();
            let (text, tensors, count) = taken(&mut choices, &case, &results);
            let tensors: Vec<&Value> = tensors.iter().collect();
            let mut module = Module::parse(&text).unwrap();
            let mut context = OptContext::new(false);
            Infer
                .run(&mut module, &mut context)
                .unwrap_or_else(|e| panic!("{e:#}\n{text}"));
            let before = module.to_string();
            if !Narrow.run(&mut module, &mut context).unwrap() {
                continue;
            }
            changed += 1;
            let after = module.to_string();
            let shown = || format!("{name} {number}:\n{before}\n{after}");
            // The types it writes are those inferred. `infer` also removes the
            // constants nothing reads any longer.
            let written = types(&module);
            Infer
                .run(&mut module, &mut context)
                .unwrap_or_else(|e| panic!("{e:#}\n{}", shown()));
            for (value, r#type) in types(&module) {
                assert_eq!(written[&value], r#type, "{value}: {}\n{module}", shown());
            }
            // And there is nothing left to narrow.
            let again = Narrow.run(&mut module, &mut context).unwrap();
            assert!(!again, "{}\n{module}", shown());
            let expected = run_in_process(&before, &tensors, count);
            let found = run_in_process(&after, &tensors, count);
            for (expected, found) in expected.iter().zip(&found) {
                assert_eq!(expected.dims(), found.dims(), "{}", shown());
                let (old, new) = (expected.to_f32().unwrap(), found.to_f32().unwrap());
                // A matrix product of fewer rows may sum them in another order,
                // and so round otherwise.
                let allowed = if name.starts_with("matmul") {
                    1e-5
                } else {
                    0.0
                };
                for (old, new) in old.iter().zip(&new) {
                    let near = (old - new).abs() <= allowed * old.abs().max(1.0);
                    let same = old.to_bits() == new.to_bits();
                    assert!(same || near, "{old} then {new}, {}", shown());
                }
            }
        }
        // Each is narrowed often enough to be tried.
        assert!(changed >= CASES / 10, "{name}: {changed} of {CASES}");
    }
}

/// A random box of a tensor of `dims`.
fn some_of(choices: &mut Choices, dims: &[i64]) -> Demand {
    match choices.below(10) {
        0 => Demand::Nothing,
        1 => Demand::All,
        _ => Demand::within(
            dims.iter()
                .map(|&size| match choices.one_in(3) {
                    true => Along::All,
                    // Half of them, or one or two, as a head or a position.
                    false if choices.one_in(2) => {
                        Along::These((0..size).filter(|_| choices.one_in(2)).collect())
                    }
                    false => {
                        // A slice may take nothing, of which none can be.
                        let some = if size > 0 { 1 + choices.below(2) } else { 0 };
                        Along::These((0..some).map(|_| choices.between(0, size - 1)).collect())
                    }
                })
                .collect(),
        ),
    }
}

/// How many uses of each operation are tried.
const CASES: usize = 200;

#[test]
fn changing_what_a_rule_leaves_out_changes_nothing_needed() {
    let mut choices = Choices(0x6A09_E667_F3BC_C908);
    // For each operation, the cases in which something could be changed.
    let mut changing = BTreeMap::new();
    let names = || UNARY.iter().chain(&BINARY).chain(&OTHERS).chain(&PRODUCTS);
    for &name in names() {
        for number in 0..CASES {
            let case = case(&mut choices, name);
            let before = case.run(&case.inputs);
            let demanded: Vec<Demand> = before
                .iter()
                .map(|result| some_of(&mut choices, result.dims()))
                .collect();
            // The types as the rules read them, now and then leaving a size out.
            let mut size = |d: i64| match choices.one_in(12) {
                true => "?x".to_string(),
                false => format!("{d}x"),
            };
            let operand_types = case.operand_types(&mut size);
            let result_types: Vec<String> = before
                .iter()
                .map(|r| {
                    let shape: String = r.dims().iter().map(|&d| size(d)).collect();
                    format!("tensor<{shape}f32>")
                })
                .collect();
            let line = case.line(&operand_types, &result_types);
            let text = format!("module {{\nfunc.func @main_graph() -> () {{\n{line}\n}}\n}}\n");
            let op = Module::parse(&text).unwrap().function.operations.remove(0);
            // What the integers are, which a caller does not always know.
            let hidden = choices.one_in(8);
            let values: HashMap<String, Vec<i64>> = case
                .inputs
                .iter()
                .enumerate()
                .filter_map(|(i, input)| match &input.holds {
                    Holds::Integers(data) if !hidden => {
                        let values = data.iter().map(|d| d.0).collect();
                        Some((format!("%x{i}"), values))
                    }
                    _ => None,
                })
                .collect();
            let needed = operands(&op, &demanded, &|name| values.get(name).cloned());
            assert_eq!(needed.len(), case.given.len(), "{line}");

            let mut changed = 0;
            let mut of_inputs = needed.iter().zip(&case.given).filter(|(_, g)| **g);
            let others: Vec<Input> = case
                .inputs
                .iter()
                .map(|input| {
                    let (demand, _) = of_inputs.next().unwrap();
                    let (other, count) = input.changed(&mut choices, demand);
                    changed += count;
                    other
                })
                .collect();
            if changed == 0 {
                continue;
            }
            *changing.entry(name).or_insert(0) += 1;
            let after = case.run(&others);
            for ((before, after), demand) in before.iter().zip(&after).zip(&demanded) {
                let context = || format!("{name} {number}: {line}\n{demanded:?}\n{needed:?}");
                assert_eq!(before.dims(), after.dims(), "{}", context());
                let (old, new) = (before.to_f32().unwrap(), after.to_f32().unwrap());
                for (place, (old, new)) in old.iter().zip(&new).enumerate() {
                    if within(demand, before.dims(), place) {
                        let same = old.to_bits() == new.to_bits();
                        assert!(same, "element {place}: {old} then {new}, {}", context());
                    }
                }
            }
        }
    }
    // Every rule leaves something out often enough to be tried, but those of the
    // operations reading nothing of their operands' elements to leave.
    for name in names() {
        let tried = changing.get(name).copied().unwrap_or(0);
        let enough = tried >= CASES / 8;
        assert!(*name == "full" || enough, "{name}: {tried} of {CASES}");
    }
}
