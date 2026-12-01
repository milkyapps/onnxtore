//! Parts of one number hold the same elements: random modules computing the
//! same attention over fewer positions and over more are run, and every two
//! parts of one number are compared. And taking what was made before changes
//! nothing of what they give.

use super::demand::Choices;
use super::*;
use crate::mlir::ast::Module;
use crate::mlir::opt::infer::Infer;
use crate::mlir::opt::narrow::Narrow;
use crate::mlir::opt::reuse::{Reuse, analyze};
use crate::mlir::opt::simplify::Simplify;
use crate::mlir::opt::{OptContext, Pass};
use std::collections::{BTreeMap, HashMap};

fn typed(dims: &[i64], element: &str) -> String {
    let shape: String = dims.iter().map(|d| format!("{d}x")).collect();
    format!("tensor<{shape}{element}>")
}

/// A module being written.
#[derive(Default)]
struct Program {
    lines: Vec<String>,
    /// Each value of floats, its operation, and which of the two it is of.
    values: Vec<(String, &'static str, usize)>,
    arguments: Vec<String>,
    inputs: Vec<Value>,
}

impl Program {
    fn constant(&mut self, name: &str, dims: &[i64], element: &str, bytes: &[u8]) -> String {
        let hex: String = bytes.iter().map(|b| format!("{b:02X}")).collect();
        let r#type = typed(dims, element);
        self.lines.push(format!(
            "{name} = \"runtime.constant\"() {{value = dense<\"0x{hex}\"> : {type}}} : () -> {type}"
        ));
        name.to_string()
    }

    fn integers(&mut self, values: &[i64]) -> (String, String) {
        let name = format!("%i{}", self.lines.len());
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let dims = [values.len() as i64];
        self.constant(&name, &dims, "i64", &bytes);
        (name, typed(&dims, "i64"))
    }

    fn argument(&mut self, choices: &mut Choices, dims: &[i64]) -> (String, String) {
        let count = dims.iter().product::<i64>() as usize;
        let data: Vec<f32> = (0..count)
            .map(|_| choices.between(-100, 100) as f32 / 100.0)
            .collect();
        let name = format!("%a{}", self.inputs.len());
        let r#type = typed(dims, "f32");
        self.arguments.push(format!("{name}: {type}"));
        self.inputs.push(Tensor::from_f32(dims, &data));
        (name, r#type)
    }

    /// An operation of copy `of`, giving floats of `dims`.
    fn op(
        &mut self,
        of: usize,
        op: &'static str,
        operands: &[&(String, String)],
        attributes: &str,
        dims: &[i64],
    ) -> (String, String) {
        let name = format!("%v{}", self.lines.len());
        let r#type = typed(dims, "f32");
        let values: Vec<&str> = operands.iter().map(|o| o.0.as_str()).collect();
        let types: Vec<&str> = operands.iter().map(|o| o.1.as_str()).collect();
        self.lines.push(format!(
            "{name} = \"runtime.{op}\"({}){attributes} : ({}) -> {type}",
            values.join(", "),
            types.join(", ")
        ));
        self.values.push((name.clone(), op, of));
        (name, r#type)
    }

    /// The first `rows` of dimension `axis` of `value`, of `dims`.
    fn first(
        &mut self,
        of: usize,
        value: &(String, String),
        dims: &[i64],
        axis: usize,
        rows: i64,
    ) -> (String, String) {
        let vectors = [0, rows, axis as i64].map(|v| self.integers(&[v]));
        let none = format!("%none{}", self.lines.len());
        self.lines
            .push(format!("{none} = \"runtime.none\"() : () -> none"));
        let none = (none, "none".to_string());
        let mut result = dims.to_vec();
        result[axis] = rows;
        let [start, end, axes] = &vectors;
        self.op(of, "slice", &[value, start, end, axes, &none], "", &result)
    }

    fn text(&self) -> String {
        let any = "tensor<*xf32>";
        let casts: Vec<String> = self
            .values
            .iter()
            .enumerate()
            .map(|(i, (value, ..))| {
                let line = self
                    .lines
                    .iter()
                    .find(|l| l.starts_with(&format!("{value} = ")));
                let r#type = line.and_then(|l| l.rsplit(" -> ").next()).unwrap();
                format!("%f{i} = \"runtime.cast\"({value}) {{dtype = f32}} : ({type}) -> {any}")
            })
            .collect();
        let results: Vec<String> = (0..self.values.len()).map(|i| format!("%f{i}")).collect();
        let types = vec![any; results.len()].join(", ");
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

/// Two copies of attention over `positions` and one more of them, as the steps
/// of a loop that gives one position at a time.
fn program(choices: &mut Choices) -> Program {
    let mut program = Program::default();
    let (heads, positions) = (choices.between(1, 2), choices.between(2, 4));
    // Wide enough, now and then, not to be told apart.
    let width = [4, 80][choices.below(2)];
    let full = positions + 1;
    let x = program.argument(choices, &[heads, full, width]);
    let weights: Vec<(String, String)> = (0..3)
        .map(|_| program.argument(choices, &[width, width]))
        .collect();
    let new = program.argument(choices, &[heads, 1, width]);
    let mask: Vec<u8> = (0..full)
        .flat_map(|row| (0..full).map(move |column| if column > row { f32::MIN } else { 0.0 }))
        .flat_map(f32::to_le_bytes)
        .collect();
    let mask = (
        program.constant("%mask", &[full, full], "f32", &mask),
        typed(&[full, full], "f32"),
    );
    let (quantized, packed) = {
        let blocks = 80 / 16;
        let table: Vec<u8> = (0..4 * blocks * 8)
            .map(|_| choices.below(256) as u8)
            .collect();
        let name = program.constant("%table", &[4, blocks, 8], "ui8", &table);
        let scales = program.argument(choices, &[4 * blocks]);
        ((name, typed(&[4, blocks, 8], "ui8")), scales)
    };
    // What each copy does to what it is given, alike in both.
    let moves: Vec<usize> = (0..choices.between(1, 3))
        .map(|_| choices.below(10))
        .collect();
    let layers = choices.between(1, 2);
    // The second is of one position more, written over the last of those given.
    for (copy, n) in [positions, full].into_iter().enumerate() {
        let dims = [heads, n, width];
        // All of what is given, to compare with what is written over it.
        if copy == 0 {
            program.first(copy, &x, &[heads, full, width], 1, full);
        }
        let given = match copy {
            0 => program.first(copy, &x, &[heads, full, width], 1, n),
            _ => {
                let starts = program.integers(&[0, positions, 0]);
                program.op(copy, "update_slice", &[&x, &new, &starts], "", &dims)
            }
        };
        let rows = program.first(copy, &mask, &[full, full], 0, n);
        let mask = program.first(copy, &rows, &[n, full], 1, n);
        let mut state = given;
        for &chosen in &moves {
            state = match chosen {
                0 => {
                    let turned = [heads, width, n];
                    let t = program.op(copy, "permute", &[&state], " {perm = [0, 2, 1]}", &turned);
                    let n_ = program.op(copy, "neg", &[&t], "", &turned);
                    program.op(copy, "permute", &[&n_], " {perm = [0, 2, 1]}", &dims)
                }
                1 => {
                    let split = [heads, n, 2, width / 2];
                    let shape = program.integers(&split);
                    let s = program.op(
                        copy,
                        "reshape",
                        &[&state, &shape],
                        " {allowzero = 0 : i64}",
                        &split,
                    );
                    let turned = [heads, 2, n, width / 2];
                    let t = program.op(copy, "permute", &[&s], " {perm = [0, 2, 1, 3]}", &turned);
                    let q = program.op(copy, "sigmoid", &[&t], "", &turned);
                    let t = program.op(copy, "permute", &[&q], " {perm = [0, 2, 1, 3]}", &split);
                    let shape = program.integers(&dims);
                    program.op(
                        copy,
                        "reshape",
                        &[&t, &shape],
                        " {allowzero = 0 : i64}",
                        &dims,
                    )
                }
                2 => {
                    // Its two halves, the other way round.
                    let half = [heads, n, width / 2];
                    let halves = [0, 1].map(|h| {
                        let from = program.integers(&[h * width / 2]);
                        let to = program.integers(&[(h + 1) * width / 2]);
                        let axes = program.integers(&[2]);
                        let none = format!("%none{}", program.lines.len());
                        program
                            .lines
                            .push(format!("{none} = \"runtime.none\"() : () -> none"));
                        let none = (none, "none".to_string());
                        program.op(
                            copy,
                            "slice",
                            &[&state, &from, &to, &axes, &none],
                            "",
                            &half,
                        )
                    });
                    let [a, b] = &halves;
                    program.op(copy, "cat", &[b, a], " {axis = 2 : i64}", &dims)
                }
                3 => {
                    let axes = program.integers(&[1]);
                    let alone = [heads, 1, n, width];
                    let u = program.op(copy, "unsqueeze_dims", &[&state, &axes], "", &alone);
                    let twice = [heads, 2, n, width];
                    let shape = program.integers(&twice);
                    let e = program.op(copy, "expand", &[&u, &shape], "", &twice);
                    let axes = program.integers(&[1]);
                    program.op(
                        copy,
                        "mean_dim",
                        &[&e, &axes],
                        " {keepdims = 0 : i64, noop_with_empty_axes = 0 : i64}",
                        &dims,
                    )
                }
                4 => {
                    let double = [heads, 2 * n, width];
                    let c =
                        program.op(copy, "cat", &[&state, &state], " {axis = 1 : i64}", &double);
                    program.first(copy, &c, &double, 1, n)
                }
                // Weighed over all the positions, which the copies do not
                // have the same of.
                5 => program.op(copy, "softmax", &[&state], " {axis = 1 : i64}", &dims),
                // The mean of all positions, taken from each.
                6 => {
                    let axes = program.integers(&[1]);
                    let alone = [heads, 1, width];
                    let mean = program.op(
                        copy,
                        "mean_dim",
                        &[&state, &axes],
                        " {keepdims = 1 : i64, noop_with_empty_axes = 0 : i64}",
                        &alone,
                    );
                    program.op(copy, "sub", &[&state, &mean], "", &dims)
                }
                // Turned round the three dimensions, and back.
                7 => {
                    let turned = [n, width, heads];
                    let perm = " {perm = [1, 2, 0]}";
                    let t = program.op(copy, "permute", &[&state], perm, &turned);
                    let q = program.op(copy, "neg", &[&t], "", &turned);
                    program.op(copy, "permute", &[&q], " {perm = [2, 0, 1]}", &dims)
                }
                // Each row backwards, and what is made of it so.
                8 => {
                    let from = program.integers(&[width - 1]);
                    let to = program.integers(&[-width - 1]);
                    let axes = program.integers(&[2]);
                    let step = program.integers(&[-1]);
                    let operands = [&state, &from, &to, &axes, &step];
                    let back = program.op(copy, "slice", &operands, "", &dims);
                    program.op(copy, "matmul", &[&back, &weights[0]], "", &dims)
                }
                _ => {
                    let squared = program.op(copy, "mul", &[&state, &state], "", &dims);
                    let axes = program.integers(&[2]);
                    let alone = [heads, n, 1];
                    let mean = program.op(
                        copy,
                        "mean_dim",
                        &[&squared, &axes],
                        " {keepdims = 1 : i64, noop_with_empty_axes = 0 : i64}",
                        &alone,
                    );
                    let scale = program.op(copy, "sigmoid", &[&mean], "", &alone);
                    program.op(copy, "mul", &[&state, &scale], "", &dims)
                }
            };
        }
        let scores = [heads, n, n];
        for _ in 0..layers {
            let [q, k, v] =
                [0, 1, 2].map(|w| program.op(copy, "matmul", &[&state, &weights[w]], "", &dims));
            let turned = [heads, width, n];
            let kt = program.op(copy, "permute", &[&k], " {perm = [0, 2, 1]}", &turned);
            let s = program.op(copy, "matmul", &[&q, &kt], "", &scores);
            let a = program.op(copy, "add", &[&s, &mask], "", &scores);
            let p = program.op(copy, "softmax", &[&a], " {axis = -1 : i64}", &scores);
            let o = program.op(copy, "matmul", &[&p, &v], "", &dims);
            state = program.op(copy, "add", &[&o, &state], "", &dims);
        }
        if width == 80 {
            let none = format!("%none{}", program.lines.len());
            program
                .lines
                .push(format!("{none} = \"runtime.none\"() : () -> none"));
            let none = (none, "none".to_string());
            program.op(
                copy,
                "matmul_nbits",
                &[&state, &quantized, &packed, &none, &none],
                " {K = 80 : i64, N = 4 : i64, bits = 4 : i64, block_size = 16 : i64}",
                &[heads, n, 4],
            );
        }
    }
    program
}

/// The elements of a tensor of `dims` at `place`.
fn block(data: &[f32], dims: &[i64], place: &[Option<i64>]) -> Vec<f32> {
    let within = |mut at: usize| {
        dims.iter().zip(place).rev().all(|(&size, index)| {
            let here = (at % size as usize) as i64;
            at /= size as usize;
            index.is_none_or(|i| i == here)
        })
    };
    let elements = data.iter().enumerate();
    elements
        .filter(|(at, _)| within(*at))
        .map(|(_, &v)| v)
        .collect()
}

/// `module` after the passes that reuse and narrow, in turn until none changes
/// it.
fn rewritten(mut module: Module, reusing: bool) -> Module {
    let mut context = OptContext::new(false);
    for round in 0.. {
        assert!(round < 8, "{module}");
        let mut passes: Vec<&dyn Pass> = vec![&Infer, &Simplify, &Narrow];
        if reusing {
            passes.push(&Reuse);
        }
        let mut changed = false;
        for pass in passes {
            changed |= pass.run(&mut module, &mut context).unwrap();
        }
        if !changed {
            break;
        }
    }
    module
}

/// The elements of the results of the matrix products, a size not known
/// counting as one.
fn produced(module: &Module) -> i64 {
    let products = module.function.operations.iter();
    products
        .filter(|op| op.name.starts_with("runtime.matmul"))
        .flat_map(|op| &op.result_types)
        .map(|t| {
            let inside = t.strip_prefix("tensor<").unwrap_or_default();
            let sizes = inside.split('x').filter_map(|d| d.parse::<i64>().ok());
            sizes.product::<i64>()
        })
        .sum()
}

#[test]
fn taking_what_was_made_before_changes_nothing_computed() {
    let mut choices = Choices(0x1F83_D9AB_FB41_BD6B);
    // The cases computing fewer elements of matrix products for it.
    let (mut fewer, cases) = (0, 300);
    for number in 0..cases {
        let mut program = program(&mut choices);
        // What each copy ends with, and now and then something else, so that
        // what is made for nothing may go.
        let other = choices.below(program.values.len());
        let ends: Vec<usize> = [0, 1]
            .iter()
            .map(|&copy| program.values.iter().rposition(|v| v.2 == copy).unwrap())
            .collect();
        let mut at = 0..;
        let sometimes = choices.one_in(3);
        program.values.retain(|_| {
            let at = at.next().unwrap();
            ends.contains(&at) || sometimes && at == other
        });
        let text = program.text();
        let found = rewritten(Module::parse(&text).unwrap(), true);
        let narrowed = rewritten(Module::parse(&text).unwrap(), false);
        fewer += usize::from(produced(&found) < produced(&narrowed));
        let inputs: Vec<&Value> = program.inputs.iter().collect();
        let expected = run_in_process(&text, &inputs, program.values.len());
        let computed = run_in_process(&found.to_string(), &inputs, program.values.len());
        for (old, new) in expected.iter().zip(&computed) {
            let shown = || format!("case {number}:\n{text}\n{found}");
            assert_eq!(old.dims(), new.dims(), "{}", shown());
            let (old, new) = (old.to_f32().unwrap(), new.to_f32().unwrap());
            for (old, new) in old.iter().zip(&new) {
                // Products of fewer rows may round otherwise.
                let near = (old - new).abs() <= 1e-4 * old.abs().max(1.0);
                assert!(near, "{old} then {new}, {}", shown());
            }
        }
    }
    assert!(fewer >= cases / 2, "{fewer} of {cases}");
}

#[test]
fn parts_of_one_number_hold_the_same_elements() {
    let mut choices = Choices(0x9B05_688C_2B3E_6C1F);
    // For each operation, the parts of the second copy with a number one of the
    // first has.
    let mut again: BTreeMap<&str, usize> = BTreeMap::new();
    for number in 0..300 {
        let program = program(&mut choices);
        let text = program.text();
        let inputs: Vec<&Value> = program.inputs.iter().collect();
        let found = run_in_process(&text, &inputs, program.values.len());
        let module = Module::parse(&text).unwrap();
        let numbers = analyze(&module.function);
        // For each number, the elements of the first part with it, and the copy.
        let mut first: HashMap<u32, (Vec<f32>, usize, &str)> = HashMap::new();
        for ((name, op, copy), value) in program.values.iter().zip(&found) {
            let data = value.to_f32().unwrap();
            for (place, part) in numbers[name.as_str()].parts() {
                let elements = block(&data, value.dims(), &place);
                let Some((expected, of, by)) = first.get(&part) else {
                    first.insert(part, (elements, *copy, name));
                    continue;
                };
                let near = expected.len() == elements.len()
                    && expected
                        .iter()
                        .zip(&elements)
                        // Sums of more terms that are zero may round otherwise.
                        .all(|(a, b)| {
                            a.to_bits() == b.to_bits() || (a - b).abs() <= 1e-4 * a.abs().max(1.0)
                        });
                assert!(
                    near,
                    "case {number}: {name} at {place:?} has the number of a part of {by}\n\
                     {expected:?}\n{elements:?}\n{text}"
                );
                if *of != *copy {
                    *again.entry(op).or_default() += 1;
                }
            }
        }
    }
    // Each is found to repeat often enough to be tried.
    for op in [
        "slice",
        "permute",
        "reshape",
        "cat",
        "expand",
        "mean_dim",
        "mul",
        "matmul",
        "softmax",
        "add",
        "matmul_nbits",
    ] {
        let times = again.get(op).copied().unwrap_or(0);
        assert!(times >= 100, "{op}: {times}\n{again:?}");
    }
}
