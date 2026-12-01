//! The facts about elements hold of what is computed: random modules masking
//! scores and weighing them are run, and every claim is checked against what
//! they give. And what is left out for them changes nothing needed, nor what
//! is computed once narrowed.

use super::demand::{Choices, within};
use super::*;
use crate::mlir::ast::Module;
use crate::mlir::opt::demand::{Demand, analysis};
use crate::mlir::opt::facts::{Fact, ORDINARY, analyze};
use crate::mlir::opt::infer::Infer;
use crate::mlir::opt::narrow::Narrow;
use crate::mlir::opt::{OptContext, Pass};
use std::collections::{BTreeMap, HashMap};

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

/// Layers of attention over `positions`, each weighing what the one before it
/// gave where a mask lets it, of which some positions of the last are returned;
/// with it, the dimensions of its arguments.
fn layers(choices: &mut Choices) -> (String, Vec<Vec<i64>>) {
    let positions = choices.between(2, 5);
    let (heads, width) = (choices.between(1, 2), choices.between(1, 3));
    // Each position weighs itself and those before it, or any that are chosen,
    // one at least.
    let causal = choices.one_in(2);
    let mut mask = Vec::new();
    for row in 0..positions {
        let sure = choices.between(0, positions - 1);
        for column in 0..positions {
            let seen = match causal {
                true => column <= row,
                false => column == sure || choices.one_in(3),
            };
            let hidden = [f32::MIN, f32::NEG_INFINITY][choices.below(2)];
            mask.push(if seen { 0.0 } else { hidden });
        }
    }
    let bytes: String = mask
        .iter()
        .flat_map(|v: &f32| v.to_le_bytes())
        .map(|b| format!("{b:02X}"))
        .collect();
    let of = typed(&[positions, positions], "f32");
    let mut lines = vec![format!(
        "%mask = \"runtime.constant\"() {{value = dense<\"0x{bytes}\"> : {of}}} : () -> {of}"
    )];
    let values = typed(&[heads, positions, width], "f32");
    let square = typed(&[width, width], "f32");
    let scores = typed(&[heads, positions, positions], "f32");
    let turned = typed(&[heads, width, positions], "f32");
    let mut arguments = vec![format!("%x: {values}")];
    let mut dims = vec![vec![heads, positions, width]];
    let mut last = "%x".to_string();
    for layer in 0..choices.between(1, 3) {
        for name in ["q", "k", "v"] {
            arguments.push(format!("%{name}{layer}: {square}"));
            dims.push(vec![width, width]);
            lines.push(format!(
                "%{name}s{layer} = \"runtime.matmul\"({last}, %{name}{layer}) : ({values}, {square}) -> {values}"
            ));
        }
        // Now and then the keys are repeated, to a size not known while
        // compiling, and put back as they were.
        let mut keys = format!("%ks{layer}");
        if choices.one_in(3) {
            let axis = typed(&[1], "i64");
            let alone = typed(&[heads, 1, positions, width], "f32");
            let repeated = format!("tensor<{heads}x?x{positions}x{width}xf32>");
            let (three, four) = ("tensor<3xi64>", "tensor<4xi64>");
            lines.extend([
                format!("%one{layer} = \"runtime.constant\"() {{value = dense<\"0x0100000000000000\"> : {axis}}} : () -> {axis}"),
                format!("%ku{layer} = \"runtime.unsqueeze_dims\"({keys}, %one{layer}) : ({values}, {axis}) -> {alone}"),
                format!("%kus{layer} = \"runtime.shape\"(%ku{layer}) {{end = 4 : i64, start = 0 : i64}} : ({alone}) -> {four}"),
                format!("%ke{layer} = \"runtime.expand\"(%ku{layer}, %kus{layer}) : ({alone}, {four}) -> {repeated}"),
                format!("%kss{layer} = \"runtime.shape\"({keys}) {{end = 3 : i64, start = 0 : i64}} : ({values}) -> {three}"),
                format!("%kr{layer} = \"runtime.reshape\"(%ke{layer}, %kss{layer}) {{allowzero = 0 : i64}} : ({repeated}, {three}) -> {values}"),
            ]);
            keys = format!("%kr{layer}");
        }
        lines.extend([
            format!("%kt{layer} = \"runtime.permute\"({keys}) {{perm = [0, 2, 1]}} : ({values}) -> {turned}"),
            format!("%s{layer} = \"runtime.matmul\"(%qs{layer}, %kt{layer}) : ({values}, {turned}) -> {scores}"),
            format!("%a{layer} = \"runtime.add\"(%s{layer}, %mask) : ({scores}, {of}) -> {scores}"),
            format!("%p{layer} = \"runtime.softmax\"(%a{layer}) {{axis = -1 : i64}} : ({scores}) -> {scores}"),
            format!("%o{layer} = \"runtime.matmul\"(%p{layer}, %vs{layer}) : ({scores}, {values}) -> {values}"),
        ]);
        last = format!("%o{layer}");
    }
    let many = choices.between(1, 2);
    let taken: String = (0..many)
        .flat_map(|_| choices.between(0, positions - 1).to_le_bytes())
        .map(|b| format!("{b:02X}"))
        .collect();
    let indices = typed(&[many], "i64");
    let result = typed(&[heads, many, width], "f32");
    lines.push(format!(
        "%i = \"runtime.constant\"() {{value = dense<\"0x{taken}\"> : {indices}}} : () -> {indices}"
    ));
    // Now and then one weight of the last layer only, which takes all the
    // others of its row to compute, though nothing else reads them.
    let (returned, types) = match choices.one_in(3) {
        true => {
            let layer = arguments.len() / 3 - 1;
            let column: String = choices
                .between(0, positions - 1)
                .to_le_bytes()
                .iter()
                .map(|b| format!("{b:02X}"))
                .collect();
            let one = typed(&[1], "i64");
            let rows = typed(&[heads, many, positions], "f32");
            let weight = typed(&[heads, many, 1], "f32");
            lines.extend([
                format!("%j = \"runtime.constant\"() {{value = dense<\"0x{column}\"> : {one}}} : () -> {one}"),
                format!("%pr = \"runtime.take\"(%p{layer}, %i) {{axis = 1 : i64}} : ({scores}, {indices}) -> {rows}"),
                format!("%w = \"runtime.take\"(%pr, %j) {{axis = 2 : i64}} : ({rows}, {one}) -> {weight}"),
            ]);
            ("%w", weight)
        }
        false => {
            lines.push(format!(
                "%r = \"runtime.take\"({last}, %i) {{axis = 1 : i64}} : ({values}, {indices}) -> {result}"
            ));
            ("%r", result)
        }
    };
    let text = format!(
        "module {{\nfunc.func @main_graph({}) -> ({types}) attributes {{runtime.assume_finite}} {{\n\
         {}\n\"func.return\"({returned}) : ({types}) -> ()\n}}\n}}\n",
        arguments.join(", "),
        lines.join("\n")
    );
    (text, dims)
}

#[test]
fn changing_what_facts_leave_out_changes_nothing_needed() {
    let mut choices = Choices(0xA54F_F53A_5F1D_36F1);
    // The cases the facts leave out more of than the rules alone.
    let (mut more, cases) = (0, 600);
    for number in 0..cases {
        let (text, dims) = layers(&mut choices);
        let module = Module::parse(&text).unwrap();
        let function = &module.function;
        let found = analysis::analyze(function, &analyze(function));
        let without = analysis::analyze(function, &HashMap::new());
        let (mut before, mut after) = (Vec::new(), Vec::new());
        let mut left_out = [0, 0];
        for (argument, dims) in function.arguments.iter().zip(&dims) {
            let demand = |of: &HashMap<&str, Demand>| {
                of.get(argument.id.as_str())
                    .cloned()
                    .unwrap_or(Demand::Nothing)
            };
            let demands = [demand(&found), demand(&without)];
            for (count_of, demand) in left_out.iter_mut().zip(&demands) {
                *count_of += (0..count(dims))
                    .filter(|&place| !within(demand, dims, place))
                    .count();
            }
            let data: Vec<f32> = (0..count(dims))
                .map(|_| choices.between(-200, 200) as f32 / 100.0)
                .collect();
            let other: Vec<f32> = data
                .iter()
                .enumerate()
                .map(|(place, &v)| match within(&demands[0], dims, place) {
                    true => v,
                    false => choices.between(-200, 200) as f32 / 100.0,
                })
                .collect();
            before.push(Tensor::from_f32(dims, &data));
            after.push(Tensor::from_f32(dims, &other));
        }
        more += usize::from(left_out[0] > left_out[1]);
        let run = |inputs: &[Value]| {
            let inputs: Vec<&Value> = inputs.iter().collect();
            let found = run_in_process(&text, &inputs, 1);
            let bits: Vec<u32> = found[0]
                .to_f32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            bits
        };
        assert_eq!(
            run(&before),
            run(&after),
            "case {number}:\n{text}\n{found:?}"
        );
    }
    assert!(more >= cases / 3, "{more} of {cases}");
}

/// The elements of the results of a module's function, an unknown size
/// counting as one.
fn elements(module: &Module) -> i64 {
    let operations = module.function.operations.iter();
    operations
        .flat_map(|op| &op.result_types)
        .map(|t| {
            // The sizes of a `tensor<2x?x3xf32>`.
            let inside = t.strip_prefix("tensor<").unwrap_or_default();
            let sizes = inside.split('x').filter_map(|d| d.parse::<i64>().ok());
            sizes.product::<i64>()
        })
        .sum()
}

#[test]
fn narrowing_by_facts_changes_nothing_computed() {
    let mut choices = Choices(0x510E_527F_ADE6_82D1);
    // The cases narrowed further for what they declare.
    let (mut more, cases) = (0, 600);
    for number in 0..cases {
        let (text, dims) = layers(&mut choices);
        let narrowed = |text: &str| {
            let mut module = Module::parse(text).unwrap();
            let mut context = OptContext::new(false);
            // Until there is nothing left to narrow.
            let mut rounds = 0;
            while Narrow.run(&mut module, &mut context).unwrap() {
                rounds += 1;
                assert!(rounds < 4, "case {number}:\n{module}");
            }
            module
        };
        let found = narrowed(&text);
        let plain = narrowed(&text.replace(" attributes {runtime.assume_finite}", ""));
        more += usize::from(elements(&found) < elements(&plain));
        let shown = || format!("case {number}:\n{text}\n{found}");
        // The sizes written agree with those inferred.
        Infer
            .run(&mut found.clone(), &mut OptContext::new(false))
            .unwrap_or_else(|e| panic!("{e:#}\n{}", shown()));
        let inputs: Vec<Value> = dims
            .iter()
            .map(|dims| {
                let data: Vec<f32> = (0..count(dims))
                    .map(|_| choices.between(-100, 100) as f32 / 100.0)
                    .collect();
                Tensor::from_f32(dims, &data)
            })
            .collect();
        let inputs: Vec<&Value> = inputs.iter().collect();
        let expected = run_in_process(&text, &inputs, 1);
        let computed = run_in_process(&found.to_string(), &inputs, 1);
        assert_eq!(expected[0].dims(), computed[0].dims(), "{}", shown());
        let values = |v: &[Value]| v[0].to_f32().unwrap();
        for (old, new) in values(&expected).iter().zip(&values(&computed)) {
            // Products of fewer terms may round otherwise.
            let near = (old - new).abs() <= 1e-4 * old.abs().max(1.0);
            assert!(near, "{old} then {new}, {}", shown());
        }
    }
    // A mask of few positions often leaves all of them weighed.
    assert!(more >= cases / 5, "{more} of {cases}");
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
