//! The optimization passes change nothing a module with private functions and
//! loops computes, or tells the host.

use super::*;
use crate::mlir::opt::OptManager;
use std::{env, process, thread};

const MATRIX: &str = "tensor<2x2xf32>";

/// A reproducible source of choices.
struct Choices(u64);

impl Choices {
    fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % limit as u64) as usize
    }

    fn of(&mut self, values: &[String]) -> String {
        values[self.below(values.len())].clone()
    }
}

/// A function being written: its text, and how many private functions came
/// before it, which it may call.
struct Writer<'a> {
    choices: &'a mut Choices,
    text: String,
    next: usize,
    earlier: usize,
}

impl Writer<'_> {
    fn name(&mut self) -> String {
        self.next += 1;
        format!("%v{}", self.next)
    }

    /// A line of an operation with one result, of `operands` of matrices.
    fn operation(&mut self, name: &str, operands: &[&str], rest: &str) -> String {
        let result = self.name();
        let types = vec![MATRIX; operands.len()].join(", ");
        self.text += &format!(
            "{result} = \"{name}\"({}) {rest}: ({types}) -> {MATRIX}\n",
            operands.join(", ")
        );
        result
    }

    /// Random operations on the `visible` matrices, which their results join.
    fn block(&mut self, depth: usize, visible: &mut Vec<String>) {
        for _ in 0..2 + self.choices.below(5) {
            let (a, b) = (self.choices.of(visible), self.choices.of(visible));
            let result = match self.choices.below(9) {
                0 | 1 => self.operation("runtime.matmul", &[&a, &b], ""),
                2 => {
                    let name = ["runtime.add", "runtime.mul"][self.choices.below(2)];
                    self.operation(name, &[&a, &b], "")
                }
                // A cast to the type the value has.
                3 => self.operation("runtime.cast", &[&a], "{dtype = f32} "),
                // A square, written as a power.
                4 => {
                    let result = self.name();
                    self.text += &format!(
                        "{result} = \"runtime.powf\"({a}, %two) : ({MATRIX}, tensor<f32>) -> {MATRIX}\n"
                    );
                    result
                }
                // A constant, found through the shape of a value.
                5 => {
                    let shape = self.name();
                    let result = self.name();
                    self.text += &format!(
                        "{shape} = \"runtime.shape\"({a}) {{start = 0 : i64, end = 2 : i64}} : ({MATRIX}) -> tensor<2xi64>\n\
                         {result} = \"runtime.full\"({shape}) {{value = dense<\"0x0000803E\"> : tensor<1xf32>}} : (tensor<2xi64>) -> {MATRIX}\n"
                    );
                    result
                }
                6 if self.earlier > 0 => {
                    let callee = format!("{{callee = @f{}}} ", self.choices.below(self.earlier));
                    self.operation("func.call", &[&a, &b], &callee)
                }
                7 => {
                    self.text +=
                        &format!("\"func.call\"({a}) {{callee = @note}} : ({MATRIX}) -> ()\n");
                    continue;
                }
                8 if depth < 2 => self.a_loop(depth, visible),
                _ => continue,
            };
            visible.push(result);
        }
    }

    /// A loop carrying a value, whose result it returns.
    fn a_loop(&mut self, depth: usize, visible: &[String]) -> String {
        let initial = self.choices.of(visible);
        let (carried, result) = (self.name(), self.name());
        let trips = self.choices.below(4);
        self.text += &format!(
            "{result}.upper = \"arith.constant\"() {{value = {trips} : index}} : () -> index\n\
             {result} = \"scf.for\"(%zero, {result}.upper, %one, {initial}) ({{\n\
             ^bb0({result}.i: index, {carried}: {MATRIX}):\n"
        );
        let mut inside = visible.to_vec();
        inside.push(carried);
        self.block(depth + 1, &mut inside);
        let yielded = self.choices.of(&inside);
        self.text += &format!(
            "\"scf.yield\"({yielded}) : ({MATRIX}) -> ()\n\
             }}) : (index, index, index, {MATRIX}) -> {MATRIX}\n"
        );
        result
    }
}

/// A module of up to three private functions and a public one, of two matrices.
fn module(choices: &mut Choices) -> String {
    let mut text = format!("module {{\nfunc.func private @note({MATRIX}) -> ()\n");
    let functions = choices.below(4);
    for index in 0..=functions {
        let public = index == functions;
        let mut writer = Writer {
            choices,
            text: "%two = \"runtime.constant\"() {value = dense<\"0x00000040\"> : tensor<f32>} : () -> tensor<f32>\n\
                   %zero = \"arith.constant\"() {value = 0 : index} : () -> index\n\
                   %one = \"arith.constant\"() {value = 1 : index} : () -> index\n"
                .into(),
            next: 0,
            earlier: index,
        };
        let mut visible = vec!["%a".to_string(), "%b".to_string()];
        writer.block(0, &mut visible);
        let count = if public {
            1 + writer.choices.below(3)
        } else {
            1
        };
        let returned: Vec<String> = (0..count).map(|_| writer.choices.of(&visible)).collect();
        let body = writer.text;
        let results = vec![MATRIX; count].join(", ");
        let name = match public {
            true => "@main_graph".to_string(),
            false => format!("private @f{index}"),
        };
        text += &format!(
            "func.func {name}(%a: {MATRIX}, %b: {MATRIX}) -> ({results}) {{\n{body}\
             \"func.return\"({}) : ({results}) -> ()\n}}\n",
            returned.join(", ")
        );
    }
    text + "}\n"
}

/// The module as the pipeline of `passes` leaves it.
pub(super) fn optimized(module: &str, passes: OptManager) -> String {
    // Tests run side by side, each on a thread of its own.
    let name = format!(
        "onnxtore-passes-{}-{:?}",
        process::id(),
        thread::current().id()
    );
    let directory = env::temp_dir().join(name);
    fs::create_dir_all(&directory).unwrap();
    // The pipeline reads what the parser prints.
    let input = directory.join("m.runtime.mlir");
    let printed = mlir::ast::Module::parse(module).unwrap().to_string();
    fs::write(&input, printed).unwrap();
    let output = passes
        .run(&input, &directory.join("dump"), &|_| ())
        .unwrap_or_else(|e| panic!("{e:#}\n{module}"));
    fs::read_to_string(output).unwrap()
}

/// What running a module returns and tells the host, as bits.
fn outcome(module: &str, outputs: usize) -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let a = Tensor::from_f32(&[2, 2], &[0.5, -0.25, 0.25, 0.75]);
    let b = Tensor::from_f32(&[2, 2], &[-0.5, 0.5, 1.0, 0.125]);
    host_of_the_test::NOTED.take();
    let results = run_in_process(module, &[&a, &b], outputs);
    let bits = |values: &[Value]| -> Vec<Vec<u32>> {
        let one = |v: &Value| v.to_f32().unwrap().iter().map(|x| x.to_bits()).collect();
        values.iter().map(one).collect()
    };
    (bits(&results), bits(&host_of_the_test::NOTED.take()))
}

#[test]
fn the_passes_change_nothing_a_module_computes() {
    let mut choices = Choices(0x2545_F491_4F6C_DD1D);
    // How much of what the passes are for came up, and how much is left.
    let mut before = [0; 4];
    let mut after = [0; 4];
    let (mut in_loops, mut noted) = (0, 0);
    for program in 0..500 {
        let text = module(&mut choices);
        let rewritten = optimized(&text, OptManager::default());
        // Every loop here can be unrolled: without that, the passes work on
        // them.
        let looped = optimized(&text, OptManager::default().without("unroll"));
        let count = |text: &str| {
            [
                "runtime.shape",
                "runtime.powf",
                "runtime.cast",
                "callee = @f",
            ]
            .map(|what| text.matches(what).count())
        };
        for (total, found) in [(&mut before, &text), (&mut after, &rewritten)] {
            total
                .iter_mut()
                .zip(count(found))
                .for_each(|(t, f)| *t += f);
        }
        assert!(!rewritten.contains("scf.for"), "{program}:\n{rewritten}");
        // A call to a function for the GPU, indented as in a loop.
        in_loops += looped
            .lines()
            .filter(|l| l.starts_with("      ") && l.contains("wgpu_"))
            .count();

        let outputs = mlir::ast::Module::parse(&rewritten)
            .unwrap()
            .function
            .results
            .len();
        let expected = outcome(&text, outputs);
        noted += expected.1.len();
        for optimized in [&rewritten, &looped] {
            let found = outcome(optimized, outputs);
            assert_eq!(found, expected, "{program}:\n{text}\n{optimized}");
        }
    }
    // Shapes and powers all go, most casts do, and every call to a private
    // function of the module is inlined.
    assert!(before[0] > 100 && after[0] == 0, "{before:?} {after:?}");
    assert!(before[1] > 100 && after[1] == 0, "{before:?} {after:?}");
    assert!(after[2] * 2 < before[2], "{before:?} {after:?}");
    assert!(before[3] > 100 && after[3] == 0, "{before:?} {after:?}");
    assert!(in_loops > 50, "{in_loops} calls in loops");
    assert!(noted > 200, "{noted} values told");
}
