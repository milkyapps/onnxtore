//! `scf.for`: compiled loops give the results they should, and release all they
//! make.

use super::*;
use crate::mlir::opt::OptManager;
use std::collections::HashMap;

/// Three iterations adding the input to what is carried.
const LOOP: &str = r#"module {
  func.func @main_graph(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
    %lower = "arith.constant"() {value = 0 : index} : () -> index
    %upper = "arith.constant"() {value = 3 : index} : () -> index
    %step = "arith.constant"() {value = 1 : index} : () -> index
    %0 = "scf.for"(%lower, %upper, %step, %arg0) ({
    ^bb0(%i: index, %a: tensor<2xf32>):
      %n = "arith.index_cast"(%i) : (index) -> i64
      %t = "tensor.from_elements"(%n) : (i64) -> tensor<1xi64>
      %1 = "runtime.add"(%a, %arg0) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
      "scf.yield"(%1) : (tensor<2xf32>) -> ()
    }) : (index, index, index, tensor<2xf32>) -> (tensor<2xf32>)
    "func.return"(%0) : (tensor<2xf32>) -> ()
  }
}
"#;

#[test]
fn compiled_loops_carry_values() {
    let text = lower_text(LOOP).unwrap();
    verify(&text);
    // Each iteration's addition counts.
    assert_eq!(operations(&text), 3);
    let input = Tensor::from_f32(&[2], &[1.0, 10.0]);
    let results = run_in_process(LOOP, &[&input], 1);
    assert_eq!(results[0].to_f32().unwrap(), [4.0, 40.0]);
    nothing_leaked(&[&input], &results);

    // Without an iteration, the results are what it began with.
    let none = LOOP.replace("value = 3 : index", "value = -3 : index");
    assert_eq!(operations(&lower_text(&none).unwrap()), 0);
    let results = run_in_process(&none, &[&input], 1);
    assert!(Arc::ptr_eq(&results[0], &input));
    nothing_leaked(&[&input], &results);
    // Or it would still refer to the input.
    drop(results);

    // A step of two goes over 0 and 2.
    let strided = LOOP.replace("value = 1 : index", "value = 2 : index");
    assert_eq!(operations(&lower_text(&strided).unwrap()), 2);
    let results = run_in_process(&strided, &[&input], 1);
    assert_eq!(results[0].to_f32().unwrap(), [3.0, 30.0]);
    nothing_leaked(&[&input], &results);
}

/// A loop writing twice each counter into a vector and adding up two values as
/// Fibonacci does, then a loop in a loop, whose bound is the outer counter.
const NUMBERS: &str = r#"module {
  func.func @main_graph(%arg0: tensor<6xi64>, %arg1: tensor<2xf32>) -> (tensor<6xi64>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>) {
    %0 = "arith.constant"() {value = 0 : index} : () -> index
    %1 = "arith.constant"() {value = 6 : index} : () -> index
    %2 = "arith.constant"() {value = 1 : index} : () -> index
    %3, %4, %5 = "scf.for"(%0, %1, %2, %arg0, %arg1, %arg1) ({
    ^bb0(%i: index, %codes: tensor<6xi64>, %a: tensor<2xf32>, %b: tensor<2xf32>):
      %6 = "arith.index_cast"(%i) : (index) -> i64
      %7 = "tensor.from_elements"(%6) : (i64) -> tensor<1xi64>
      %twice = "arith.addi"(%i, %i) : (index, index) -> index
      %14 = "arith.index_cast"(%twice) : (index) -> i64
      %15 = "tensor.from_elements"(%14) : (i64) -> tensor<1xi64>
      %8 = "runtime.update_slice"(%codes, %15, %7) : (tensor<6xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<6xi64>
      %9 = "runtime.add"(%a, %b) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
      "scf.yield"(%8, %b, %9) : (tensor<6xi64>, tensor<2xf32>, tensor<2xf32>) -> ()
    }) : (index, index, index, tensor<6xi64>, tensor<2xf32>, tensor<2xf32>) -> (tensor<6xi64>, tensor<2xf32>, tensor<2xf32>)
    %10 = "arith.constant"() {value = 3 : index} : () -> index
    %11 = "scf.for"(%0, %10, %2, %arg1) ({
    ^bb0(%j: index, %sum: tensor<2xf32>):
      %12 = "scf.for"(%j, %10, %2, %sum) ({
      ^bb0(%k: index, %inner: tensor<2xf32>):
        %13 = "runtime.add"(%inner, %4) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
        "scf.yield"(%13) : (tensor<2xf32>) -> ()
      }) : (index, index, index, tensor<2xf32>) -> (tensor<2xf32>)
      "scf.yield"(%12) : (tensor<2xf32>) -> ()
    }) : (index, index, index, tensor<2xf32>) -> (tensor<2xf32>)
    "func.return"(%3, %4, %5, %11) : (tensor<6xi64>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>) -> ()
  }
}
"#;

#[test]
fn compiled_loops_nest_and_count() {
    let text = lower_text(NUMBERS).unwrap();
    verify(&text);
    // Two additions in each of the first loop's six iterations. The inner
    // loop's bound is not a constant, so it counts once for each of the three
    // outer iterations.
    assert_eq!(operations(&text), 6 * 2 + 3);
    let codes = Tensor::from_i64(&[6], &[-1; 6]);
    let x = Tensor::from_f32(&[2], &[1.0, 2.0]);
    let results = run_in_process(NUMBERS, &[&codes, &x], 4);
    // Twice each counter, at its position.
    assert_eq!(results[0].to_i64().unwrap(), [0, 2, 4, 6, 8, 10]);
    assert_eq!(results[1].to_f32().unwrap(), [13.0, 26.0]);
    assert_eq!(results[2].to_f32().unwrap(), [21.0, 42.0]);
    // The second result, 13 x, added to x six times.
    assert_eq!(results[3].to_f32().unwrap(), [79.0, 158.0]);
    nothing_leaked(&[&codes, &x], &results);

    // Unrolled, the inner loops in the round after the outer one.
    let unrolled = passes::optimized(NUMBERS, OptManager::default());
    assert!(!unrolled.contains("scf.for"), "{unrolled}");
    assert!(!unrolled.contains("from_elements"), "{unrolled}");
    let again = run_with(&mut Default::default(), &unrolled, &[&codes, &x], 4);
    for (found, expected) in again.iter().zip(&results) {
        assert_eq!(found.dims(), expected.dims());
        assert_eq!(found.to_f32().ok(), expected.to_f32().ok());
        assert_eq!(found.to_i64().ok(), expected.to_i64().ok());
    }
}

/// Many iterations calling a private function and the host, and making a tensor
/// of numbers.
const LONG: &str = r#"module {
  func.func private @double(tensor<?xf32>) -> (tensor<?xf32>)
  func.func private @twice(%arg0: tensor<?xf32>) -> (tensor<?xf32>) {
    %0 = "runtime.add"(%arg0, %arg0) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
    "func.return"(%0) : (tensor<?xf32>) -> ()
  }
  func.func @main_graph(%arg0: tensor<?xf32>) -> (tensor<?xf32>, tensor<1xi64>) {
    %0 = "arith.constant"() {value = 0 : index} : () -> index
    %1 = "arith.constant"() {value = 200000 : index} : () -> index
    %2 = "arith.constant"() {value = 1 : index} : () -> index
    %3 = "arith.constant"() {value = -1 : i64} : () -> i64
    %4 = "tensor.from_elements"(%3) : (i64) -> tensor<1xi64>
    %5, %6 = "scf.for"(%0, %1, %2, %arg0, %4) ({
    ^bb0(%i: index, %x: tensor<?xf32>, %last: tensor<1xi64>):
      %7 = "func.call"(%x) {callee = @twice} : (tensor<?xf32>) -> tensor<?xf32>
      %8 = "func.call"(%7) {callee = @double} : (tensor<?xf32>) -> tensor<?xf32>
      %9 = "arith.index_cast"(%i) : (index) -> i64
      %10 = "tensor.from_elements"(%9) : (i64) -> tensor<1xi64>
      "scf.yield"(%x, %10) : (tensor<?xf32>, tensor<1xi64>) -> ()
    }) : (index, index, index, tensor<?xf32>, tensor<1xi64>) -> (tensor<?xf32>, tensor<1xi64>)
    "func.return"(%5, %6) : (tensor<?xf32>, tensor<1xi64>) -> ()
  }
}
"#;

#[test]
fn long_loops_release_as_they_go() {
    let text = lower_text(LONG).unwrap();
    verify(&text);
    assert_eq!(operations(&text), 200_000);
    // The stack space is reserved once, not in each iteration.
    let (_, rest) = text.split_once("for.0.head:").unwrap();
    let (inside, _) = rest.split_once("for.0.done:").unwrap();
    assert!(!inside.contains("alloca"), "{inside}");

    let input = Tensor::from_f32(&[2], &[3.0, 4.0]);
    tracked::FORGET.set(true);
    let results = run_in_process(LONG, &[&input], 2);
    assert!(Arc::ptr_eq(&results[0], &input));
    assert_eq!(results[1].to_i64().unwrap(), [199_999]);
    // Never more than a few of the tensors made at once.
    let most = tracked::MOST.get();
    assert!(most <= 4, "{most} tensors at once");
    nothing_leaked(&[&input], &results);
}

/// A reproducible source of choices.
struct Choices(u64);

impl Choices {
    fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % limit as u64) as usize
    }

    fn of(&mut self, values: &[usize]) -> usize {
        values[self.below(values.len())]
    }
}

/// An operation of a random program, whose values are numbered.
enum Step {
    Add {
        result: usize,
        operands: [usize; 2],
    },
    For {
        /// The lower bound, the upper one and the step.
        bounds: [i64; 3],
        initial: Vec<usize>,
        carried: Vec<usize>,
        body: Vec<Step>,
        yielded: Vec<usize>,
        results: Vec<usize>,
    },
}

/// `count` numbers no value has yet.
fn fresh(next: &mut usize, count: usize) -> Vec<usize> {
    *next += count;
    (*next - count..*next).collect()
}

/// A random block, which may read the `visible` values and adds its own to them.
fn block(
    choices: &mut Choices,
    depth: usize,
    visible: &mut Vec<usize>,
    next: &mut usize,
) -> Vec<Step> {
    let mut steps = Vec::new();
    for _ in 0..choices.below(5) {
        if depth < 3 && choices.below(3) == 0 {
            let count = 1 + choices.below(3);
            let initial = (0..count).map(|_| choices.of(visible)).collect();
            let carried = fresh(next, count);
            let results = fresh(next, count);
            let mut inside = visible.clone();
            inside.extend(&carried);
            let body = block(choices, depth + 1, &mut inside, next);
            let yielded = (0..count).map(|_| choices.of(&inside)).collect();
            visible.extend(&results);
            let bounds = [choices.below(3), choices.below(5), 1 + choices.below(2)];
            steps.push(Step::For {
                bounds: bounds.map(|b| b as i64),
                initial,
                carried,
                body,
                yielded,
                results,
            });
        } else {
            let operands = [choices.of(visible), choices.of(visible)];
            let result = fresh(next, 1)[0];
            visible.push(result);
            steps.push(Step::Add { result, operands });
        }
    }
    steps
}

fn names(values: &[usize]) -> String {
    let names: Vec<String> = values.iter().map(|v| format!("%v{v}")).collect();
    names.join(", ")
}

fn types(count: usize) -> String {
    vec!["tensor<2xf32>"; count].join(", ")
}

fn write_block(steps: &[Step], text: &mut String) {
    for step in steps {
        match step {
            Step::Add { result, operands } => {
                *text += &format!(
                    "%v{result} = \"runtime.add\"({}) : ({}) -> tensor<2xf32>\n",
                    names(operands),
                    types(2)
                );
            }
            Step::For {
                bounds,
                initial,
                carried,
                body,
                yielded,
                results,
            } => {
                let id = results[0];
                for (name, value) in ["lower", "upper", "step"].iter().zip(bounds) {
                    *text += &format!(
                        "%{name}{id} = \"arith.constant\"() {{value = {value} : index}} : () -> index\n"
                    );
                }
                let types = types(results.len());
                *text += &format!(
                    "{} = \"scf.for\"(%lower{id}, %upper{id}, %step{id}, {}) ({{\n",
                    names(results),
                    names(initial)
                );
                let arguments: Vec<String> = carried
                    .iter()
                    .map(|v| format!("%v{v}: tensor<2xf32>"))
                    .collect();
                *text += &format!("^bb0(%i{id}: index, {}):\n", arguments.join(", "));
                write_block(body, text);
                *text += &format!("\"scf.yield\"({}) : ({types}) -> ()\n", names(yielded));
                *text += &format!("}}) : (index, index, index, {types}) -> ({types})\n");
            }
        }
    }
}

/// Runs a block one element at a time, counting its additions.
fn interpret(steps: &[Step], values: &mut HashMap<usize, [f32; 2]>, additions: &mut u64) {
    for step in steps {
        match step {
            Step::Add { result, operands } => {
                let [a, b] = operands.map(|v| values[&v]);
                values.insert(*result, [a[0] + b[0], a[1] + b[1]]);
                *additions += 1;
            }
            Step::For {
                bounds: [lower, upper, step],
                initial,
                carried,
                body,
                yielded,
                results,
            } => {
                let mut held: Vec<[f32; 2]> = initial.iter().map(|v| values[v]).collect();
                let mut counter = *lower;
                while counter < *upper {
                    values.extend(carried.iter().copied().zip(held));
                    interpret(body, values, additions);
                    held = yielded.iter().map(|v| values[v]).collect();
                    counter += step;
                }
                values.extend(results.iter().copied().zip(held));
            }
        }
    }
}

fn loops(steps: &[Step]) -> usize {
    let count = |step: &Step| match step {
        Step::Add { .. } => 0,
        Step::For { body, .. } => 1 + loops(body),
    };
    steps.iter().map(count).sum()
}

/// Random programs of additions and nested loops, which carry, capture, repeat
/// and drop values every which way.
#[test]
fn compiled_loops_agree_with_an_interpreter() {
    let mut choices = Choices(0x9E37_79B9_7F4A_7C15);
    let mut looped = 0;
    for program in 0..400 {
        let mut visible = vec![0, 1];
        let mut next = 2;
        let steps = block(&mut choices, 0, &mut visible, &mut next);
        looped += loops(&steps);
        let returned: Vec<usize> = (0..1 + choices.below(3))
            .map(|_| choices.of(&visible))
            .collect();
        let results = types(returned.len());
        let mut module = format!(
            "module {{\nfunc.func @main_graph(%v0: tensor<2xf32>, %v1: tensor<2xf32>) -> ({results}) {{\n"
        );
        write_block(&steps, &mut module);
        module += &format!(
            "\"func.return\"({}) : ({results}) -> ()\n}}\n}}\n",
            names(&returned)
        );

        let mut values = HashMap::from([(0, [1.0, 2.0]), (1, [0.5, 4.0])]);
        let inputs = [0, 1].map(|v| Tensor::from_f32(&[2], &values[&v]));
        let mut additions = 0;
        interpret(&steps, &mut values, &mut additions);

        let text = lower_text(&module).unwrap_or_else(|e| panic!("{e:#}\n{module}"));
        verify(&text);
        // Every bound is a constant, so the count is exact.
        assert_eq!(operations(&text), additions, "{program}:\n{module}");
        let inputs: Vec<&Value> = inputs.iter().collect();
        let results = run_in_process(&module, &inputs, returned.len());
        for (result, value) in results.iter().zip(&returned) {
            let found = result.to_f32().unwrap();
            assert_eq!(found, values[value], "{program}:\n{module}");
        }
        nothing_leaked(&inputs, &results);
        drop(results);

        // The same once unrolled, with an addition left for each that ran.
        let unrolled = passes::optimized(&module, OptManager::default());
        assert!(!unrolled.contains("scf.for"), "{program}:\n{unrolled}");
        let results = run_in_process(&unrolled, &inputs, returned.len());
        for (result, value) in results.iter().zip(&returned) {
            let found = result.to_f32().unwrap();
            assert_eq!(found, values[value], "{program}:\n{unrolled}");
        }
        nothing_leaked(&inputs, &results);
    }
    assert!(looped > 200, "only {looped} loops");
}

#[test]
fn rejects_bad_loops() {
    let replaced = |from: &str, to: &str| LOOP.replace(from, to);
    let cases = [
        (
            replaced("value = 1 : index", "value = 0 : index"),
            "constant above zero",
        ),
        (
            replaced("%lower, %upper, %step", "%lower, %arg0, %step"),
            "not a number",
        ),
        (
            replaced(
                "value = 3 : index} : () -> index",
                "value = 3 : i64} : () -> i64",
            ),
            "is not an index",
        ),
        (
            replaced(
                "\"scf.yield\"(%1) : (tensor<2xf32>)",
                "\"scf.yield\"(%t) : (tensor<1xi64>)",
            ),
            "of each type the loop carries",
        ),
        (
            replaced("\"scf.yield\"(%1)", "\"scf.yield\"(%n)"),
            "is a number, not a tensor",
        ),
        (
            replaced("\"func.return\"(%0)", "\"func.return\"(%1)"),
            "used before it is defined",
        ),
        (
            replaced("      \"scf.yield\"(%1) : (tensor<2xf32>) -> ()\n", ""),
            "must end with scf.yield",
        ),
        (
            replaced("\"scf.yield\"(%1)", "\"func.return\"(%1)"),
            "cannot return",
        ),
        (
            replaced(
                "    \"func.return\"",
                "    \"scf.yield\"() : () -> ()\n    \"func.return\"",
            ),
            "outside a loop",
        ),
        (
            replaced("}) : (index", "}) {unsignedCmp} : (index"),
            "takes no attributes",
        ),
        (
            replaced(
                "-> (tensor<2xf32>)\n    \"func",
                "-> (tensor<3xf32>)\n    \"func",
            ),
            "differ from those its block takes",
        ),
        (
            replaced("%a: tensor<2xf32>)", "%a: index)"),
            "only tensors can be carried",
        ),
        (
            replaced("%i: index, %a: tensor<2xf32>", "%i: index"),
            "the block takes as many",
        ),
        (
            replaced("%i: index", "%i: i64"),
            "the counter must be an index",
        ),
        (
            replaced("%1 = \"runtime.add\"", "%t = \"runtime.add\""),
            "%t is defined twice",
        ),
        (
            replaced("%i: index, %a", "%arg0: index, %a"),
            "%arg0 is defined twice",
        ),
        (
            replaced(
                "(%n) : (i64) -> tensor<1xi64>",
                "(%i) : (index) -> tensor<1xi64>",
            ),
            "only a vector of i64",
        ),
        (
            replaced("(index) -> i64", "(index) -> index"),
            "between index and i64",
        ),
        (
            replaced("\"scf.for\"", "\"scf.while\""),
            "only scf.for can be lowered",
        ),
    ];
    for (bad, reason) in cases {
        assert_ne!(bad, LOOP, "{reason}");
        let error = format!("{:#}", lower_text(&bad).unwrap_err());
        assert!(error.contains(reason), "{reason}: {error}");
    }
    // On the GPU, no loop can run.
    let marked = replaced(
        "  func.func @main_graph",
        "  func.func private @wgpu_0(%arg0: tensor<2xf32>) -> (tensor<2xf32>) attributes {runtime.target = \"wgpu\"} {\n    %0 = \"scf.for\"(%arg0) ({\n    ^bb0:\n      \"scf.yield\"() : () -> ()\n    }) : (tensor<2xf32>) -> tensor<2xf32>\n    \"func.return\"(%0) : (tensor<2xf32>) -> ()\n  }\n  func.func @main_graph",
    );
    let error = format!("{:#}", lower_for(&marked, true).unwrap_err());
    assert!(error.contains("a loop cannot run on the GPU"), "{error}");
}
