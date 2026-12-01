use std::collections::hash_map::DefaultHasher;
use std::fs;
use std::hash::{Hash, Hasher};

use super::*;
use crate::mlir::lowerings::runtime2llvm;

const T: &str = "tensor<4x4xf32>";

/// An operation by its result, its mnemonic and the values it reads.
type Line<'a> = (&'a str, &'a str, &'a [&'a str]);

/// A model of `lines` returning `returned`, taking `%a`, `%b` and `%c`.
fn module(lines: &[Line], returned: &[&str]) -> String {
    let types = |count: usize| vec![T; count].join(", ");
    let mut text = format!(
        "module {{\n  func.func @main_graph(%a: {T}, %b: {T}, %c: {T}) -> ({}) {{\n",
        types(returned.len())
    );
    for (result, name, operands) in lines {
        text += &format!(
            "    {result} = \"runtime.{name}\"({}) : ({}) -> {T}\n",
            operands.join(", "),
            types(operands.len())
        );
    }
    text += &format!(
        "    \"func.return\"({}) : ({}) -> ()\n  }}\n}}\n",
        returned.join(", "),
        types(returned.len())
    );
    text
}

/// Runs the pass; returns the module, what it printed, and whether it says it
/// modified the module.
fn outline(text: &str) -> (Module, String, bool) {
    let mut module = Module::parse(text).unwrap();
    let mut context = OptContext::new(true);
    let modified = Outline.run(&mut module, &mut context).unwrap();
    (module, context.output().to_string(), modified)
}

fn mnemonic(op: &Operation) -> &str {
    op.name.trim_start_matches("runtime.")
}

/// The operations of a function, without its return.
fn body(function: &Function) -> Vec<&str> {
    let operations = &function.operations[..function.operations.len() - 1];
    operations.iter().map(mnemonic).collect()
}

/// The model's operations, calls as `results = @callee(operands)`.
fn main_graph(module: &Module) -> Vec<String> {
    let operations = &module.function.operations;
    operations[..operations.len() - 1]
        .iter()
        .map(|op| {
            let results = op.results.join(", ");
            match op.name.as_str() {
                "func.call" => {
                    let callee = op.attributes[0].value.as_deref().unwrap();
                    format!("{results} = {callee}({})", op.operands.join(", "))
                }
                _ => format!("{results} = {}", mnemonic(op)),
            }
        })
        .collect()
}

#[test]
fn moves_a_product_with_what_is_before_and_after() {
    let text = module(
        &[
            ("%0", "mul", &["%a", "%b"]),
            ("%1", "add", &["%0", "%a"]),
            ("%2", "matmul", &["%1", "%c"]),
            ("%3", "add", &["%2", "%b"]),
        ],
        &["%3"],
    );
    let (result, printed, modified) = outline(&text);
    assert!(modified);
    let expected = r#"module {
  func.func private @wgpu_0(%arg0: T, %arg1: T, %arg2: T) -> (T) attributes {runtime.target = "wgpu"} {
    %0 = "runtime.mul"(%arg0, %arg1) : (T, T) -> T
    %1 = "runtime.add"(%0, %arg0) : (T, T) -> T
    %2 = "runtime.matmul"(%1, %arg2) : (T, T) -> T
    %3 = "runtime.add"(%2, %arg1) : (T, T) -> T
    "func.return"(%3) : (T) -> ()
  }
  func.func @main_graph(%a: T, %b: T, %c: T) -> (T) {
    %3 = "func.call"(%a, %b, %c) {callee = @wgpu_0} : (T, T, T) -> T
    "func.return"(%3) : (T) -> ()
  }
}
"#
    .replace('T', T);
    assert_eq!(result.to_string(), expected);
    assert!(
        printed.contains("4 operations moved: 1 calls of 1 new functions"),
        "{printed}"
    );
    assert!(printed.contains("@wgpu_0: runtime.mul"), "{printed}");
}

#[test]
fn leaves_outside_what_is_also_read_outside() {
    let (result, ..) = outline(&module(
        &[
            // Read by the product and by the sine.
            ("%0", "sqrt", &["%a"]),
            ("%1", "matmul", &["%0", "%b"]),
            ("%2", "sin", &["%0"]),
        ],
        &["%1", "%2"],
    ));
    assert_eq!(body(&result.callees[0]), ["matmul"]);
    assert_eq!(
        main_graph(&result),
        ["%0 = sqrt", "%1 = @wgpu_0(%0, %b)", "%2 = sin"]
    );
}

#[test]
fn takes_every_reader_of_a_value_or_none() {
    let (result, ..) = outline(&module(
        &[
            ("%0", "matmul", &["%a", "%b"]),
            ("%1", "relu", &["%0"]),
            ("%2", "sin", &["%0"]),
        ],
        &["%1", "%2"],
    ));
    assert_eq!(body(&result.callees[0]), ["matmul"]);
    // What is returned stays to be returned.
    let (result, ..) = outline(&module(
        &[("%0", "matmul", &["%a", "%b"]), ("%1", "relu", &["%0"])],
        &["%0", "%1"],
    ));
    assert_eq!(body(&result.callees[0]), ["matmul"]);
}

#[test]
fn joins_products_that_read_one_another() {
    // A gated block: `x * sigmoid(x)` of one product, times another, into a
    // third.
    let (result, ..) = outline(&module(
        &[
            ("%0", "matmul", &["%a", "%b"]),
            ("%1", "sigmoid", &["%0"]),
            ("%2", "mul", &["%0", "%1"]),
            ("%3", "matmul", &["%a", "%c"]),
            ("%4", "mul", &["%2", "%3"]),
            ("%5", "matmul", &["%4", "%c"]),
        ],
        &["%5"],
    ));
    assert_eq!(
        body(&result.callees[0]),
        ["matmul", "sigmoid", "mul", "matmul", "mul", "matmul"]
    );
    assert_eq!(main_graph(&result), ["%5 = @wgpu_0(%a, %b, %c)"]);
}

#[test]
fn grows_again_once_joined() {
    // The `neg` is read by both products' clusters, so only joined do they take
    // it in.
    let (result, ..) = outline(&module(
        &[
            ("%0", "neg", &["%a"]),
            ("%1", "matmul", &["%0", "%b"]),
            ("%2", "add", &["%1", "%0"]),
            ("%3", "matmul", &["%2", "%0"]),
        ],
        &["%3"],
    ));
    assert_eq!(body(&result.callees[0]), ["neg", "matmul", "add", "matmul"]);
    assert_eq!(main_graph(&result), ["%3 = @wgpu_0(%a, %b)"]);
}

#[test]
fn joins_products_that_do_not_need_one_another() {
    // Three projections of one input, as attention has, sharing nothing else.
    let (result, ..) = outline(&module(
        &[
            ("%0", "matmul", &["%a", "%b"]),
            ("%1", "matmul", &["%a", "%c"]),
            ("%2", "matmul", &["%b", "%c"]),
        ],
        &["%0", "%1", "%2"],
    ));
    assert_eq!(body(&result.callees[0]), ["matmul", "matmul", "matmul"]);
    assert_eq!(main_graph(&result), ["%0, %1, %2 = @wgpu_0(%a, %b, %c)"]);
}

#[test]
fn takes_in_what_only_the_joined_clusters_read() {
    let (result, ..) = outline(&module(
        &[
            ("%0", "neg", &["%a"]),
            ("%1", "matmul", &["%0", "%b"]),
            ("%2", "matmul", &["%0", "%c"]),
        ],
        &["%1", "%2"],
    ));
    assert_eq!(body(&result.callees[0]), ["neg", "matmul", "matmul"]);
    assert_eq!(main_graph(&result), ["%1, %2 = @wgpu_0(%a, %b, %c)"]);
}

#[test]
fn makes_one_call_for_each_level() {
    // The second product needs what the CPU makes of the first; the third does
    // not, though it comes after.
    let (result, ..) = outline(&module(
        &[
            ("%0", "matmul", &["%a", "%b"]),
            ("%1", "sin", &["%0"]),
            ("%2", "matmul", &["%1", "%c"]),
            ("%3", "matmul", &["%a", "%c"]),
        ],
        &["%2", "%3"],
    ));
    assert_eq!(
        main_graph(&result),
        [
            "%0, %3 = @wgpu_0(%a, %b, %c)",
            "%1 = sin",
            "%2 = @wgpu_1(%1, %c)"
        ]
    );
}

#[test]
fn keeps_apart_products_with_something_else_between() {
    // The second product reads the first, but also what the CPU makes of it.
    let (result, ..) = outline(&module(
        &[
            ("%0", "matmul", &["%a", "%b"]),
            ("%1", "sin", &["%0"]),
            ("%2", "matmul", &["%0", "%1"]),
        ],
        &["%2"],
    ));
    assert_eq!(
        main_graph(&result),
        ["%0 = @wgpu_0(%a, %b)", "%1 = sin", "%2 = @wgpu_0(%0, %1)"]
    );
}

#[test]
fn never_makes_a_cycle() {
    // Adding the last operation would need the sine both before and after.
    let (result, ..) = outline(&module(
        &[
            ("%0", "matmul", &["%a", "%b"]),
            ("%1", "relu", &["%0"]),
            ("%2", "neg", &["%0"]),
            ("%3", "sin", &["%1"]),
            ("%4", "add", &["%2", "%3"]),
        ],
        &["%4"],
    ));
    assert_eq!(body(&result.callees[0]), ["matmul", "relu", "neg"]);
    assert_eq!(
        main_graph(&result),
        ["%1, %2 = @wgpu_0(%a, %b)", "%3 = sin", "%4 = add"]
    );
}

#[test]
fn keeps_the_calls_to_host_functions_in_order() {
    // The second call needs nothing, and the product both depend on waits for
    // the sine after it.
    let text = r#"module {
  func.func private @first(T) -> ()
  func.func private @second() -> ()
  func.func @main_graph(%a: T, %b: T, %c: T) -> (T) {
    %0 = "runtime.matmul"(%a, %b) : (T, T) -> T
    "func.call"(%0) {callee = @first} : (T) -> ()
    "func.call"() {callee = @second} : () -> ()
    %1 = "runtime.sin"(%a) : (T) -> T
    %2 = "runtime.matmul"(%1, %c) : (T, T) -> T
    "func.return"(%2) : (T) -> ()
  }
}
"#
    .replace('T', T);
    let (result, ..) = outline(&text);
    assert_eq!(
        main_graph(&result),
        [
            "%1 = sin",
            "%0, %2 = @wgpu_0(%a, %b, %1, %c)",
            " = @first(%0)",
            " = @second()"
        ]
    );
}

#[test]
fn shares_a_function_between_equal_clusters() {
    let (result, printed, _) = outline(&module(
        &[
            ("%0", "matmul", &["%a", "%b"]),
            ("%1", "relu", &["%0"]),
            ("%2", "sin", &["%1"]),
            ("%3", "matmul", &["%2", "%c"]),
            ("%4", "relu", &["%3"]),
            ("%5", "sin", &["%4"]),
            // Not the same body.
            ("%6", "matmul", &["%5", "%c"]),
            ("%7", "neg", &["%6"]),
        ],
        &["%7"],
    ));
    let names: Vec<_> = result.callees.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, ["wgpu_0", "wgpu_1"]);
    assert_eq!(
        main_graph(&result),
        [
            "%1 = @wgpu_0(%a, %b)",
            "%2 = sin",
            "%4 = @wgpu_0(%2, %c)",
            "%5 = sin",
            "%7 = @wgpu_1(%5, %c)",
        ]
    );
    assert!(
        printed.contains("6 operations moved: 3 calls of 2 new functions"),
        "{printed}"
    );
}

#[test]
fn leaves_a_module_with_nothing_to_move() {
    let unread = module(&[("%0", "matmul", &["%a", "%b"])], &["%a"]);
    let no_product = module(&[("%0", "relu", &["%a"])], &["%0"]);
    let other_type = module(&[("%0", "matmul", &["%a", "%b"])], &["%0"]).replace("f32", "f16");
    for text in [unread, no_product, other_type] {
        let (result, printed, modified) = outline(&text);
        assert!(!modified);
        assert_eq!(result.to_string(), text);
        assert!(printed.contains("no matrix product"), "{printed}");
    }
}

#[test]
fn does_not_reuse_a_taken_name_nor_move_anything_twice() {
    let text = module(&[("%0", "matmul", &["%a", "%b"])], &["%0"]);
    let (mut result, ..) = outline(&text.replace("@main_graph", "@wgpu_0"));
    assert_eq!(result.callees[0].name, "wgpu_1");
    let before = result.clone();
    assert!(
        !Outline
            .run(&mut result, &mut OptContext::new(false))
            .unwrap()
    );
    assert_eq!(result, before);
}

#[test]
fn takes_only_indices_following_one_another_to_the_gpu() {
    // A product, of whose result a row or two are then taken.
    let moved = |values: &[i64]| {
        let bytes: String = values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .map(|byte| format!("{byte:02X}"))
            .collect();
        let indices = format!("tensor<{}xi64>", values.len());
        let text = format!(
            "module {{\n  func.func @main_graph(%a: {T}) -> ({T}) {{\n    \
             %i = \"runtime.constant\"() {{value = dense<\"0x{bytes}\"> : {indices}}} : () -> {indices}\n    \
             %0 = \"runtime.matmul\"(%a, %a) : ({T}, {T}) -> {T}\n    \
             %1 = \"runtime.take\"(%0, %i) {{axis = 0 : i64}} : ({T}, {indices}) -> {T}\n    \
             \"func.return\"(%1) : ({T}) -> ()\n  }}\n}}\n"
        );
        let (module, ..) = outline(&text);
        body(&module.callees[0]).contains(&"take")
    };
    assert!(moved(&[1, 2]));
    assert!(moved(&[-2, -1]));
    assert!(moved(&[3]));
    // Apart, backwards, or from the end on to the start.
    assert!(!moved(&[0, 2]));
    assert!(!moved(&[2, 1]));
    assert!(!moved(&[-1, 0]));
}

/// What the model returns, as expressions of its arguments: calls are followed,
/// and every value must be defined before it is read.
fn meaning(module: &Module, function: &Function, arguments: &[u64]) -> Vec<u64> {
    let mut values: HashMap<&str, u64> = function
        .arguments
        .iter()
        .map(|a| a.id.as_str())
        .zip(arguments.iter().copied())
        .collect();
    assert_eq!(values.len(), arguments.len());
    for op in &function.operations {
        let read: Vec<u64> = op.operands.iter().map(|o| values[o.as_str()]).collect();
        let results = match op.name.as_str() {
            "func.return" => return read,
            "func.call" => {
                let callee = op.attributes[0].value.as_deref().unwrap();
                let callee = module
                    .callees
                    .iter()
                    .find(|f| format!("@{}", f.name) == callee)
                    .unwrap();
                meaning(module, callee, &read)
            }
            name => {
                let mut hasher = DefaultHasher::new();
                (name, &read).hash(&mut hasher);
                vec![hasher.finish()]
            }
        };
        assert_eq!(results.len(), op.results.len());
        values.extend(op.results.iter().map(String::as_str).zip(results));
    }
    panic!("{} never returns", function.name)
}

/// For each call of the function, the most calls on a chain of values leading to
/// it.
fn call_levels(function: &Function) -> Vec<usize> {
    // For each value, the level a call reading it would at least have.
    let mut below: HashMap<&str, usize> = HashMap::new();
    let mut levels = Vec::new();
    for op in &function.operations {
        let level = op
            .operands
            .iter()
            .map(|o| below.get(o.as_str()).copied().unwrap_or(0))
            .max()
            .unwrap_or(0);
        let call = op.name == "func.call";
        if call {
            levels.push(level);
        }
        for result in &op.results {
            below.insert(result, level + usize::from(call));
        }
    }
    levels
}

/// A random model: the same one for the same seed.
fn random_module(seed: u64) -> String {
    // A linear congruential generator is plenty here.
    let mut state = seed;
    let mut below = move |limit: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        usize::try_from(state >> 33).unwrap() % limit
    };
    let mut values: Vec<String> = ["%a", "%b", "%c"].map(String::from).to_vec();
    let mut lines = Vec::new();
    for index in 0..30 {
        let (name, arity) = [
            ("matmul", 2),
            ("add", 2),
            ("mul", 2),
            ("relu", 1),
            ("sigmoid", 1),
            ("neg", 1),
            ("sin", 1),
        ][below(7)];
        // Mostly recent values, which makes chains and diamonds.
        let operands: Vec<String> = (0..arity)
            .map(|_| {
                let window = if below(5) == 0 {
                    values.len()
                } else {
                    4.min(values.len())
                };
                values[values.len() - 1 - below(window)].clone()
            })
            .collect();
        let result = format!("%{index}");
        lines.push((result.clone(), name, operands));
        values.push(result);
    }
    let returned: Vec<&str> = (0..1 + below(3))
        .map(|_| values[3 + below(values.len() - 3)].as_str())
        .collect();
    let operands: Vec<Vec<&str>> = lines
        .iter()
        .map(|(_, _, o)| o.iter().map(String::as_str).collect())
        .collect();
    let lines: Vec<Line> = lines
        .iter()
        .zip(&operands)
        .map(|((result, name, _), operands)| (result.as_str(), *name, operands.as_slice()))
        .collect();
    module(&lines, &returned)
}

#[test]
fn keeps_the_meaning_of_random_models() {
    let folder = std::env::temp_dir().join(format!("onnxtore-outline-{}", std::process::id()));
    fs::create_dir_all(&folder).unwrap();
    let path = folder.join("m.runtime.opt.mlir");
    let (mut moved, mut calls, mut outputs, mut shared, mut joined) = (0, 0, 0, 0, 0);
    for seed in 0..1000 {
        let text = random_module(seed);
        let before = Module::parse(&text).unwrap();
        let (after, _, _) = outline(&text);
        let arguments = [1, 2, 3];
        assert_eq!(
            meaning(&after, &after.function, &arguments),
            meaning(&before, &before.function, &arguments),
            "seed {seed}:\n{after}"
        );
        for callee in &after.callees {
            let list = body(callee);
            let products = list.iter().filter(|name| **name == "matmul").count();
            assert!(products >= 1, "seed {seed}:\n{after}");
            joined += usize::from(products > 1);
            assert!(!list.contains(&"sin"), "seed {seed}:\n{after}");
            moved += list.len();
            outputs = outputs.max(callee.results.len());
        }
        let made = main_graph(&after)
            .iter()
            .filter(|line| line.contains('@'))
            .count();
        // No two calls could be one: each is of a level of its own.
        let levels = call_levels(&after.function);
        assert_eq!(levels.len(), made, "seed {seed}:\n{after}");
        let distinct: HashSet<usize> = levels.into_iter().collect();
        assert_eq!(distinct.len(), made, "seed {seed}:\n{after}");
        calls += made;
        shared += made - after.callees.len();
        // The module reads back as written, and the lowering accepts it.
        let written = after.to_string();
        assert_eq!(Module::parse(&written).unwrap(), after, "seed {seed}");
        if seed % 20 == 0 {
            fs::write(&path, &written).unwrap();
            runtime2llvm::lower(&path, true, &|_| ())
                .unwrap_or_else(|e| panic!("{e:#}\n{written}"));
        }
    }
    // The models are varied enough to have exercised the pass.
    assert!(
        calls > 500 && moved > 2 * calls,
        "{calls} calls, {moved} moved"
    );
    assert!(
        outputs > 1 && shared > 0 && joined > 100,
        "{outputs} outputs, {shared} shared, {joined} joined"
    );
    fs::remove_dir_all(folder).unwrap();
}
