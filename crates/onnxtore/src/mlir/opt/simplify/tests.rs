use super::*;

/// A module of one function of `%arg0`, running `lines` and returning
/// `returned`, all of type `r#type`.
fn module(r#type: &str, lines: &[String], returned: &[&str]) -> Module {
    let types = vec![r#type; returned.len()].join(", ");
    let text = format!(
        "module {{\n  func.func @main_graph(%arg0: {type}) -> ({types}) {{\n    {}\n    \
         \"func.return\"({}) : ({types}) -> ()\n  }}\n}}\n",
        lines.join("\n    "),
        returned.join(", "),
    );
    Module::parse(&text).unwrap()
}

const FLOATS: &str = "tensor<?x4xf32>";

fn cast(result: &str, operand: &str, from: &str, to: &str) -> String {
    let element = element(to).unwrap();
    format!("{result} = \"runtime.cast\"({operand}) {{dtype = {element}}} : ({from}) -> {to}")
}

fn unary(result: &str, name: &str, operand: &str) -> String {
    format!("{result} = \"runtime.{name}\"({operand}) : ({FLOATS}) -> {FLOATS}")
}

fn constant(result: &str, value: &str, r#type: &str) -> String {
    format!("{result} = \"runtime.constant\"() {{value = dense<{value}> : {type}}} : () -> {type}")
}

fn binary(result: &str, name: &str, operands: [&str; 2], types: [&str; 2]) -> String {
    format!(
        "{result} = \"runtime.{name}\"({}) : ({}) -> {FLOATS}",
        operands.join(", "),
        types.join(", ")
    )
}

/// Runs the pass, and says whether it changed the module.
fn run(module: &mut Module) -> bool {
    Simplify.run(module, &mut OptContext::new(false)).unwrap()
}

#[test]
fn removes_casts_to_the_type_the_operand_has() {
    let mut found = module(
        FLOATS,
        &[
            cast("%0", "%arg0", FLOATS, FLOATS),
            // One after another.
            cast("%1", "%0", FLOATS, FLOATS),
            binary("%2", "add", ["%1", "%0"], [FLOATS, FLOATS]),
        ],
        &["%2"],
    );
    assert!(run(&mut found));
    let expected = module(
        FLOATS,
        &[binary("%2", "add", ["%arg0", "%arg0"], [FLOATS, FLOATS])],
        &["%2"],
    );
    assert_eq!(found.to_string(), expected.to_string());
}

#[test]
fn keeps_casts_that_change_the_type_or_are_returned() {
    let halves = "tensor<?x4xf16>";
    let unknown = "tensor<*x!runtime.unknown>";
    let lines = [
        cast("%0", "%arg0", FLOATS, halves),
        cast("%1", "%0", halves, FLOATS),
        // The types are spelled alike, but not that of the target.
        format!("%2 = \"runtime.cast\"(%1) {{dtype = f32}} : ({unknown}) -> {unknown}"),
        cast("%3", "%arg0", FLOATS, FLOATS),
        unary("%4", "neg", "%1"),
    ];
    let before = module(FLOATS, &lines, &["%3", "%4"]);
    let mut found = before.clone();
    assert!(!run(&mut found));
    assert_eq!(found, before);
}

#[test]
fn squares_by_multiplying() {
    let scalar = "tensor<f32>";
    let mut found = module(
        FLOATS,
        &[
            constant("%0", "\"0x00000040\"", scalar),
            constant("%1", "\"0x0200000000000000\"", "tensor<i64>"),
            binary("%2", "powf", ["%arg0", "%0"], [FLOATS, scalar]),
            binary("%3", "powf", ["%2", "%1"], [FLOATS, "tensor<i64>"]),
            binary("%4", "powf", ["%3", "%0"], [FLOATS, scalar]),
            // The second constant is still read by this.
            format!("%5 = \"runtime.add\"(%4, %1) : ({FLOATS}, tensor<i64>) -> {FLOATS}"),
        ],
        &["%5"],
    );
    assert!(run(&mut found));
    let expected = module(
        FLOATS,
        &[
            constant("%1", "\"0x0200000000000000\"", "tensor<i64>"),
            binary("%2", "mul", ["%arg0", "%arg0"], [FLOATS, FLOATS]),
            binary("%3", "mul", ["%2", "%2"], [FLOATS, FLOATS]),
            binary("%4", "mul", ["%3", "%3"], [FLOATS, FLOATS]),
            format!("%5 = \"runtime.add\"(%4, %1) : ({FLOATS}, tensor<i64>) -> {FLOATS}"),
        ],
        &["%5"],
    );
    assert_eq!(found.to_string(), expected.to_string());
}

#[test]
fn keeps_other_powers() {
    let scalar = "tensor<f32>";
    let list = "tensor<1xf32>";
    let integers = "tensor<?x4xi64>";
    let lines = [
        constant("%0", "\"0x00004040\"", scalar),
        constant("%1", "\"0x00000040\"", list),
        constant("%2", "\"0x00000040\"", scalar),
        // Three, a two that has a dimension, a base that is not a constant two,
        // and integers.
        binary("%3", "powf", ["%arg0", "%0"], [FLOATS, scalar]),
        binary("%4", "powf", ["%3", "%1"], [FLOATS, list]),
        binary("%5", "powf", ["%2", "%4"], [scalar, FLOATS]),
        format!("%6 = \"runtime.cast\"(%5) {{dtype = i64}} : ({FLOATS}) -> {integers}"),
        format!("%7 = \"runtime.powf\"(%6, %2) : ({integers}, {scalar}) -> {integers}"),
        cast("%8", "%7", integers, FLOATS),
    ];
    let before = module(FLOATS, &lines, &["%8"]);
    let mut found = before.clone();
    assert!(!run(&mut found));
    assert_eq!(found, before);
}
