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
        binary("%4", "add", ["%1", "%2"], [FLOATS, unknown]),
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

/// A module of one function of `%a`, of 2 rows, `%b`, of 3, and `%i`, running
/// `lines` and returning `returned`, each of the type given with it.
fn rows(lines: &[String], returned: &[(&str, &str)]) -> Module {
    let (values, types): (Vec<&str>, Vec<&str>) = returned.iter().copied().unzip();
    let (values, types) = (values.join(", "), types.join(", "));
    let text = format!(
        "module {{\n  func.func private @note(tensor<2x4xf32>) -> ()\n  \
         func.func @main_graph(%a: tensor<2x4xf32>, %b: tensor<3x4xf32>, %i: tensor<1xi64>) \
         -> ({types}) {{\n    {}\n    \"func.return\"({values}) : ({types}) -> ()\n  }}\n}}\n",
        lines.join("\n    "),
    );
    Module::parse(&text).unwrap()
}

/// A constant vector of `values`.
fn indices(result: &str, values: &[i64]) -> String {
    let bytes: String = values
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .map(|byte| format!("{byte:02X}"))
        .collect();
    let r#type = format!("tensor<{}xi64>", values.len());
    constant(result, &format!("\"0x{bytes}\""), &r#type)
}

fn cat(result: &str, parts: [(&str, &str); 2], axis: i64, to: &str) -> String {
    format!(
        "{result} = \"runtime.cat\"({}, {}) {{axis = {axis} : i64}} : ({}, {}) -> {to}",
        parts[0].0, parts[1].0, parts[0].1, parts[1].1
    )
}

fn take(result: &str, input: (&str, &str), indices: (&str, i64), axis: i64, to: &str) -> String {
    let (indices, count) = indices;
    format!(
        "{result} = \"runtime.take\"({}, {indices}) {{axis = {axis} : i64}} : ({}, tensor<{count}xi64>) -> {to}",
        input.0, input.1
    )
}

const A: (&str, &str) = ("%a", "tensor<2x4xf32>");
const B: (&str, &str) = ("%b", "tensor<3x4xf32>");
const BOTH: &str = "tensor<5x4xf32>";
const ONE: &str = "tensor<1x4xf32>";
const TWO: &str = "tensor<2x4xf32>";

#[test]
fn takes_from_the_part_of_a_cat_holding_the_indices() {
    let lines = [
        cat("%0", [A, B], 0, BOTH),
        // Rows of the second part, one counted from the end.
        indices("%1", &[3, -1]),
        take("%2", ("%0", BOTH), ("%1", 2), 0, TWO),
        // Of the first part, whose rows keep their numbers, the axis counted
        // from the end.
        indices("%3", &[1]),
        take("%4", ("%0", BOTH), ("%3", 1), -2, ONE),
        // Of a part which is a `cat` of its own.
        cat("%5", [("%0", BOTH), A], 0, "tensor<7x4xf32>"),
        indices("%6", &[4]),
        take("%7", ("%5", "tensor<7x4xf32>"), ("%6", 1), 0, ONE),
    ];
    let mut found = rows(&lines, &[("%2", TWO), ("%4", ONE), ("%7", ONE)]);
    assert!(run(&mut found));
    let expected = rows(
        &[
            indices("%_1.part", &[1, 2]),
            take("%2", B, ("%_1.part", 2), 0, TWO),
            indices("%3", &[1]),
            take("%4", A, ("%3", 1), -2, ONE),
            indices("%_6.part", &[2]),
            take("%7", B, ("%_6.part", 1), 0, ONE),
        ],
        &[("%2", TWO), ("%4", ONE), ("%7", ONE)],
    );
    assert_eq!(found.to_string(), expected.to_string());
}

#[test]
fn keeps_takes_no_one_part_answers() {
    let wide = "tensor<2x8xf32>";
    let some = "tensor<?x4xf32>";
    let lines = [
        cat("%0", [A, B], 0, BOTH),
        // Rows of both parts, one past the end, and ones not known.
        indices("%1", &[1, 2]),
        take("%2", ("%0", BOTH), ("%1", 2), 0, TWO),
        indices("%3", &[5]),
        take("%4", ("%0", BOTH), ("%3", 1), 0, ONE),
        take("%5", ("%0", BOTH), ("%i", 1), 0, ONE),
        // Along another axis than the parts are put together.
        cat("%6", [A, A], 1, wide),
        indices("%7", &[0]),
        take("%8", ("%6", wide), ("%7", 1), 0, "tensor<1x8xf32>"),
        // After a part of a size not known.
        format!("%9 = \"runtime.neg\"(%a) : ({TWO}) -> {some}"),
        cat("%10", [("%9", some), B], 0, some),
        indices("%11", &[3]),
        take("%12", ("%10", some), ("%11", 1), 0, ONE),
    ];
    let returned = [
        ("%2", TWO),
        ("%4", ONE),
        ("%5", ONE),
        ("%8", "tensor<1x8xf32>"),
        ("%12", ONE),
    ];
    let before = rows(&lines, &returned);
    let mut found = before.clone();
    assert!(!run(&mut found));
    assert_eq!(found, before);
}

#[test]
fn removes_what_nothing_reads() {
    let neg = |result: &str, operand: &str| {
        format!("{result} = \"runtime.neg\"({operand}) : ({TWO}) -> {TWO}")
    };
    let call = "\"func.call\"(%2) {callee = @note} : (tensor<2x4xf32>) -> ()".to_string();
    let looped = |block: &[String]| {
        format!(
            "\"test.loop\"(%a) ({{\n      {}\n    }}) : ({TWO}) -> ()",
            block.join("\n      ")
        )
    };
    let yielded = "\"test.yield\"(%5) : (tensor<2x4xf32>) -> ()".to_string();
    let lines = [
        // One read by the next, which nothing reads.
        neg("%0", "%a"),
        neg("%1", "%0"),
        // One a call is given.
        neg("%2", "%a"),
        call.clone(),
        // One read in a block, and one made there for nothing.
        neg("%3", "%a"),
        looped(&[neg("%4", "%3"), neg("%5", "%3"), yielded.clone()]),
    ];
    let mut found = rows(&lines, &[("%a", TWO)]);
    assert!(run(&mut found));
    let expected = rows(
        &[
            neg("%2", "%a"),
            call,
            neg("%3", "%a"),
            looped(&[neg("%5", "%3"), yielded]),
        ],
        &[("%a", TWO)],
    );
    assert_eq!(found.to_string(), expected.to_string());
    assert!(!run(&mut found));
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
