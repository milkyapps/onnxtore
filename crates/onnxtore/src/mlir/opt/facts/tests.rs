use super::*;
use crate::mlir::ast::Module;

/// The lowest `f32` and zero, as a constant writes them.
const LOW: &str = "FFFF7FFF";
const NOTHING: &str = "00000000";

/// A function declaring `attributes`, of `%q`, 2 by 3 by 4, and `%k`, 4 by 3,
/// whose scores are added to a mask hiding what is after each of 3 positions.
fn module(attributes: &str, lines: &[&str]) -> Module {
    let mask = [
        [NOTHING, LOW, LOW],
        [NOTHING, NOTHING, LOW],
        [NOTHING, NOTHING, NOTHING],
    ]
    .concat()
    .concat();
    let text = format!(
        "module {{\n  func.func @main_graph(%q: tensor<2x3x4xf32>, %k: tensor<4x3xf32>) -> (){attributes} {{\n    \
         %mask = \"runtime.constant\"() {{value = dense<\"0x{mask}\"> : tensor<3x3xf32>}} : () -> tensor<3x3xf32>\n    \
         %s = \"runtime.matmul\"(%q, %k) : (tensor<2x3x4xf32>, tensor<4x3xf32>) -> tensor<2x3x3xf32>\n    \
         %a = \"runtime.add\"(%s, %mask) : (tensor<2x3x3xf32>, tensor<3x3xf32>) -> tensor<2x3x3xf32>\n    \
         %p = \"runtime.softmax\"(%a) {{axis = -1 : i64}} : (tensor<2x3x3xf32>) -> tensor<2x3x3xf32>\n    \
         {}\n    \"func.return\"() : () -> ()\n  }}\n}}\n",
        lines.join("\n    "),
    );
    Module::parse(&text).unwrap()
}

const DECLARED: &str = " attributes {runtime.assume_finite}";

/// The facts of the elements of a value of `dims`, in order.
fn of(facts: &Facts, dims: &[usize]) -> Vec<Fact> {
    places(dims, dims.iter().product())
        .map(|place| facts.get(&place))
        .collect()
}

#[test]
fn a_softmax_weighs_nothing_where_the_mask_hides() {
    use Fact::{Low as L, Ordinary as O, Zero as Z};
    let module = module(DECLARED, &[]);
    let found = analyze(&module.function);
    let hidden = [Z, L, L, Z, Z, L, Z, Z, Z];
    assert_eq!(of(&found["%mask"], &[3, 3]), hidden);
    // The sum is alike for both of the first dimension.
    let sum = [O, L, L, O, O, L, O, O, O];
    assert_eq!(of(&found["%a"], &[2, 3, 3]), [sum, sum].concat());
    assert_eq!(found["%a"].count(L), (3, 9));
    let weights = [O, Z, Z, O, O, Z, O, O, O];
    assert_eq!(of(&found["%p"], &[2, 3, 3]), [weights, weights].concat());
    // Nothing is claimed of what the function is given.
    assert!(!found.contains_key("%q"));
}

#[test]
fn claims_nothing_of_a_function_that_declares_nothing() {
    assert!(analyze(&module("", &[]).function).is_empty());
}

#[test]
fn follows_the_elements_moved() {
    use Fact::{Ordinary as O, Zero as Z};
    let constant = |name: &str, value: i64| {
        let bytes: String = value
            .to_le_bytes()
            .iter()
            .map(|b| format!("{b:02X}"))
            .collect();
        format!(
            "%{name} = \"runtime.constant\"() {{value = dense<\"0x{bytes}\"> : tensor<1xi64>}} : () -> tensor<1xi64>"
        )
    };
    let lines = [
        constant("one", 1),
        constant("two", 2),
        "%none = \"runtime.none\"() : () -> none".into(),
        // The second of the positions, then the weights the other way round.
        "%row = \"runtime.slice\"(%p, %one, %two, %one, %none) : (tensor<2x3x3xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, none) -> tensor<2x1x3xf32>".into(),
        "%turned = \"runtime.permute\"(%p) {perm = [0, 2, 1]} : (tensor<2x3x3xf32>) -> tensor<2x3x3xf32>".into(),
        "%taken = \"runtime.take\"(%p, %two) {axis = 2 : i64} : (tensor<2x3x3xf32>, tensor<1xi64>) -> tensor<2x3x1xf32>".into(),
        // Nothing is known of a product that reads the lowest values.
        "%low = \"runtime.matmul\"(%a, %a) : (tensor<2x3x3xf32>, tensor<2x3x3xf32>) -> tensor<2x3x3xf32>".into(),
    ];
    let lines: Vec<&str> = lines.iter().map(String::as_str).collect();
    let module = module(DECLARED, &lines);
    let found = analyze(&module.function);
    assert_eq!(of(&found["%row"], &[2, 1, 3]), [O, O, Z, O, O, Z]);
    let turned = [O, O, O, Z, O, O, Z, Z, O];
    assert_eq!(of(&found["%turned"], &[2, 3, 3])[..9], turned);
    assert_eq!(of(&found["%taken"], &[2, 3, 1])[..3], [Z, Z, O]);
    assert!(!found.contains_key("%low"));
}

#[test]
fn zero_times_the_lowest_is_not_known() {
    use Fact::{Low, Ordinary, Unknown, Zero};
    assert_eq!(Zero.mul(Unknown), Zero);
    assert_eq!(Zero.mul(Low), Unknown);
    assert_eq!(Low.mul(Ordinary), Unknown);
    assert_eq!(Low.add(Ordinary), Low);
    assert_eq!(Low.add(Unknown), Unknown);
    assert_eq!(Low.sub(Low), Unknown);
}
