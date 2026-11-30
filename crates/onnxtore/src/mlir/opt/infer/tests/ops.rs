//! One operation at a time: what the pass makes of a single result.
//!
//! Each test runs the pass on a module of one operation, `%r`, and shows the
//! whole module as a diff of what the pass changed. `runtime.keep` stands for
//! whatever reads the result, so that it stays; the pass knows nothing of it.
//!
//! The tests are named `<operation>_<what it shows>`.

use expect_test::{Expect, expect};
use similar::{ChangeTag, TextDiff};

use super::super::*;
use In::*;

/// An operand of the operation under test.
#[derive(Clone, Copy)]
enum In {
    /// Only its element type is known.
    Element(&'static str),
    /// Only its shape is known, such as `2x?x3`; empty for a scalar.
    Shape(&'static str),
    /// Nothing is known.
    Unknown,
    /// A constant vector of `i64`.
    Ints(&'static [i64]),
    /// A constant scalar `i64`.
    Int(i64),
    /// A constant vector of booleans.
    Bools(&'static [bool]),
    /// An optional operand that is left out.
    Omitted,
}

/// The `dense<...>` attribute of `i64` values.
fn dense(values: &[i64], r#type: &str) -> String {
    let hex: String = values
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .map(|byte| format!("{byte:02X}"))
        .collect();
    format!("dense<\"0x{hex}\"> : {type}")
}

/// Runs the pass on `runtime.<name>` with these attributes and operands, and
/// returns how it changed the module: the whole module, with `-` before the lines
/// it took away and `+` before those it put there.
fn rewritten(name: &str, attributes: &str, inputs: &[In]) -> String {
    let (mut arguments, mut body) = (Vec::new(), Vec::new());
    let (mut operands, mut types) = (Vec::new(), Vec::new());
    for (i, input) in inputs.iter().enumerate() {
        let mut id = format!("%{i}");
        let r#type = match input {
            Element(element) => format!("tensor<*x{element}>"),
            Shape("") => format!("tensor<{UNKNOWN}>"),
            Shape(dims) => format!("tensor<{dims}x{UNKNOWN}>"),
            Unknown => format!("tensor<*x{UNKNOWN}>"),
            Ints(values) => format!("tensor<{}xi64>", values.len()),
            Int(_) => "tensor<i64>".into(),
            Bools(values) => format!("tensor<{}xi1>", values.len()),
            Omitted => "none".into(),
        };
        let value = match input {
            Ints(values) => Some(dense(values, &r#type)),
            Int(value) => Some(dense(&[*value], &r#type)),
            Bools(values) => Some(format!("dense<{values:?}> : {type}")),
            _ => None,
        };
        if let Some(value) = value {
            body.push(format!(
                "{id} = \"runtime.constant\"() {{value = {value}}} : () -> {type}"
            ));
        } else if let Omitted = input {
            id = format!("%none{i}");
            body.push(format!("{id} = \"runtime.none\"() : () -> none"));
        } else {
            arguments.push(format!("{id}: {type}"));
        }
        operands.push(id);
        types.push(r#type);
    }
    let attributes = match attributes {
        "" => String::new(),
        list => format!(" {{{list}}}"),
    };
    let unknown = format!("tensor<*x{UNKNOWN}>");
    body.push(format!(
        "%r = \"runtime.{name}\"({}){attributes} : ({}) -> {unknown}",
        operands.join(", "),
        types.join(", ")
    ));
    // Reads the result, so that it stays; the pass knows nothing of this one.
    body.push(format!(
        "%k = \"runtime.keep\"(%r) : ({unknown}) -> {unknown}"
    ));
    let body: Vec<&str> = body.iter().map(String::as_str).collect();
    let text = super::module(&arguments.join(", "), &body, "%k", &unknown);

    let mut module = Module::parse(&text).unwrap();
    Infer.run(&mut module, &mut OptContext::new(false)).unwrap();
    diff(&text, &module.to_string())
}

/// Every line of both texts, marked as in a unified diff.
fn diff(before: &str, after: &str) -> String {
    TextDiff::from_lines(before, after)
        .iter_all_changes()
        .map(|change| {
            let mark = match change.tag() {
                ChangeTag::Delete => '-',
                ChangeTag::Insert => '+',
                ChangeTag::Equal => ' ',
            };
            format!("{mark}{}", change.value())
        })
        .collect()
}

fn check(name: &str, attributes: &str, inputs: &[In], expected: Expect) {
    expected.assert_eq(&rewritten(name, attributes, inputs));
}

// ---- constant ----

/// A constant's result type is filled in from its value.
///
/// - The result of `%r` is typed `tensor<1xi64>` instead of unknown: the
///   attribute states the element type and shape of the constant.
/// - `%k` reads `%r` as `tensor<1xi64>`: an operand's type follows its
///   definition.
#[test]
fn constant_contents() {
    check(
        "constant",
        "value = dense<\"0x0100000000000000\"> : tensor<1xi64>",
        &[],
        expect![[r#"
             module {
               func.func @main_graph() -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.constant"() {value = dense<"0x0100000000000000"> : tensor<1xi64>} : () -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.constant"() {value = dense<"0x0100000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
            +    %k = "runtime.keep"(%r) : (tensor<1xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- full ----

/// `full` takes the element type of its fill value, even with an unknown shape
/// operand.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: the fill
///   value is `f32`; the shape operand says nothing, so the shape stays
///   unknown.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn full_element() {
    check(
        "full",
        "value = dense<\"0x00000000\"> : tensor<1xf32>",
        &[Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.full"(%0) {value = dense<"0x00000000"> : tensor<1xf32>} : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.full"(%0) {value = dense<"0x00000000"> : tensor<1xf32>} : (tensor<*x!runtime.unknown>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// A shape operand of two unknown elements gives two unknown dimensions.
///
/// - The result of `%r` is typed `tensor<?x?xf32>` instead of unknown: the
///   shape operand is a vector of two, so there are two dimensions, unknown
///   because its values are; the fill value gives `f32`.
/// - `%k` reads `%r` as `tensor<?x?xf32>`: an operand's type follows its
///   definition.
#[test]
fn full_shape() {
    check(
        "full",
        "value = dense<\"0x00000000\"> : tensor<1xf32>",
        &[Shape("2")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.full"(%0) {value = dense<"0x00000000"> : tensor<1xf32>} : (tensor<2x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.full"(%0) {value = dense<"0x00000000"> : tensor<1xf32>} : (tensor<2x!runtime.unknown>) -> tensor<?x?xf32>
            +    %k = "runtime.keep"(%r) : (tensor<?x?xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// `full` with a known shape and value becomes a constant of that value
/// repeated.
///
/// - `%r` becomes a `runtime.constant` of type `tensor<2xi64>`: the shape
///   operand holds `[2]` and the fill value is 7, so both elements are known.
/// - `%0` is removed: nothing reads it once `%r` is a constant.
/// - `%k` reads `%r` as `tensor<2xi64>`: an operand's type follows its
///   definition.
#[test]
fn full_contents() {
    check(
        "full",
        "value = dense<\"0x0700000000000000\"> : tensor<1xi64>",
        &[Ints(&[2])],
        expect![[r#"
             module {
               func.func @main_graph() -> (tensor<*x!runtime.unknown>) {
            -    %0 = "runtime.constant"() {value = dense<"0x0200000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
            -    %r = "runtime.full"(%0) {value = dense<"0x0700000000000000"> : tensor<1xi64>} : (tensor<1xi64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.constant"() {value = dense<"0x07000000000000000700000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
            +    %k = "runtime.keep"(%r) : (tensor<2xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- add ----

/// One operand's element type decides that of the sum.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: `%0` is
///   `f32`, and the operands and the sum share one element type; no shape is
///   known.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn add_element() {
    check(
        "add",
        "",
        &[Element("f32"), Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>, %1: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.add"(%0, %1) : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.add"(%0, %1) : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The shapes of the operands broadcast to the shape of the sum.
///
/// - The result of `%r` is typed `tensor<2x3x!runtime.unknown>` instead of
///   unknown: `2x1` and `3` broadcast to `2x3`; no element type is known.
/// - `%k` reads `%r` as `tensor<2x3x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn add_shape() {
    check(
        "add",
        "",
        &[Shape("2x1"), Shape("3")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x1x!runtime.unknown>, %1: tensor<3x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.add"(%0, %1) : (tensor<2x1x!runtime.unknown>, tensor<3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.add"(%0, %1) : (tensor<2x1x!runtime.unknown>, tensor<3x!runtime.unknown>) -> tensor<2x3x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// A vector plus a scalar, both known, becomes the constant sum.
///
/// - `%r` becomes a `runtime.constant` of type `tensor<2xi64>`: every operand
///   is known, and the elements are 1 + 10 and 2 + 10.
/// - `%0` and `%1` are removed: nothing reads them once `%r` is a constant.
/// - `%k` reads `%r` as `tensor<2xi64>`: an operand's type follows its
///   definition.
#[test]
fn add_contents() {
    check(
        "add",
        "",
        &[Ints(&[1, 2]), Int(10)],
        expect![[r#"
             module {
               func.func @main_graph() -> (tensor<*x!runtime.unknown>) {
            -    %0 = "runtime.constant"() {value = dense<"0x01000000000000000200000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
            -    %1 = "runtime.constant"() {value = dense<"0x0A00000000000000"> : tensor<i64>} : () -> tensor<i64>
            -    %r = "runtime.add"(%0, %1) : (tensor<2xi64>, tensor<i64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.constant"() {value = dense<"0x0B000000000000000C00000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
            +    %k = "runtime.keep"(%r) : (tensor<2xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- sub ----

/// One operand's element type decides that of the difference.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: `%0` is
///   `f32`, and the operands and the difference share one element type; no
///   shape is known.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn sub_element() {
    check(
        "sub",
        "",
        &[Element("f32"), Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>, %1: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.sub"(%0, %1) : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.sub"(%0, %1) : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The shapes of the operands broadcast to the shape of the difference.
///
/// - The result of `%r` is typed `tensor<2x3x!runtime.unknown>` instead of
///   unknown: `2x1` and `3` broadcast to `2x3`; no element type is known.
/// - `%k` reads `%r` as `tensor<2x3x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn sub_shape() {
    check(
        "sub",
        "",
        &[Shape("2x1"), Shape("3")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x1x!runtime.unknown>, %1: tensor<3x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.sub"(%0, %1) : (tensor<2x1x!runtime.unknown>, tensor<3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.sub"(%0, %1) : (tensor<2x1x!runtime.unknown>, tensor<3x!runtime.unknown>) -> tensor<2x3x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Subtracting known vectors becomes a constant.
///
/// - `%r` becomes a `runtime.constant` of type `tensor<2xi64>`: every operand
///   is known, and the elements are 5 - 1 and 7 - 2.
/// - `%0` and `%1` are removed: nothing reads them once `%r` is a constant.
/// - `%k` reads `%r` as `tensor<2xi64>`: an operand's type follows its
///   definition.
#[test]
fn sub_contents() {
    check(
        "sub",
        "",
        &[Ints(&[5, 7]), Ints(&[1, 2])],
        expect![[r#"
             module {
               func.func @main_graph() -> (tensor<*x!runtime.unknown>) {
            -    %0 = "runtime.constant"() {value = dense<"0x05000000000000000700000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
            -    %1 = "runtime.constant"() {value = dense<"0x01000000000000000200000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
            -    %r = "runtime.sub"(%0, %1) : (tensor<2xi64>, tensor<2xi64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.constant"() {value = dense<"0x04000000000000000500000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
            +    %k = "runtime.keep"(%r) : (tensor<2xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- mul ----

/// One operand's element type decides that of the product.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: `%0` is
///   `f32`, and the operands and the product share one element type; no shape
///   is known.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn mul_element() {
    check(
        "mul",
        "",
        &[Element("f32"), Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>, %1: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.mul"(%0, %1) : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.mul"(%0, %1) : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The shapes of the operands broadcast to the shape of the product.
///
/// - The result of `%r` is typed `tensor<2x3x!runtime.unknown>` instead of
///   unknown: `2x1` and `3` broadcast to `2x3`; no element type is known.
/// - `%k` reads `%r` as `tensor<2x3x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn mul_shape() {
    check(
        "mul",
        "",
        &[Shape("2x1"), Shape("3")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x1x!runtime.unknown>, %1: tensor<3x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.mul"(%0, %1) : (tensor<2x1x!runtime.unknown>, tensor<3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.mul"(%0, %1) : (tensor<2x1x!runtime.unknown>, tensor<3x!runtime.unknown>) -> tensor<2x3x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Multiplying known vectors element by element becomes a constant.
///
/// - `%r` becomes a `runtime.constant` of type `tensor<2xi64>`: every operand
///   is known, and the elements are 2 × 4 and 3 × 5.
/// - `%0` and `%1` are removed: nothing reads them once `%r` is a constant.
/// - `%k` reads `%r` as `tensor<2xi64>`: an operand's type follows its
///   definition.
#[test]
fn mul_contents() {
    check(
        "mul",
        "",
        &[Ints(&[2, 3]), Ints(&[4, 5])],
        expect![[r#"
             module {
               func.func @main_graph() -> (tensor<*x!runtime.unknown>) {
            -    %0 = "runtime.constant"() {value = dense<"0x02000000000000000300000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
            -    %1 = "runtime.constant"() {value = dense<"0x04000000000000000500000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
            -    %r = "runtime.mul"(%0, %1) : (tensor<2xi64>, tensor<2xi64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.constant"() {value = dense<"0x08000000000000000F00000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
            +    %k = "runtime.keep"(%r) : (tensor<2xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- div ----

/// One operand's element type decides that of the quotient.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: `%0` is
///   `f32`, and the operands and the quotient share one element type; no shape
///   is known.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn div_element() {
    check(
        "div",
        "",
        &[Element("f32"), Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>, %1: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.div"(%0, %1) : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.div"(%0, %1) : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The shapes of the operands broadcast to the shape of the quotient.
///
/// - The result of `%r` is typed `tensor<2x3x!runtime.unknown>` instead of
///   unknown: `2x1` and `3` broadcast to `2x3`; no element type is known.
/// - `%k` reads `%r` as `tensor<2x3x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn div_shape() {
    check(
        "div",
        "",
        &[Shape("2x1"), Shape("3")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x1x!runtime.unknown>, %1: tensor<3x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.div"(%0, %1) : (tensor<2x1x!runtime.unknown>, tensor<3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.div"(%0, %1) : (tensor<2x1x!runtime.unknown>, tensor<3x!runtime.unknown>) -> tensor<2x3x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Integer division of known values becomes a constant, rounding toward zero.
///
/// - `%r` becomes a `runtime.constant` of type `tensor<2xi64>`: every operand
///   is known, and the elements are 7 / 2 and -7 / 2, rounded toward zero.
/// - `%0` and `%1` are removed: nothing reads them once `%r` is a constant.
/// - `%k` reads `%r` as `tensor<2xi64>`: an operand's type follows its
///   definition.
#[test]
fn div_contents() {
    check(
        "div",
        "",
        &[Ints(&[7, -7]), Int(2)],
        expect![[r#"
             module {
               func.func @main_graph() -> (tensor<*x!runtime.unknown>) {
            -    %0 = "runtime.constant"() {value = dense<"0x0700000000000000F9FFFFFFFFFFFFFF"> : tensor<2xi64>} : () -> tensor<2xi64>
            -    %1 = "runtime.constant"() {value = dense<"0x0200000000000000"> : tensor<i64>} : () -> tensor<i64>
            -    %r = "runtime.div"(%0, %1) : (tensor<2xi64>, tensor<i64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.constant"() {value = dense<"0x0300000000000000FDFFFFFFFFFFFFFF"> : tensor<2xi64>} : () -> tensor<2xi64>
            +    %k = "runtime.keep"(%r) : (tensor<2xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Division by zero is not folded: only the type is learned, and it fails when
/// run.
///
/// - The result of `%r` is typed `tensor<1xi64>` instead of unknown: the
///   element type and shape follow from the operands, but dividing by zero
///   gives no value to fold.
/// - `%k` reads `%r` as `tensor<1xi64>`: an operand's type follows its
///   definition.
#[test]
fn div_by_zero() {
    check(
        "div",
        "",
        &[Ints(&[1]), Int(0)],
        expect![[r#"
             module {
               func.func @main_graph() -> (tensor<*x!runtime.unknown>) {
                 %0 = "runtime.constant"() {value = dense<"0x0100000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
                 %1 = "runtime.constant"() {value = dense<"0x0000000000000000"> : tensor<i64>} : () -> tensor<i64>
            -    %r = "runtime.div"(%0, %1) : (tensor<1xi64>, tensor<i64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.div"(%0, %1) : (tensor<1xi64>, tensor<i64>) -> tensor<1xi64>
            +    %k = "runtime.keep"(%r) : (tensor<1xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- powf ----

/// A power has the element type of its base.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: a power
///   has the element type of its base, `%0`, which is `f32`; no shape is known.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn powf_element() {
    check(
        "powf",
        "",
        &[Element("f32"), Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>, %1: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.powf"(%0, %1) : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.powf"(%0, %1) : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Base and exponent broadcast to the shape of the power.
///
/// - The result of `%r` is typed `tensor<2x3x!runtime.unknown>` instead of
///   unknown: `2x1` and `3` broadcast to `2x3`; no element type is known.
/// - `%k` reads `%r` as `tensor<2x3x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn powf_shape() {
    check(
        "powf",
        "",
        &[Shape("2x1"), Shape("3")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x1x!runtime.unknown>, %1: tensor<3x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.powf"(%0, %1) : (tensor<2x1x!runtime.unknown>, tensor<3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.powf"(%0, %1) : (tensor<2x1x!runtime.unknown>, tensor<3x!runtime.unknown>) -> tensor<2x3x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- max_pair ----

/// One operand's element type decides that of the maximum.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: `%0` is
///   `f32`, and the operands and the maximum share one element type; no shape
///   is known.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn max_pair_element() {
    check(
        "max_pair",
        "",
        &[Element("f32"), Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>, %1: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.max_pair"(%0, %1) : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.max_pair"(%0, %1) : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The shapes of the operands broadcast to the shape of the maximum.
///
/// - The result of `%r` is typed `tensor<2x3x!runtime.unknown>` instead of
///   unknown: `2x1` and `3` broadcast to `2x3`; no element type is known.
/// - `%k` reads `%r` as `tensor<2x3x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn max_pair_shape() {
    check(
        "max_pair",
        "",
        &[Shape("2x1"), Shape("3")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x1x!runtime.unknown>, %1: tensor<3x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.max_pair"(%0, %1) : (tensor<2x1x!runtime.unknown>, tensor<3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.max_pair"(%0, %1) : (tensor<2x1x!runtime.unknown>, tensor<3x!runtime.unknown>) -> tensor<2x3x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- equal ----

/// A test for equality is boolean, whatever it compares.
///
/// - The result of `%r` is typed `tensor<*xi1>` instead of unknown: the result
///   is always boolean; nothing is known of the shapes.
/// - `%k` reads `%r` as `tensor<*xi1>`: an operand's type follows its
///   definition.
#[test]
fn equal_element() {
    check(
        "equal",
        "",
        &[Unknown, Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*x!runtime.unknown>, %1: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.equal"(%0, %1) : (tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.equal"(%0, %1) : (tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>) -> tensor<*xi1>
            +    %k = "runtime.keep"(%r) : (tensor<*xi1>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The compared shapes broadcast to the shape of the booleans.
///
/// - The result of `%r` is typed `tensor<2x3xi1>` instead of unknown: `2x1` and
///   `3` broadcast to `2x3`, and the result is always boolean.
/// - `%k` reads `%r` as `tensor<2x3xi1>`: an operand's type follows its
///   definition.
#[test]
fn equal_shape() {
    check(
        "equal",
        "",
        &[Shape("2x1"), Shape("3")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x1x!runtime.unknown>, %1: tensor<3x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.equal"(%0, %1) : (tensor<2x1x!runtime.unknown>, tensor<3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.equal"(%0, %1) : (tensor<2x1x!runtime.unknown>, tensor<3x!runtime.unknown>) -> tensor<2x3xi1>
            +    %k = "runtime.keep"(%r) : (tensor<2x3xi1>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Comparing known values for equality becomes constant booleans.
///
/// - `%r` becomes a `runtime.constant` of type `tensor<2xi1>`: both operands
///   are known: 1 equals 1, and 2 does not equal 3.
/// - `%0` and `%1` are removed: nothing reads them once `%r` is a constant.
/// - `%k` reads `%r` as `tensor<2xi1>`: an operand's type follows its
///   definition.
#[test]
fn equal_contents() {
    check(
        "equal",
        "",
        &[Ints(&[1, 2]), Ints(&[1, 3])],
        expect![[r#"
             module {
               func.func @main_graph() -> (tensor<*x!runtime.unknown>) {
            -    %0 = "runtime.constant"() {value = dense<"0x01000000000000000200000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
            -    %1 = "runtime.constant"() {value = dense<"0x01000000000000000300000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
            -    %r = "runtime.equal"(%0, %1) : (tensor<2xi64>, tensor<2xi64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.constant"() {value = dense<[true, false]> : tensor<2xi1>} : () -> tensor<2xi1>
            +    %k = "runtime.keep"(%r) : (tensor<2xi1>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- lower ----

/// A less-than test is boolean, whatever it compares.
///
/// - The result of `%r` is typed `tensor<*xi1>` instead of unknown: the result
///   is always boolean; nothing is known of the shapes.
/// - `%k` reads `%r` as `tensor<*xi1>`: an operand's type follows its
///   definition.
#[test]
fn lower_element() {
    check(
        "lower",
        "",
        &[Unknown, Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*x!runtime.unknown>, %1: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.lower"(%0, %1) : (tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.lower"(%0, %1) : (tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>) -> tensor<*xi1>
            +    %k = "runtime.keep"(%r) : (tensor<*xi1>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The compared shapes broadcast to the shape of the booleans.
///
/// - The result of `%r` is typed `tensor<2x3xi1>` instead of unknown: `2x1` and
///   `3` broadcast to `2x3`, and the result is always boolean.
/// - `%k` reads `%r` as `tensor<2x3xi1>`: an operand's type follows its
///   definition.
#[test]
fn lower_shape() {
    check(
        "lower",
        "",
        &[Shape("2x1"), Shape("3")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x1x!runtime.unknown>, %1: tensor<3x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.lower"(%0, %1) : (tensor<2x1x!runtime.unknown>, tensor<3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.lower"(%0, %1) : (tensor<2x1x!runtime.unknown>, tensor<3x!runtime.unknown>) -> tensor<2x3xi1>
            +    %k = "runtime.keep"(%r) : (tensor<2x3xi1>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Testing known values against a scalar with less-than becomes constant
/// booleans.
///
/// - `%r` becomes a `runtime.constant` of type `tensor<2xi1>`: both operands
///   are known: 1 is less than 3, and 5 is not.
/// - `%0` and `%1` are removed: nothing reads them once `%r` is a constant.
/// - `%k` reads `%r` as `tensor<2xi1>`: an operand's type follows its
///   definition.
#[test]
fn lower_contents() {
    check(
        "lower",
        "",
        &[Ints(&[1, 5]), Int(3)],
        expect![[r#"
             module {
               func.func @main_graph() -> (tensor<*x!runtime.unknown>) {
            -    %0 = "runtime.constant"() {value = dense<"0x01000000000000000500000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
            -    %1 = "runtime.constant"() {value = dense<"0x0300000000000000"> : tensor<i64>} : () -> tensor<i64>
            -    %r = "runtime.lower"(%0, %1) : (tensor<2xi64>, tensor<i64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.constant"() {value = dense<[true, false]> : tensor<2xi1>} : () -> tensor<2xi1>
            +    %k = "runtime.keep"(%r) : (tensor<2xi1>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- lower_equal ----

/// An at-most test is boolean, whatever it compares.
///
/// - The result of `%r` is typed `tensor<*xi1>` instead of unknown: the result
///   is always boolean; nothing is known of the shapes.
/// - `%k` reads `%r` as `tensor<*xi1>`: an operand's type follows its
///   definition.
#[test]
fn lower_equal_element() {
    check(
        "lower_equal",
        "",
        &[Unknown, Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*x!runtime.unknown>, %1: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.lower_equal"(%0, %1) : (tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.lower_equal"(%0, %1) : (tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>) -> tensor<*xi1>
            +    %k = "runtime.keep"(%r) : (tensor<*xi1>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The compared shapes broadcast to the shape of the booleans.
///
/// - The result of `%r` is typed `tensor<2x3xi1>` instead of unknown: `2x1` and
///   `3` broadcast to `2x3`, and the result is always boolean.
/// - `%k` reads `%r` as `tensor<2x3xi1>`: an operand's type follows its
///   definition.
#[test]
fn lower_equal_shape() {
    check(
        "lower_equal",
        "",
        &[Shape("2x1"), Shape("3")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x1x!runtime.unknown>, %1: tensor<3x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.lower_equal"(%0, %1) : (tensor<2x1x!runtime.unknown>, tensor<3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.lower_equal"(%0, %1) : (tensor<2x1x!runtime.unknown>, tensor<3x!runtime.unknown>) -> tensor<2x3xi1>
            +    %k = "runtime.keep"(%r) : (tensor<2x3xi1>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// An at-most test includes equality: 3 passes against 3, 4 does not.
///
/// - `%r` becomes a `runtime.constant` of type `tensor<2xi1>`: both operands
///   are known: 3 is at most 3, and 4 is not.
/// - `%0` and `%1` are removed: nothing reads them once `%r` is a constant.
/// - `%k` reads `%r` as `tensor<2xi1>`: an operand's type follows its
///   definition.
#[test]
fn lower_equal_contents() {
    check(
        "lower_equal",
        "",
        &[Ints(&[3, 4]), Int(3)],
        expect![[r#"
             module {
               func.func @main_graph() -> (tensor<*x!runtime.unknown>) {
            -    %0 = "runtime.constant"() {value = dense<"0x03000000000000000400000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
            -    %1 = "runtime.constant"() {value = dense<"0x0300000000000000"> : tensor<i64>} : () -> tensor<i64>
            -    %r = "runtime.lower_equal"(%0, %1) : (tensor<2xi64>, tensor<i64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.constant"() {value = dense<[true, false]> : tensor<2xi1>} : () -> tensor<2xi1>
            +    %k = "runtime.keep"(%r) : (tensor<2xi1>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- bool_and ----

/// A logical and is boolean.
///
/// - The result of `%r` is typed `tensor<*xi1>` instead of unknown: the result
///   is always boolean; nothing is known of the shapes.
/// - `%k` reads `%r` as `tensor<*xi1>`: an operand's type follows its
///   definition.
#[test]
fn bool_and_element() {
    check(
        "bool_and",
        "",
        &[Unknown, Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*x!runtime.unknown>, %1: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.bool_and"(%0, %1) : (tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.bool_and"(%0, %1) : (tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>) -> tensor<*xi1>
            +    %k = "runtime.keep"(%r) : (tensor<*xi1>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The shapes of the operands broadcast to the shape of the result.
///
/// - The result of `%r` is typed `tensor<2x3xi1>` instead of unknown: `2x1` and
///   `3` broadcast to `2x3`, and the result is always boolean.
/// - `%k` reads `%r` as `tensor<2x3xi1>`: an operand's type follows its
///   definition.
#[test]
fn bool_and_shape() {
    check(
        "bool_and",
        "",
        &[Shape("2x1"), Shape("3")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x1x!runtime.unknown>, %1: tensor<3x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.bool_and"(%0, %1) : (tensor<2x1x!runtime.unknown>, tensor<3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.bool_and"(%0, %1) : (tensor<2x1x!runtime.unknown>, tensor<3x!runtime.unknown>) -> tensor<2x3xi1>
            +    %k = "runtime.keep"(%r) : (tensor<2x3xi1>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// A logical and of known booleans becomes a constant.
///
/// - `%r` becomes a `runtime.constant` of type `tensor<2xi1>`: both operands
///   are known: `true and true` is true, and `true and false` is not.
/// - `%0` and `%1` are removed: nothing reads them once `%r` is a constant.
/// - `%k` reads `%r` as `tensor<2xi1>`: an operand's type follows its
///   definition.
#[test]
fn bool_and_contents() {
    check(
        "bool_and",
        "",
        &[Bools(&[true, true]), Bools(&[true, false])],
        expect![[r#"
             module {
               func.func @main_graph() -> (tensor<*x!runtime.unknown>) {
            -    %0 = "runtime.constant"() {value = dense<[true, true]> : tensor<2xi1>} : () -> tensor<2xi1>
            -    %1 = "runtime.constant"() {value = dense<[true, false]> : tensor<2xi1>} : () -> tensor<2xi1>
            -    %r = "runtime.bool_and"(%0, %1) : (tensor<2xi1>, tensor<2xi1>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.constant"() {value = dense<[true, false]> : tensor<2xi1>} : () -> tensor<2xi1>
            +    %k = "runtime.keep"(%r) : (tensor<2xi1>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- select ----

/// A selection has the element type of its choices, not of its condition.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: the result
///   has the element type of the choices, here `f32` from `%1`; no shape is
///   known.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn select_element() {
    check(
        "select",
        "",
        &[Unknown, Element("f32"), Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*x!runtime.unknown>, %1: tensor<*xf32>, %2: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.select"(%0, %1, %2) : (tensor<*x!runtime.unknown>, tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.select"(%0, %1, %2) : (tensor<*x!runtime.unknown>, tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Condition and both choices broadcast together to the shape of the result.
///
/// - The result of `%r` is typed `tensor<3x2x!runtime.unknown>` instead of
///   unknown: `2`, a scalar and `3x1` broadcast to `3x2`; no element type is
///   known.
/// - `%k` reads `%r` as `tensor<3x2x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn select_shape() {
    check(
        "select",
        "",
        &[Shape("2"), Shape(""), Shape("3x1")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x!runtime.unknown>, %1: tensor<!runtime.unknown>, %2: tensor<3x1x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.select"(%0, %1, %2) : (tensor<2x!runtime.unknown>, tensor<!runtime.unknown>, tensor<3x1x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.select"(%0, %1, %2) : (tensor<2x!runtime.unknown>, tensor<!runtime.unknown>, tensor<3x1x!runtime.unknown>) -> tensor<3x2x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<3x2x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// A known condition picks known elements from either side, giving a constant.
///
/// - `%r` becomes a `runtime.constant` of type `tensor<2xi64>`: the condition
///   takes 1 from the first choice, where true, and 4 from the second.
/// - `%0`, `%1` and `%2` are removed: nothing reads them once `%r` is a
///   constant.
/// - `%k` reads `%r` as `tensor<2xi64>`: an operand's type follows its
///   definition.
#[test]
fn select_contents() {
    check(
        "select",
        "",
        &[Bools(&[true, false]), Ints(&[1, 2]), Ints(&[3, 4])],
        expect![[r#"
             module {
               func.func @main_graph() -> (tensor<*x!runtime.unknown>) {
            -    %0 = "runtime.constant"() {value = dense<[true, false]> : tensor<2xi1>} : () -> tensor<2xi1>
            -    %1 = "runtime.constant"() {value = dense<"0x01000000000000000200000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
            -    %2 = "runtime.constant"() {value = dense<"0x03000000000000000400000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
            -    %r = "runtime.select"(%0, %1, %2) : (tensor<2xi1>, tensor<2xi64>, tensor<2xi64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.constant"() {value = dense<"0x01000000000000000400000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
            +    %k = "runtime.keep"(%r) : (tensor<2xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- neg ----

/// Negation keeps the element type.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: the result
///   has the element type of the input; the shape is unknown.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn neg_element() {
    check(
        "neg",
        "",
        &[Element("f32")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.neg"(%0) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.neg"(%0) : (tensor<*xf32>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Negation keeps the shape, unknown dimensions included.
///
/// - The result of `%r` is typed `tensor<2x?x!runtime.unknown>` instead of
///   unknown: the result has the shape of the input; the element type is
///   unknown.
/// - `%k` reads `%r` as `tensor<2x?x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn neg_shape() {
    check(
        "neg",
        "",
        &[Shape("2x?")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x?x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.neg"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.neg"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<2x?x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Negating known values becomes a constant.
///
/// - `%r` becomes a `runtime.constant` of type `tensor<2xi64>`: the input is
///   known, so its elements 1 and -2 are negated.
/// - `%0` is removed: nothing reads it once `%r` is a constant.
/// - `%k` reads `%r` as `tensor<2xi64>`: an operand's type follows its
///   definition.
#[test]
fn neg_contents() {
    check(
        "neg",
        "",
        &[Ints(&[1, -2])],
        expect![[r#"
             module {
               func.func @main_graph() -> (tensor<*x!runtime.unknown>) {
            -    %0 = "runtime.constant"() {value = dense<"0x0100000000000000FEFFFFFFFFFFFFFF"> : tensor<2xi64>} : () -> tensor<2xi64>
            -    %r = "runtime.neg"(%0) : (tensor<2xi64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.constant"() {value = dense<"0xFFFFFFFFFFFFFFFF0200000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
            +    %k = "runtime.keep"(%r) : (tensor<2xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- recip ----

/// The reciprocal keeps the element type.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: `recip`
///   gives the element type of its input, `f32`; the shape is unknown, and
///   values are not computed.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn recip_element() {
    check(
        "recip",
        "",
        &[Element("f32")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.recip"(%0) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.recip"(%0) : (tensor<*xf32>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The reciprocal keeps the shape, unknown dimensions included.
///
/// - The result of `%r` is typed `tensor<2x?x!runtime.unknown>` instead of
///   unknown: `recip` gives the shape of its input, `2x?`; the element type is
///   unknown.
/// - `%k` reads `%r` as `tensor<2x?x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn recip_shape() {
    check(
        "recip",
        "",
        &[Shape("2x?")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x?x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.recip"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.recip"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<2x?x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- sqrt ----

/// The square root keeps the element type.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: `sqrt`
///   gives the element type of its input, `f32`; the shape is unknown, and
///   values are not computed.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn sqrt_element() {
    check(
        "sqrt",
        "",
        &[Element("f32")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.sqrt"(%0) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.sqrt"(%0) : (tensor<*xf32>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The square root keeps the shape, unknown dimensions included.
///
/// - The result of `%r` is typed `tensor<2x?x!runtime.unknown>` instead of
///   unknown: `sqrt` gives the shape of its input, `2x?`; the element type is
///   unknown.
/// - `%k` reads `%r` as `tensor<2x?x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn sqrt_shape() {
    check(
        "sqrt",
        "",
        &[Shape("2x?")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x?x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.sqrt"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.sqrt"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<2x?x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- log ----

/// The logarithm keeps the element type.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: `log`
///   gives the element type of its input, `f32`; the shape is unknown, and
///   values are not computed.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn log_element() {
    check(
        "log",
        "",
        &[Element("f32")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.log"(%0) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.log"(%0) : (tensor<*xf32>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The logarithm keeps the shape, unknown dimensions included.
///
/// - The result of `%r` is typed `tensor<2x?x!runtime.unknown>` instead of
///   unknown: `log` gives the shape of its input, `2x?`; the element type is
///   unknown.
/// - `%k` reads `%r` as `tensor<2x?x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn log_shape() {
    check(
        "log",
        "",
        &[Shape("2x?")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x?x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.log"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.log"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<2x?x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- sin ----

/// The sine keeps the element type.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: `sin`
///   gives the element type of its input, `f32`; the shape is unknown, and
///   values are not computed.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn sin_element() {
    check(
        "sin",
        "",
        &[Element("f32")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.sin"(%0) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.sin"(%0) : (tensor<*xf32>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The sine keeps the shape, unknown dimensions included.
///
/// - The result of `%r` is typed `tensor<2x?x!runtime.unknown>` instead of
///   unknown: `sin` gives the shape of its input, `2x?`; the element type is
///   unknown.
/// - `%k` reads `%r` as `tensor<2x?x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn sin_shape() {
    check(
        "sin",
        "",
        &[Shape("2x?")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x?x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.sin"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.sin"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<2x?x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- cos ----

/// The cosine keeps the element type.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: `cos`
///   gives the element type of its input, `f32`; the shape is unknown, and
///   values are not computed.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn cos_element() {
    check(
        "cos",
        "",
        &[Element("f32")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.cos"(%0) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.cos"(%0) : (tensor<*xf32>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The cosine keeps the shape, unknown dimensions included.
///
/// - The result of `%r` is typed `tensor<2x?x!runtime.unknown>` instead of
///   unknown: `cos` gives the shape of its input, `2x?`; the element type is
///   unknown.
/// - `%k` reads `%r` as `tensor<2x?x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn cos_shape() {
    check(
        "cos",
        "",
        &[Shape("2x?")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x?x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.cos"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.cos"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<2x?x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- relu ----

/// ReLU keeps the element type.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: `relu`
///   gives the element type of its input, `f32`; the shape is unknown, and
///   values are not computed.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn relu_element() {
    check(
        "relu",
        "",
        &[Element("f32")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.relu"(%0) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.relu"(%0) : (tensor<*xf32>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// ReLU keeps the shape, unknown dimensions included.
///
/// - The result of `%r` is typed `tensor<2x?x!runtime.unknown>` instead of
///   unknown: `relu` gives the shape of its input, `2x?`; the element type is
///   unknown.
/// - `%k` reads `%r` as `tensor<2x?x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn relu_shape() {
    check(
        "relu",
        "",
        &[Shape("2x?")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x?x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.relu"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.relu"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<2x?x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- sigmoid ----

/// The sigmoid keeps the element type.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: `sigmoid`
///   gives the element type of its input, `f32`; the shape is unknown, and
///   values are not computed.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn sigmoid_element() {
    check(
        "sigmoid",
        "",
        &[Element("f32")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.sigmoid"(%0) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.sigmoid"(%0) : (tensor<*xf32>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The sigmoid keeps the shape, unknown dimensions included.
///
/// - The result of `%r` is typed `tensor<2x?x!runtime.unknown>` instead of
///   unknown: `sigmoid` gives the shape of its input, `2x?`; the element type
///   is unknown.
/// - `%k` reads `%r` as `tensor<2x?x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn sigmoid_shape() {
    check(
        "sigmoid",
        "",
        &[Shape("2x?")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x?x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.sigmoid"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.sigmoid"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<2x?x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- tanh ----

/// The hyperbolic tangent keeps the element type.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: `tanh`
///   gives the element type of its input, `f32`; the shape is unknown, and
///   values are not computed.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn tanh_element() {
    check(
        "tanh",
        "",
        &[Element("f32")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.tanh"(%0) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.tanh"(%0) : (tensor<*xf32>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The hyperbolic tangent keeps the shape, unknown dimensions included.
///
/// - The result of `%r` is typed `tensor<2x?x!runtime.unknown>` instead of
///   unknown: `tanh` gives the shape of its input, `2x?`; the element type is
///   unknown.
/// - `%k` reads `%r` as `tensor<2x?x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn tanh_shape() {
    check(
        "tanh",
        "",
        &[Shape("2x?")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x?x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.tanh"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.tanh"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<2x?x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- elu ----

/// ELU keeps the element type.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: `elu`
///   gives the element type of its input, `f32`; the shape is unknown, and
///   values are not computed.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn elu_element() {
    check(
        "elu",
        "",
        &[Element("f32")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.elu"(%0) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.elu"(%0) : (tensor<*xf32>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// ELU keeps the shape, unknown dimensions included.
///
/// - The result of `%r` is typed `tensor<2x?x!runtime.unknown>` instead of
///   unknown: `elu` gives the shape of its input, `2x?`; the element type is
///   unknown.
/// - `%k` reads `%r` as `tensor<2x?x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn elu_shape() {
    check(
        "elu",
        "",
        &[Shape("2x?")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x?x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.elu"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.elu"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<2x?x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- gelu ----

/// GELU keeps the element type.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: `gelu`
///   gives the element type of its input, `f32`; the shape is unknown, and
///   values are not computed.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn gelu_element() {
    check(
        "gelu",
        "",
        &[Element("f32")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.gelu"(%0) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.gelu"(%0) : (tensor<*xf32>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// GELU keeps the shape, unknown dimensions included.
///
/// - The result of `%r` is typed `tensor<2x?x!runtime.unknown>` instead of
///   unknown: `gelu` gives the shape of its input, `2x?`; the element type is
///   unknown.
/// - `%k` reads `%r` as `tensor<2x?x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn gelu_shape() {
    check(
        "gelu",
        "",
        &[Shape("2x?")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x?x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.gelu"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.gelu"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<2x?x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- softmax ----

/// Softmax keeps the element type.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: `softmax`
///   gives the element type of its input, `f32`; the shape is unknown, and
///   values are not computed.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn softmax_element() {
    check(
        "softmax",
        "",
        &[Element("f32")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.softmax"(%0) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.softmax"(%0) : (tensor<*xf32>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Softmax keeps the shape, unknown dimensions included.
///
/// - The result of `%r` is typed `tensor<2x?x!runtime.unknown>` instead of
///   unknown: `softmax` gives the shape of its input, `2x?`; the element type
///   is unknown.
/// - `%k` reads `%r` as `tensor<2x?x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn softmax_shape() {
    check(
        "softmax",
        "",
        &[Shape("2x?")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x?x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.softmax"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.softmax"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<2x?x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- clamp ----

/// Clamping keeps the element type.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: `clamp`
///   gives the element type of its input, `f32`; the shape is unknown, and
///   values are not computed.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn clamp_element() {
    check(
        "clamp",
        "",
        &[Element("f32")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.clamp"(%0) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.clamp"(%0) : (tensor<*xf32>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Clamping keeps the shape, unknown dimensions included.
///
/// - The result of `%r` is typed `tensor<2x?x!runtime.unknown>` instead of
///   unknown: `clamp` gives the shape of its input, `2x?`; the element type is
///   unknown.
/// - `%k` reads `%r` as `tensor<2x?x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn clamp_shape() {
    check(
        "clamp",
        "",
        &[Shape("2x?")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x?x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.clamp"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.clamp"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<2x?x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- layer_norm ----

/// Layer normalization keeps the element type.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown:
///   `layer_norm` gives the element type of its input, `f32`; the shape is
///   unknown, and values are not computed.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn layer_norm_element() {
    check(
        "layer_norm",
        "",
        &[Element("f32")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.layer_norm"(%0) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.layer_norm"(%0) : (tensor<*xf32>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Layer normalization keeps the shape, unknown dimensions included.
///
/// - The result of `%r` is typed `tensor<2x?x!runtime.unknown>` instead of
///   unknown: `layer_norm` gives the shape of its input, `2x?`; the element
///   type is unknown.
/// - `%k` reads `%r` as `tensor<2x?x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn layer_norm_shape() {
    check(
        "layer_norm",
        "",
        &[Shape("2x?")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x?x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.layer_norm"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.layer_norm"(%0) : (tensor<2x?x!runtime.unknown>) -> tensor<2x?x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- cast ----

/// A cast gives the element type it names, whatever it converts from.
///
/// - The result of `%r` is typed `tensor<*xi32>` instead of unknown: `dtype`
///   names the element type, `i32`; the shape of the input is unknown.
/// - `%k` reads `%r` as `tensor<*xi32>`: an operand's type follows its
///   definition.
#[test]
fn cast_element() {
    check(
        "cast",
        "dtype = i32",
        &[Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.cast"(%0) {dtype = i32} : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.cast"(%0) {dtype = i32} : (tensor<*x!runtime.unknown>) -> tensor<*xi32>
            +    %k = "runtime.keep"(%r) : (tensor<*xi32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// A cast keeps the shape and changes the element type.
///
/// - The result of `%r` is typed `tensor<2x?xf32>` instead of unknown: the
///   shape is that of the input, and `dtype` makes the elements `f32`.
/// - `%k` reads `%r` as `tensor<2x?xf32>`: an operand's type follows its
///   definition.
#[test]
fn cast_shape() {
    check(
        "cast",
        "dtype = f32",
        &[Shape("2x?")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x?x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.cast"(%0) {dtype = f32} : (tensor<2x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.cast"(%0) {dtype = f32} : (tensor<2x?x!runtime.unknown>) -> tensor<2x?xf32>
            +    %k = "runtime.keep"(%r) : (tensor<2x?xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Casting known integers to `f32` becomes a constant of floats.
///
/// - `%r` becomes a `runtime.constant` of type `tensor<2xf32>`: the input is
///   known, so 1 and 2 are converted to the floats 1.0 and 2.0.
/// - `%0` is removed: nothing reads it once `%r` is a constant.
/// - `%k` reads `%r` as `tensor<2xf32>`: an operand's type follows its
///   definition.
#[test]
fn cast_contents() {
    check(
        "cast",
        "dtype = f32",
        &[Ints(&[1, 2])],
        expect![[r#"
             module {
               func.func @main_graph() -> (tensor<*x!runtime.unknown>) {
            -    %0 = "runtime.constant"() {value = dense<"0x01000000000000000200000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
            -    %r = "runtime.cast"(%0) {dtype = f32} : (tensor<2xi64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.constant"() {value = dense<"0x0000803F00000040"> : tensor<2xf32>} : () -> tensor<2xf32>
            +    %k = "runtime.keep"(%r) : (tensor<2xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- shape ----

/// `shape` gives `i64`, even for an input of unknown rank.
///
/// - The result of `%r` is typed `tensor<*xi64>` instead of unknown: dimensions
///   are `i64`, in a vector; its length is unknown because the rank of the
///   input is.
/// - `%k` reads `%r` as `tensor<*xi64>`: an operand's type follows its
///   definition.
#[test]
fn shape_element() {
    check(
        "shape",
        "start = 0 : i64, end = 9223372036854775807 : i64",
        &[Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.shape"(%0) {start = 0 : i64, end = 9223372036854775807 : i64} : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.shape"(%0) {start = 0 : i64, end = 9223372036854775807 : i64} : (tensor<*x!runtime.unknown>) -> tensor<*xi64>
            +    %k = "runtime.keep"(%r) : (tensor<*xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The rank of the input gives the length of the vector, though no dimension is
/// known.
///
/// - The result of `%r` is typed `tensor<2xi64>` instead of unknown: the input
///   has rank 2, so the vector has two elements, but neither dimension is
///   known.
/// - `%k` reads `%r` as `tensor<2xi64>`: an operand's type follows its
///   definition.
#[test]
fn shape_shape() {
    check(
        "shape",
        "start = 0 : i64, end = 9223372036854775807 : i64",
        &[Shape("?x?")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<?x?x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.shape"(%0) {start = 0 : i64, end = 9223372036854775807 : i64} : (tensor<?x?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.shape"(%0) {start = 0 : i64, end = 9223372036854775807 : i64} : (tensor<?x?x!runtime.unknown>) -> tensor<2xi64>
            +    %k = "runtime.keep"(%r) : (tensor<2xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The shape of an input with all dimensions known becomes a constant.
///
/// - `%r` becomes a `runtime.constant` of type `tensor<2xi64>`: both dimensions
///   of the input are known: 2 and 3.
/// - `%k` reads `%r` as `tensor<2xi64>`: an operand's type follows its
///   definition.
#[test]
fn shape_contents() {
    check(
        "shape",
        "start = 0 : i64, end = 9223372036854775807 : i64",
        &[Shape("2x3")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x3x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.shape"(%0) {start = 0 : i64, end = 9223372036854775807 : i64} : (tensor<2x3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.constant"() {value = dense<"0x02000000000000000300000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
            +    %k = "runtime.keep"(%r) : (tensor<2xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// `start` and `end` choose which dimensions go into the constant.
///
/// - `%r` becomes a `runtime.constant` of type `tensor<1xi64>`: `start = 1` and
///   `end = 2` keep only the second dimension, 3.
/// - `%k` reads `%r` as `tensor<1xi64>`: an operand's type follows its
///   definition.
#[test]
fn shape_range() {
    check(
        "shape",
        "start = 1 : i64, end = 2 : i64",
        &[Shape("2x3x4")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x3x4x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.shape"(%0) {start = 1 : i64, end = 2 : i64} : (tensor<2x3x4x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.constant"() {value = dense<"0x0300000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
            +    %k = "runtime.keep"(%r) : (tensor<1xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// One dimension is unknown, so only the type is learned and nothing is folded.
///
/// - The result of `%r` is typed `tensor<2xi64>` instead of unknown: the input
///   has rank 2, so the vector has two elements, but one is unknown, so it
///   cannot be a constant.
/// - `%k` reads `%r` as `tensor<2xi64>`: an operand's type follows its
///   definition.
#[test]
fn shape_partly_known() {
    check(
        "shape",
        "start = 0 : i64, end = 9223372036854775807 : i64",
        &[Shape("?x3")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<?x3x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.shape"(%0) {start = 0 : i64, end = 9223372036854775807 : i64} : (tensor<?x3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.shape"(%0) {start = 0 : i64, end = 9223372036854775807 : i64} : (tensor<?x3x!runtime.unknown>) -> tensor<2xi64>
            +    %k = "runtime.keep"(%r) : (tensor<2xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- reshape ----

/// `reshape` keeps the element type, even with an unknown target shape.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: the
///   element type is that of the input; the target shape is unknown.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn reshape_element() {
    check(
        "reshape",
        "allowzero = 0 : i64",
        &[Element("f32"), Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>, %1: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.reshape"(%0, %1) {allowzero = 0 : i64} : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.reshape"(%0, %1) {allowzero = 0 : i64} : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// A `-1` in a known target is worked out from the input's element count.
///
/// - The result of `%r` is typed `tensor<6x4x!runtime.unknown>` instead of
///   unknown: the input has 24 elements and one dimension is 6, so `-1` is 4.
/// - `%k` reads `%r` as `tensor<6x4x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn reshape_shape() {
    check(
        "reshape",
        "allowzero = 0 : i64",
        &[Shape("2x3x4"), Ints(&[6, -1])],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x3x4x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
                 %1 = "runtime.constant"() {value = dense<"0x0600000000000000FFFFFFFFFFFFFFFF"> : tensor<2xi64>} : () -> tensor<2xi64>
            -    %r = "runtime.reshape"(%0, %1) {allowzero = 0 : i64} : (tensor<2x3x4x!runtime.unknown>, tensor<2xi64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.reshape"(%0, %1) {allowzero = 0 : i64} : (tensor<2x3x4x!runtime.unknown>, tensor<2xi64>) -> tensor<6x4x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<6x4x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// A `0` in the target copies the input's dimension at that place.
///
/// - The result of `%r` is typed `tensor<2x12x!runtime.unknown>` instead of
///   unknown: `0` copies the first dimension, 2, so `-1` is 24 / 2 = 12.
/// - `%k` reads `%r` as `tensor<2x12x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn reshape_zero_keeps_a_dimension() {
    check(
        "reshape",
        "allowzero = 0 : i64",
        &[Shape("2x3x4"), Ints(&[0, -1])],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x3x4x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
                 %1 = "runtime.constant"() {value = dense<"0x0000000000000000FFFFFFFFFFFFFFFF"> : tensor<2xi64>} : () -> tensor<2xi64>
            -    %r = "runtime.reshape"(%0, %1) {allowzero = 0 : i64} : (tensor<2x3x4x!runtime.unknown>, tensor<2xi64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.reshape"(%0, %1) {allowzero = 0 : i64} : (tensor<2x3x4x!runtime.unknown>, tensor<2xi64>) -> tensor<2x12x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x12x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Reshaping a known vector becomes a constant with the same values in the new
/// shape.
///
/// - `%r` becomes a `runtime.constant` of type `tensor<2x2xi64>`: the input and
///   the target are known, and the same four values take the shape `2x2`.
/// - `%0` and `%1` are removed: nothing reads them once `%r` is a constant.
/// - `%k` reads `%r` as `tensor<2x2xi64>`: an operand's type follows its
///   definition.
#[test]
fn reshape_contents() {
    check(
        "reshape",
        "allowzero = 0 : i64",
        &[Ints(&[1, 2, 3, 4]), Ints(&[2, 2])],
        expect![[r#"
             module {
               func.func @main_graph() -> (tensor<*x!runtime.unknown>) {
            -    %0 = "runtime.constant"() {value = dense<"0x0100000000000000020000000000000003000000000000000400000000000000"> : tensor<4xi64>} : () -> tensor<4xi64>
            -    %1 = "runtime.constant"() {value = dense<"0x02000000000000000200000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
            -    %r = "runtime.reshape"(%0, %1) {allowzero = 0 : i64} : (tensor<4xi64>, tensor<2xi64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.constant"() {value = dense<"0x0100000000000000020000000000000003000000000000000400000000000000"> : tensor<2x2xi64>} : () -> tensor<2x2xi64>
            +    %k = "runtime.keep"(%r) : (tensor<2x2xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- squeeze_dims ----

/// Squeezing keeps the element type.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: the
///   element type is that of the input; nothing is known of the axes or the
///   shape.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn squeeze_dims_element() {
    check(
        "squeeze_dims",
        "",
        &[Element("f32"), Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>, %1: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.squeeze_dims"(%0, %1) : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.squeeze_dims"(%0, %1) : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The dimension named by `axes` is removed.
///
/// - The result of `%r` is typed `tensor<3x1x!runtime.unknown>` instead of
///   unknown: axis 0, of size one, is removed from `1x3x1`.
/// - `%k` reads `%r` as `tensor<3x1x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn squeeze_dims_shape() {
    check(
        "squeeze_dims",
        "",
        &[Shape("1x3x1"), Ints(&[0])],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<1x3x1x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
                 %1 = "runtime.constant"() {value = dense<"0x0000000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
            -    %r = "runtime.squeeze_dims"(%0, %1) : (tensor<1x3x1x!runtime.unknown>, tensor<1xi64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.squeeze_dims"(%0, %1) : (tensor<1x3x1x!runtime.unknown>, tensor<1xi64>) -> tensor<3x1x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<3x1x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Without `axes`, every dimension of size one is removed.
///
/// - The result of `%r` is typed `tensor<3x!runtime.unknown>` instead of
///   unknown: without axes, both dimensions of size one are removed from
///   `1x3x1`.
/// - `%k` reads `%r` as `tensor<3x!runtime.unknown>`: an operand's type follows
///   its definition.
#[test]
fn squeeze_dims_without_axes() {
    check(
        "squeeze_dims",
        "",
        &[Shape("1x3x1"), Omitted],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<1x3x1x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
                 %none1 = "runtime.none"() : () -> none
            -    %r = "runtime.squeeze_dims"(%0, %none1) : (tensor<1x3x1x!runtime.unknown>, none) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.squeeze_dims"(%0, %none1) : (tensor<1x3x1x!runtime.unknown>, none) -> tensor<3x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Squeezing a known one-element vector becomes a constant scalar.
///
/// - `%r` becomes a `runtime.constant` of type `tensor<i64>`: the value 7 is
///   known, and removing its only dimension makes it a scalar.
/// - `%0` and `%1` are removed: nothing reads them once `%r` is a constant.
/// - `%k` reads `%r` as `tensor<i64>`: an operand's type follows its
///   definition.
#[test]
fn squeeze_dims_contents() {
    check(
        "squeeze_dims",
        "",
        &[Ints(&[7]), Ints(&[0])],
        expect![[r#"
             module {
               func.func @main_graph() -> (tensor<*x!runtime.unknown>) {
            -    %0 = "runtime.constant"() {value = dense<"0x0700000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
            -    %1 = "runtime.constant"() {value = dense<"0x0000000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
            -    %r = "runtime.squeeze_dims"(%0, %1) : (tensor<1xi64>, tensor<1xi64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.constant"() {value = dense<"0x0700000000000000"> : tensor<i64>} : () -> tensor<i64>
            +    %k = "runtime.keep"(%r) : (tensor<i64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- unsqueeze_dims ----

/// Unsqueezing keeps the element type.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: the
///   element type is that of the input; nothing is known of the axes or the
///   shape.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn unsqueeze_dims_element() {
    check(
        "unsqueeze_dims",
        "",
        &[Element("f32"), Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>, %1: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.unsqueeze_dims"(%0, %1) : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.unsqueeze_dims"(%0, %1) : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// A dimension of size one is inserted where `axes` says.
///
/// - The result of `%r` is typed `tensor<1x3x!runtime.unknown>` instead of
///   unknown: a dimension of size one is inserted at place 0, before 3.
/// - `%k` reads `%r` as `tensor<1x3x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn unsqueeze_dims_shape() {
    check(
        "unsqueeze_dims",
        "",
        &[Shape("3"), Ints(&[0])],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<3x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
                 %1 = "runtime.constant"() {value = dense<"0x0000000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
            -    %r = "runtime.unsqueeze_dims"(%0, %1) : (tensor<3x!runtime.unknown>, tensor<1xi64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.unsqueeze_dims"(%0, %1) : (tensor<3x!runtime.unknown>, tensor<1xi64>) -> tensor<1x3x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<1x3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Unsqueezing a known scalar becomes a constant vector of one.
///
/// - `%r` becomes a `runtime.constant` of type `tensor<1xi64>`: the value 7 is
///   known, and it gets one dimension of size one.
/// - `%0` and `%1` are removed: nothing reads them once `%r` is a constant.
/// - `%k` reads `%r` as `tensor<1xi64>`: an operand's type follows its
///   definition.
#[test]
fn unsqueeze_dims_contents() {
    check(
        "unsqueeze_dims",
        "",
        &[Int(7), Ints(&[0])],
        expect![[r#"
             module {
               func.func @main_graph() -> (tensor<*x!runtime.unknown>) {
            -    %0 = "runtime.constant"() {value = dense<"0x0700000000000000"> : tensor<i64>} : () -> tensor<i64>
            -    %1 = "runtime.constant"() {value = dense<"0x0000000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
            -    %r = "runtime.unsqueeze_dims"(%0, %1) : (tensor<i64>, tensor<1xi64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.constant"() {value = dense<"0x0700000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
            +    %k = "runtime.keep"(%r) : (tensor<1xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- permute ----

/// Permuting keeps the element type.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: the
///   element type is that of the input; the shape is unknown.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn permute_element() {
    check(
        "permute",
        "perm = [1, 0]",
        &[Element("f32")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.permute"(%0) {perm = [1, 0]} : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.permute"(%0) {perm = [1, 0]} : (tensor<*xf32>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The dimensions are reordered as `perm` says.
///
/// - The result of `%r` is typed `tensor<4x2x3x!runtime.unknown>` instead of
///   unknown: `perm = [2, 0, 1]` takes the dimensions 4, 2 and 3 in that order.
/// - `%k` reads `%r` as `tensor<4x2x3x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn permute_shape() {
    check(
        "permute",
        "perm = [2, 0, 1]",
        &[Shape("2x3x4")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x3x4x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.permute"(%0) {perm = [2, 0, 1]} : (tensor<2x3x4x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.permute"(%0) {perm = [2, 0, 1]} : (tensor<2x3x4x!runtime.unknown>) -> tensor<4x2x3x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<4x2x3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// An empty `perm` reverses the dimensions.
///
/// - The result of `%r` is typed `tensor<4x3x2x!runtime.unknown>` instead of
///   unknown: an empty `perm` turns `2x3x4` into `4x3x2`.
/// - `%k` reads `%r` as `tensor<4x3x2x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn permute_empty_reverses() {
    check(
        "permute",
        "perm = []",
        &[Shape("2x3x4")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x3x4x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.permute"(%0) {perm = []} : (tensor<2x3x4x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.permute"(%0) {perm = []} : (tensor<2x3x4x!runtime.unknown>) -> tensor<4x3x2x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<4x3x2x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- expand ----

/// Expanding keeps the element type.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: the
///   element type is that of the input; the target shape is unknown.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn expand_element() {
    check(
        "expand",
        "",
        &[Element("f32"), Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>, %1: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.expand"(%0, %1) : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.expand"(%0, %1) : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The input's shape broadcasts with a known target shape.
///
/// - The result of `%r` is typed `tensor<2x3x!runtime.unknown>` instead of
///   unknown: the size one in `1x3` stretches to the 2 of the target.
/// - `%k` reads `%r` as `tensor<2x3x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn expand_shape() {
    check(
        "expand",
        "",
        &[Shape("1x3"), Ints(&[2, 3])],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<1x3x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
                 %1 = "runtime.constant"() {value = dense<"0x02000000000000000300000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
            -    %r = "runtime.expand"(%0, %1) : (tensor<1x3x!runtime.unknown>, tensor<2xi64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.expand"(%0, %1) : (tensor<1x3x!runtime.unknown>, tensor<2xi64>) -> tensor<2x3x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Expanding a known scalar becomes a constant with it repeated.
///
/// - `%r` becomes a `runtime.constant` of type `tensor<3xi64>`: the value 7 and
///   the target `[3]` are known, so 7 is repeated three times.
/// - `%0` and `%1` are removed: nothing reads them once `%r` is a constant.
/// - `%k` reads `%r` as `tensor<3xi64>`: an operand's type follows its
///   definition.
#[test]
fn expand_contents() {
    check(
        "expand",
        "",
        &[Int(7), Ints(&[3])],
        expect![[r#"
             module {
               func.func @main_graph() -> (tensor<*x!runtime.unknown>) {
            -    %0 = "runtime.constant"() {value = dense<"0x0700000000000000"> : tensor<i64>} : () -> tensor<i64>
            -    %1 = "runtime.constant"() {value = dense<"0x0300000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
            -    %r = "runtime.expand"(%0, %1) : (tensor<i64>, tensor<1xi64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.constant"() {value = dense<"0x070000000000000007000000000000000700000000000000"> : tensor<3xi64>} : () -> tensor<3xi64>
            +    %k = "runtime.keep"(%r) : (tensor<3xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- slice ----

/// Slicing keeps the element type, even with unknown bounds.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: the
///   element type is that of the input; nothing is known of the bounds or the
///   shape.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn slice_element() {
    check(
        "slice",
        "",
        &[Element("f32"), Unknown, Unknown, Omitted, Omitted],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>, %1: tensor<*x!runtime.unknown>, %2: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
                 %none3 = "runtime.none"() : () -> none
                 %none4 = "runtime.none"() : () -> none
            -    %r = "runtime.slice"(%0, %1, %2, %none3, %none4) : (tensor<*xf32>, tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>, none, none) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.slice"(%0, %1, %2, %none3, %none4) : (tensor<*xf32>, tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>, none, none) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Known bounds shorten the sliced axis and leave the others.
///
/// - The result of `%r` is typed `tensor<4x3x!runtime.unknown>` instead of
///   unknown: elements 0 to 3 of axis 1 are kept, so the 8 becomes 3 and the 4
///   stays.
/// - `%k` reads `%r` as `tensor<4x3x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn slice_shape() {
    check(
        "slice",
        "",
        &[Shape("4x8"), Ints(&[0]), Ints(&[3]), Ints(&[1]), Omitted],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<4x8x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
                 %1 = "runtime.constant"() {value = dense<"0x0000000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
                 %2 = "runtime.constant"() {value = dense<"0x0300000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
                 %3 = "runtime.constant"() {value = dense<"0x0100000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
                 %none4 = "runtime.none"() : () -> none
            -    %r = "runtime.slice"(%0, %1, %2, %3, %none4) : (tensor<4x8x!runtime.unknown>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, none) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.slice"(%0, %1, %2, %3, %none4) : (tensor<4x8x!runtime.unknown>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, none) -> tensor<4x3x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<4x3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Slicing a known vector becomes a constant of the elements kept.
///
/// - `%r` becomes a `runtime.constant` of type `tensor<2xi64>`: the input and
///   bounds are known: indices 1 and 2 hold 20 and 30.
/// - `%0`, `%1`, `%2`, `%none3` and `%none4` are removed: nothing reads them
///   once `%r` is a constant.
/// - `%k` reads `%r` as `tensor<2xi64>`: an operand's type follows its
///   definition.
#[test]
fn slice_contents() {
    check(
        "slice",
        "",
        &[
            Ints(&[10, 20, 30, 40]),
            Ints(&[1]),
            Ints(&[3]),
            Omitted,
            Omitted,
        ],
        expect![[r#"
             module {
               func.func @main_graph() -> (tensor<*x!runtime.unknown>) {
            -    %0 = "runtime.constant"() {value = dense<"0x0A0000000000000014000000000000001E000000000000002800000000000000"> : tensor<4xi64>} : () -> tensor<4xi64>
            -    %1 = "runtime.constant"() {value = dense<"0x0100000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
            -    %2 = "runtime.constant"() {value = dense<"0x0300000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
            -    %none3 = "runtime.none"() : () -> none
            -    %none4 = "runtime.none"() : () -> none
            -    %r = "runtime.slice"(%0, %1, %2, %none3, %none4) : (tensor<4xi64>, tensor<1xi64>, tensor<1xi64>, none, none) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.constant"() {value = dense<"0x14000000000000001E00000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
            +    %k = "runtime.keep"(%r) : (tensor<2xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// A negative step walks backwards, giving the constant in reverse.
///
/// - `%r` becomes a `runtime.constant` of type `tensor<3xi64>`: from the last
///   index, stepping by -1 to before the first, takes 3, 2 and 1.
/// - `%0`, `%1`, `%2`, `%3` and `%4` are removed: nothing reads them once `%r`
///   is a constant.
/// - `%k` reads `%r` as `tensor<3xi64>`: an operand's type follows its
///   definition.
#[test]
fn slice_backwards() {
    check(
        "slice",
        "",
        &[
            Ints(&[1, 2, 3]),
            Ints(&[-1]),
            Ints(&[-4]),
            Ints(&[0]),
            Ints(&[-1]),
        ],
        expect![[r#"
             module {
               func.func @main_graph() -> (tensor<*x!runtime.unknown>) {
            -    %0 = "runtime.constant"() {value = dense<"0x010000000000000002000000000000000300000000000000"> : tensor<3xi64>} : () -> tensor<3xi64>
            -    %1 = "runtime.constant"() {value = dense<"0xFFFFFFFFFFFFFFFF"> : tensor<1xi64>} : () -> tensor<1xi64>
            -    %2 = "runtime.constant"() {value = dense<"0xFCFFFFFFFFFFFFFF"> : tensor<1xi64>} : () -> tensor<1xi64>
            -    %3 = "runtime.constant"() {value = dense<"0x0000000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
            -    %4 = "runtime.constant"() {value = dense<"0xFFFFFFFFFFFFFFFF"> : tensor<1xi64>} : () -> tensor<1xi64>
            -    %r = "runtime.slice"(%0, %1, %2, %3, %4) : (tensor<3xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.constant"() {value = dense<"0x030000000000000002000000000000000100000000000000"> : tensor<3xi64>} : () -> tensor<3xi64>
            +    %k = "runtime.keep"(%r) : (tensor<3xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- take ----

/// Gathering has the element type of the data, not of the indices.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: the
///   element type is that of the data, not of the indices; the data's shape is
///   unknown.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn take_element() {
    check(
        "take",
        "axis = 0 : i64",
        &[Element("f32"), Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>, %1: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.take"(%0, %1) {axis = 0 : i64} : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.take"(%0, %1) {axis = 0 : i64} : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The shape of the indices replaces the gathered axis.
///
/// - The result of `%r` is typed `tensor<2x3x4x!runtime.unknown>` instead of
///   unknown: the gathered axis, 10, is replaced by the shape of the indices,
///   `2x3`.
/// - `%k` reads `%r` as `tensor<2x3x4x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn take_shape() {
    check(
        "take",
        "axis = 0 : i64",
        &[Shape("10x4"), Shape("2x3")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<10x4x!runtime.unknown>, %1: tensor<2x3x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.take"(%0, %1) {axis = 0 : i64} : (tensor<10x4x!runtime.unknown>, tensor<2x3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.take"(%0, %1) {axis = 0 : i64} : (tensor<10x4x!runtime.unknown>, tensor<2x3x!runtime.unknown>) -> tensor<2x3x4x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x3x4x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Gathering known indices from a known vector becomes a constant.
///
/// - `%r` becomes a `runtime.constant` of type `tensor<2xi64>`: data and
///   indices are known: index 2 holds 30 and index 0 holds 10.
/// - `%0` and `%1` are removed: nothing reads them once `%r` is a constant.
/// - `%k` reads `%r` as `tensor<2xi64>`: an operand's type follows its
///   definition.
#[test]
fn take_contents() {
    check(
        "take",
        "axis = 0 : i64",
        &[Ints(&[10, 20, 30]), Ints(&[2, 0])],
        expect![[r#"
             module {
               func.func @main_graph() -> (tensor<*x!runtime.unknown>) {
            -    %0 = "runtime.constant"() {value = dense<"0x0A0000000000000014000000000000001E00000000000000"> : tensor<3xi64>} : () -> tensor<3xi64>
            -    %1 = "runtime.constant"() {value = dense<"0x02000000000000000000000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
            -    %r = "runtime.take"(%0, %1) {axis = 0 : i64} : (tensor<3xi64>, tensor<2xi64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.constant"() {value = dense<"0x1E000000000000000A00000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
            +    %k = "runtime.keep"(%r) : (tensor<2xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// A negative scalar index counts from the end and gives a constant scalar.
///
/// - `%r` becomes a `runtime.constant` of type `tensor<i64>`: index -1 is the
///   last element, 30, and a scalar index gives a scalar.
/// - `%0` and `%1` are removed: nothing reads them once `%r` is a constant.
/// - `%k` reads `%r` as `tensor<i64>`: an operand's type follows its
///   definition.
#[test]
fn take_from_the_end() {
    check(
        "take",
        "axis = 0 : i64",
        &[Ints(&[10, 20, 30]), Int(-1)],
        expect![[r#"
             module {
               func.func @main_graph() -> (tensor<*x!runtime.unknown>) {
            -    %0 = "runtime.constant"() {value = dense<"0x0A0000000000000014000000000000001E00000000000000"> : tensor<3xi64>} : () -> tensor<3xi64>
            -    %1 = "runtime.constant"() {value = dense<"0xFFFFFFFFFFFFFFFF"> : tensor<i64>} : () -> tensor<i64>
            -    %r = "runtime.take"(%0, %1) {axis = 0 : i64} : (tensor<3xi64>, tensor<i64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.constant"() {value = dense<"0x1E00000000000000"> : tensor<i64>} : () -> tensor<i64>
            +    %k = "runtime.keep"(%r) : (tensor<i64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- range ----

/// A range has the type of its start and one dimension of unknown length.
///
/// - The result of `%r` is typed `tensor<?xi64>` instead of unknown: a range
///   has the type of its start, `i64`, and one dimension, of a length not
///   known.
/// - `%k` reads `%r` as `tensor<?xi64>`: an operand's type follows its
///   definition.
#[test]
fn range_element() {
    check(
        "range",
        "",
        &[Element("i64"), Unknown, Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xi64>, %1: tensor<*x!runtime.unknown>, %2: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.range"(%0, %1, %2) : (tensor<*xi64>, tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.range"(%0, %1, %2) : (tensor<*xi64>, tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>) -> tensor<?xi64>
            +    %k = "runtime.keep"(%r) : (tensor<?xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// With nothing known of the bounds, a range still has exactly one dimension.
///
/// - The result of `%r` is typed `tensor<?x!runtime.unknown>` instead of
///   unknown: a range always has one dimension; neither its length nor its type
///   is known.
/// - `%k` reads `%r` as `tensor<?x!runtime.unknown>`: an operand's type follows
///   its definition.
#[test]
fn range_shape() {
    check(
        "range",
        "",
        &[Unknown, Unknown, Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*x!runtime.unknown>, %1: tensor<*x!runtime.unknown>, %2: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.range"(%0, %1, %2) : (tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.range"(%0, %1, %2) : (tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>) -> tensor<?x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<?x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// A range between known bounds becomes a constant, its limit excluded.
///
/// - `%r` becomes a `runtime.constant` of type `tensor<3xi64>`: start 0, limit
///   3 and step 1 are known, giving 0, 1 and 2.
/// - `%0`, `%1` and `%2` are removed: nothing reads them once `%r` is a
///   constant.
/// - `%k` reads `%r` as `tensor<3xi64>`: an operand's type follows its
///   definition.
#[test]
fn range_contents() {
    check(
        "range",
        "",
        &[Int(0), Int(3), Int(1)],
        expect![[r#"
             module {
               func.func @main_graph() -> (tensor<*x!runtime.unknown>) {
            -    %0 = "runtime.constant"() {value = dense<"0x0000000000000000"> : tensor<i64>} : () -> tensor<i64>
            -    %1 = "runtime.constant"() {value = dense<"0x0300000000000000"> : tensor<i64>} : () -> tensor<i64>
            -    %2 = "runtime.constant"() {value = dense<"0x0100000000000000"> : tensor<i64>} : () -> tensor<i64>
            -    %r = "runtime.range"(%0, %1, %2) : (tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.constant"() {value = dense<"0x000000000000000001000000000000000200000000000000"> : tensor<3xi64>} : () -> tensor<3xi64>
            +    %k = "runtime.keep"(%r) : (tensor<3xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- mean_dim ----

/// A mean keeps the element type.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: the
///   element type is that of the input; its shape is unknown.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn mean_dim_element() {
    check(
        "mean_dim",
        "keepdims = 1 : i64, noop_with_empty_axes = 0 : i64",
        &[Element("f32"), Omitted],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>) -> (tensor<*x!runtime.unknown>) {
                 %none1 = "runtime.none"() : () -> none
            -    %r = "runtime.mean_dim"(%0, %none1) {keepdims = 1 : i64, noop_with_empty_axes = 0 : i64} : (tensor<*xf32>, none) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.mean_dim"(%0, %none1) {keepdims = 1 : i64, noop_with_empty_axes = 0 : i64} : (tensor<*xf32>, none) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// With `keepdims`, the axis of the mean stays with size one.
///
/// - The result of `%r` is typed `tensor<2x1x4x!runtime.unknown>` instead of
///   unknown: axis 1 is reduced and, with `keepdims = 1`, left as size one.
/// - `%k` reads `%r` as `tensor<2x1x4x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn mean_dim_shape() {
    check(
        "mean_dim",
        "keepdims = 1 : i64, noop_with_empty_axes = 0 : i64",
        &[Shape("2x3x4"), Ints(&[1])],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x3x4x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
                 %1 = "runtime.constant"() {value = dense<"0x0100000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
            -    %r = "runtime.mean_dim"(%0, %1) {keepdims = 1 : i64, noop_with_empty_axes = 0 : i64} : (tensor<2x3x4x!runtime.unknown>, tensor<1xi64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.mean_dim"(%0, %1) {keepdims = 1 : i64, noop_with_empty_axes = 0 : i64} : (tensor<2x3x4x!runtime.unknown>, tensor<1xi64>) -> tensor<2x1x4x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x1x4x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Without `keepdims`, the axis of the mean is removed.
///
/// - The result of `%r` is typed `tensor<2x4x!runtime.unknown>` instead of
///   unknown: axis 1 is reduced and, with `keepdims = 0`, removed.
/// - `%k` reads `%r` as `tensor<2x4x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn mean_dim_drops_the_dimension() {
    check(
        "mean_dim",
        "keepdims = 0 : i64, noop_with_empty_axes = 0 : i64",
        &[Shape("2x3x4"), Ints(&[1])],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x3x4x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
                 %1 = "runtime.constant"() {value = dense<"0x0100000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
            -    %r = "runtime.mean_dim"(%0, %1) {keepdims = 0 : i64, noop_with_empty_axes = 0 : i64} : (tensor<2x3x4x!runtime.unknown>, tensor<1xi64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.mean_dim"(%0, %1) {keepdims = 0 : i64, noop_with_empty_axes = 0 : i64} : (tensor<2x3x4x!runtime.unknown>, tensor<1xi64>) -> tensor<2x4x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x4x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Without axes, the mean reduces every dimension, giving a scalar.
///
/// - The result of `%r` is typed `tensor<!runtime.unknown>` instead of unknown:
///   no axes means every dimension is reduced and removed, leaving a scalar.
/// - `%k` reads `%r` as `tensor<!runtime.unknown>`: an operand's type follows
///   its definition.
#[test]
fn mean_dim_without_axes() {
    check(
        "mean_dim",
        "keepdims = 0 : i64, noop_with_empty_axes = 0 : i64",
        &[Shape("2x3x4"), Omitted],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x3x4x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
                 %none1 = "runtime.none"() : () -> none
            -    %r = "runtime.mean_dim"(%0, %none1) {keepdims = 0 : i64, noop_with_empty_axes = 0 : i64} : (tensor<2x3x4x!runtime.unknown>, none) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.mean_dim"(%0, %none1) {keepdims = 0 : i64, noop_with_empty_axes = 0 : i64} : (tensor<2x3x4x!runtime.unknown>, none) -> tensor<!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// With `noop_with_empty_axes` and no axes, the shape is unchanged.
///
/// - The result of `%r` is typed `tensor<2x3x!runtime.unknown>` instead of
///   unknown: there are no axes and `noop_with_empty_axes = 1`, so the shape
///   stays `2x3`.
/// - `%k` reads `%r` as `tensor<2x3x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn mean_dim_noop_without_axes() {
    check(
        "mean_dim",
        "keepdims = 1 : i64, noop_with_empty_axes = 1 : i64",
        &[Shape("2x3"), Omitted],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x3x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
                 %none1 = "runtime.none"() : () -> none
            -    %r = "runtime.mean_dim"(%0, %none1) {keepdims = 1 : i64, noop_with_empty_axes = 1 : i64} : (tensor<2x3x!runtime.unknown>, none) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.mean_dim"(%0, %none1) {keepdims = 1 : i64, noop_with_empty_axes = 1 : i64} : (tensor<2x3x!runtime.unknown>, none) -> tensor<2x3x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- sum_dim ----

/// A sum keeps the element type.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: the
///   element type is that of the input; its shape is unknown.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn sum_dim_element() {
    check(
        "sum_dim",
        "keepdims = 1 : i64, noop_with_empty_axes = 0 : i64",
        &[Element("f32"), Omitted],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>) -> (tensor<*x!runtime.unknown>) {
                 %none1 = "runtime.none"() : () -> none
            -    %r = "runtime.sum_dim"(%0, %none1) {keepdims = 1 : i64, noop_with_empty_axes = 0 : i64} : (tensor<*xf32>, none) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.sum_dim"(%0, %none1) {keepdims = 1 : i64, noop_with_empty_axes = 0 : i64} : (tensor<*xf32>, none) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// With `keepdims`, the axis of the sum stays with size one.
///
/// - The result of `%r` is typed `tensor<2x1x4x!runtime.unknown>` instead of
///   unknown: axis 1 is reduced and, with `keepdims = 1`, left as size one.
/// - `%k` reads `%r` as `tensor<2x1x4x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn sum_dim_shape() {
    check(
        "sum_dim",
        "keepdims = 1 : i64, noop_with_empty_axes = 0 : i64",
        &[Shape("2x3x4"), Ints(&[1])],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x3x4x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
                 %1 = "runtime.constant"() {value = dense<"0x0100000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
            -    %r = "runtime.sum_dim"(%0, %1) {keepdims = 1 : i64, noop_with_empty_axes = 0 : i64} : (tensor<2x3x4x!runtime.unknown>, tensor<1xi64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.sum_dim"(%0, %1) {keepdims = 1 : i64, noop_with_empty_axes = 0 : i64} : (tensor<2x3x4x!runtime.unknown>, tensor<1xi64>) -> tensor<2x1x4x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x1x4x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Without `keepdims`, the axis of the sum is removed.
///
/// - The result of `%r` is typed `tensor<2x4x!runtime.unknown>` instead of
///   unknown: axis 1 is reduced and, with `keepdims = 0`, removed.
/// - `%k` reads `%r` as `tensor<2x4x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn sum_dim_drops_the_dimension() {
    check(
        "sum_dim",
        "keepdims = 0 : i64, noop_with_empty_axes = 0 : i64",
        &[Shape("2x3x4"), Ints(&[1])],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x3x4x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
                 %1 = "runtime.constant"() {value = dense<"0x0100000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
            -    %r = "runtime.sum_dim"(%0, %1) {keepdims = 0 : i64, noop_with_empty_axes = 0 : i64} : (tensor<2x3x4x!runtime.unknown>, tensor<1xi64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.sum_dim"(%0, %1) {keepdims = 0 : i64, noop_with_empty_axes = 0 : i64} : (tensor<2x3x4x!runtime.unknown>, tensor<1xi64>) -> tensor<2x4x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x4x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Without axes, the sum reduces every dimension, giving a scalar.
///
/// - The result of `%r` is typed `tensor<!runtime.unknown>` instead of unknown:
///   no axes means every dimension is reduced and removed, leaving a scalar.
/// - `%k` reads `%r` as `tensor<!runtime.unknown>`: an operand's type follows
///   its definition.
#[test]
fn sum_dim_without_axes() {
    check(
        "sum_dim",
        "keepdims = 0 : i64, noop_with_empty_axes = 0 : i64",
        &[Shape("2x3x4"), Omitted],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x3x4x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
                 %none1 = "runtime.none"() : () -> none
            -    %r = "runtime.sum_dim"(%0, %none1) {keepdims = 0 : i64, noop_with_empty_axes = 0 : i64} : (tensor<2x3x4x!runtime.unknown>, none) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.sum_dim"(%0, %none1) {keepdims = 0 : i64, noop_with_empty_axes = 0 : i64} : (tensor<2x3x4x!runtime.unknown>, none) -> tensor<!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// With `noop_with_empty_axes` and no axes, the shape is unchanged.
///
/// - The result of `%r` is typed `tensor<2x3x!runtime.unknown>` instead of
///   unknown: there are no axes and `noop_with_empty_axes = 1`, so the shape
///   stays `2x3`.
/// - `%k` reads `%r` as `tensor<2x3x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn sum_dim_noop_without_axes() {
    check(
        "sum_dim",
        "keepdims = 1 : i64, noop_with_empty_axes = 1 : i64",
        &[Shape("2x3"), Omitted],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x3x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
                 %none1 = "runtime.none"() : () -> none
            -    %r = "runtime.sum_dim"(%0, %none1) {keepdims = 1 : i64, noop_with_empty_axes = 1 : i64} : (tensor<2x3x!runtime.unknown>, none) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.sum_dim"(%0, %none1) {keepdims = 1 : i64, noop_with_empty_axes = 1 : i64} : (tensor<2x3x!runtime.unknown>, none) -> tensor<2x3x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- argmin ----

/// Positions are `i64`, whatever is searched.
///
/// - The result of `%r` is typed `tensor<*xi64>` instead of unknown: positions
///   are always `i64`; the shape of the input is unknown.
/// - `%k` reads `%r` as `tensor<*xi64>`: an operand's type follows its
///   definition.
#[test]
fn argmin_element() {
    check(
        "argmin",
        "axis = -1 : i64, keepdims = 0 : i64, select_last_index = 0 : i64",
        &[Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.argmin"(%0) {axis = -1 : i64, keepdims = 0 : i64, select_last_index = 0 : i64} : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.argmin"(%0) {axis = -1 : i64, keepdims = 0 : i64, select_last_index = 0 : i64} : (tensor<*x!runtime.unknown>) -> tensor<*xi64>
            +    %k = "runtime.keep"(%r) : (tensor<*xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The searched axis is removed from the shape.
///
/// - The result of `%r` is typed `tensor<2xi64>` instead of unknown: the last
///   axis is searched and removed from `2x3`; positions are `i64`.
/// - `%k` reads `%r` as `tensor<2xi64>`: an operand's type follows its
///   definition.
#[test]
fn argmin_shape() {
    check(
        "argmin",
        "axis = -1 : i64, keepdims = 0 : i64, select_last_index = 0 : i64",
        &[Shape("2x3")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x3x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.argmin"(%0) {axis = -1 : i64, keepdims = 0 : i64, select_last_index = 0 : i64} : (tensor<2x3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.argmin"(%0) {axis = -1 : i64, keepdims = 0 : i64, select_last_index = 0 : i64} : (tensor<2x3x!runtime.unknown>) -> tensor<2xi64>
            +    %k = "runtime.keep"(%r) : (tensor<2xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// With `keepdims`, the searched axis stays with size one.
///
/// - The result of `%r` is typed `tensor<2x1xi64>` instead of unknown: the
///   searched axis stays as size one because of `keepdims = 1`.
/// - `%k` reads `%r` as `tensor<2x1xi64>`: an operand's type follows its
///   definition.
#[test]
fn argmin_keeps_the_dimension() {
    check(
        "argmin",
        "axis = -1 : i64, keepdims = 1 : i64, select_last_index = 0 : i64",
        &[Shape("2x3")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x3x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.argmin"(%0) {axis = -1 : i64, keepdims = 1 : i64, select_last_index = 0 : i64} : (tensor<2x3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.argmin"(%0) {axis = -1 : i64, keepdims = 1 : i64, select_last_index = 0 : i64} : (tensor<2x3x!runtime.unknown>) -> tensor<2x1xi64>
            +    %k = "runtime.keep"(%r) : (tensor<2x1xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- matmul ----

/// One operand's element type decides that of the matrix product.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: `%0` is
///   `f32`, and both operands and the product share one element type; no shape
///   is known.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn matmul_element() {
    check(
        "matmul",
        "",
        &[Element("f32"), Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>, %1: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.matmul"(%0, %1) : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.matmul"(%0, %1) : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The product has the rows of the left matrix and the columns of the right.
///
/// - The result of `%r` is typed `tensor<2x3x5x!runtime.unknown>` instead of
///   unknown: rows 3 come from `2x3x4`, columns 5 from `4x5`, and the batch 2
///   is kept.
/// - `%k` reads `%r` as `tensor<2x3x5x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn matmul_shape() {
    check(
        "matmul",
        "",
        &[Shape("2x3x4"), Shape("4x5")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x3x4x!runtime.unknown>, %1: tensor<4x5x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.matmul"(%0, %1) : (tensor<2x3x4x!runtime.unknown>, tensor<4x5x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.matmul"(%0, %1) : (tensor<2x3x4x!runtime.unknown>, tensor<4x5x!runtime.unknown>) -> tensor<2x3x5x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<2x3x5x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// A vector on the left acts as a row, which the result leaves out.
///
/// - The result of `%r` is typed `tensor<5x!runtime.unknown>` instead of
///   unknown: the vector counts as one row, which is left out, leaving the 5
///   columns.
/// - `%k` reads `%r` as `tensor<5x!runtime.unknown>`: an operand's type follows
///   its definition.
#[test]
fn matmul_vector_on_the_left() {
    check(
        "matmul",
        "",
        &[Shape("4"), Shape("4x5")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<4x!runtime.unknown>, %1: tensor<4x5x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.matmul"(%0, %1) : (tensor<4x!runtime.unknown>, tensor<4x5x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.matmul"(%0, %1) : (tensor<4x!runtime.unknown>, tensor<4x5x!runtime.unknown>) -> tensor<5x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<5x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- matmul_nbits ----

/// The product has the element type of the activations.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: the
///   product has the element type of the activations, `f32`; their shape is
///   unknown.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn matmul_nbits_element() {
    check(
        "matmul_nbits",
        "N = 3072 : i64",
        &[Element("f32")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.matmul_nbits"(%0) {N = 3072 : i64} : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.matmul_nbits"(%0) {N = 3072 : i64} : (tensor<*xf32>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The last dimension of the activations becomes `N`.
///
/// - The result of `%r` is typed `tensor<1x?x3072x!runtime.unknown>` instead of
///   unknown: the last dimension of `1x?x1024` becomes `N = 3072`.
/// - `%k` reads `%r` as `tensor<1x?x3072x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn matmul_nbits_shape() {
    check(
        "matmul_nbits",
        "N = 3072 : i64",
        &[Shape("1x?x1024")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<1x?x1024x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.matmul_nbits"(%0) {N = 3072 : i64} : (tensor<1x?x1024x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.matmul_nbits"(%0) {N = 3072 : i64} : (tensor<1x?x1024x!runtime.unknown>) -> tensor<1x?x3072x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<1x?x3072x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- gather_block_quantized ----

/// Looked-up values have the element type of the scales.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: the
///   element type is that of the scales, `f32`; no shape is known.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn gather_block_quantized_element() {
    check(
        "gather_block_quantized",
        "bits = 4 : i64",
        &[Unknown, Unknown, Element("f32")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*x!runtime.unknown>, %1: tensor<*x!runtime.unknown>, %2: tensor<*xf32>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.gather_block_quantized"(%0, %1, %2) {bits = 4 : i64} : (tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>, tensor<*xf32>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.gather_block_quantized"(%0, %1, %2) {bits = 4 : i64} : (tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>, tensor<*xf32>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The indices' shape replaces the rows; each packed byte holds two 4-bit
/// values.
///
/// - The result of `%r` is typed `tensor<1x13x1024x!runtime.unknown>` instead
///   of unknown: the indices give `1x13`, and a row of 512 bytes holds 1024
///   values of 4 bits.
/// - `%k` reads `%r` as `tensor<1x13x1024x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn gather_block_quantized_shape() {
    check(
        "gather_block_quantized",
        "bits = 4 : i64",
        &[Shape("2048x512"), Shape("1x13"), Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2048x512x!runtime.unknown>, %1: tensor<1x13x!runtime.unknown>, %2: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.gather_block_quantized"(%0, %1, %2) {bits = 4 : i64} : (tensor<2048x512x!runtime.unknown>, tensor<1x13x!runtime.unknown>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.gather_block_quantized"(%0, %1, %2) {bits = 4 : i64} : (tensor<2048x512x!runtime.unknown>, tensor<1x13x!runtime.unknown>, tensor<*x!runtime.unknown>) -> tensor<1x13x1024x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<1x13x1024x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- update_slice ----

/// Writing a slice keeps the shape and element type of what is written into.
///
/// - The result of `%r` is typed `tensor<3xi64>`, as the data is, though neither
///   the update nor the starts say anything.
/// - `%k` reads `%r` as `tensor<3xi64>`: an operand's type follows its
///   definition.
#[test]
fn update_slice_keeps_the_type_of_the_data() {
    check(
        "update_slice",
        "",
        &[Ints(&[4, 5, 6]), Unknown, Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%1: tensor<*x!runtime.unknown>, %2: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
                 %0 = "runtime.constant"() {value = dense<"0x040000000000000005000000000000000600000000000000"> : tensor<3xi64>} : () -> tensor<3xi64>
            -    %r = "runtime.update_slice"(%0, %1, %2) : (tensor<3xi64>, tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.update_slice"(%0, %1, %2) : (tensor<3xi64>, tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>) -> tensor<3xi64>
            +    %k = "runtime.keep"(%r) : (tensor<3xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- scatter_nd ----

/// Scattering keeps the element type of the data written into.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: the
///   element type is that of the data; its shape is unknown.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn scatter_nd_element() {
    check(
        "scatter_nd",
        "",
        &[Element("f32"), Unknown, Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>, %1: tensor<*x!runtime.unknown>, %2: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.scatter_nd"(%0, %1, %2) : (tensor<*xf32>, tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.scatter_nd"(%0, %1, %2) : (tensor<*xf32>, tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Scattering keeps the shape of the data written into.
///
/// - The result of `%r` is typed `tensor<4x2x!runtime.unknown>` instead of
///   unknown: writing into the data does not change its shape, `4x2`.
/// - `%k` reads `%r` as `tensor<4x2x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn scatter_nd_shape() {
    check(
        "scatter_nd",
        "",
        &[Shape("4x2"), Shape("1x1"), Shape("1x2")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<4x2x!runtime.unknown>, %1: tensor<1x1x!runtime.unknown>, %2: tensor<1x2x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.scatter_nd"(%0, %1, %2) : (tensor<4x2x!runtime.unknown>, tensor<1x1x!runtime.unknown>, tensor<1x2x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.scatter_nd"(%0, %1, %2) : (tensor<4x2x!runtime.unknown>, tensor<1x1x!runtime.unknown>, tensor<1x2x!runtime.unknown>) -> tensor<4x2x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<4x2x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

// ---- cat ----

/// One input's element type decides that of the joined tensor.
///
/// - The result of `%r` is typed `tensor<*xf32>` instead of unknown: `%0` is
///   `f32`, and all inputs and the result share one element type; no shape is
///   known.
/// - `%k` reads `%r` as `tensor<*xf32>`: an operand's type follows its
///   definition.
#[test]
fn cat_element() {
    check(
        "cat",
        "axis = 0 : i64",
        &[Element("f32"), Unknown],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<*xf32>, %1: tensor<*x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.cat"(%0, %1) {axis = 0 : i64} : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.cat"(%0, %1) {axis = 0 : i64} : (tensor<*xf32>, tensor<*x!runtime.unknown>) -> tensor<*xf32>
            +    %k = "runtime.keep"(%r) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// The sizes along the axis add up; the others are shared.
///
/// - The result of `%r` is typed `tensor<7x3x!runtime.unknown>` instead of
///   unknown: along axis 0 the sizes add to 2 + 5 = 7; the other dimension, 3,
///   is shared.
/// - `%k` reads `%r` as `tensor<7x3x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn cat_shape() {
    check(
        "cat",
        "axis = 0 : i64",
        &[Shape("2x3"), Shape("5x3")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<2x3x!runtime.unknown>, %1: tensor<5x3x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.cat"(%0, %1) {axis = 0 : i64} : (tensor<2x3x!runtime.unknown>, tensor<5x3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.cat"(%0, %1) {axis = 0 : i64} : (tensor<2x3x!runtime.unknown>, tensor<5x3x!runtime.unknown>) -> tensor<7x3x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<7x3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// An unknown size along the axis leaves that sum unknown.
///
/// - The result of `%r` is typed `tensor<?x3x!runtime.unknown>` instead of
///   unknown: one size along axis 0 is unknown, so the sum is; the other
///   dimension is 3.
/// - `%k` reads `%r` as `tensor<?x3x!runtime.unknown>`: an operand's type
///   follows its definition.
#[test]
fn cat_unknown_dimension() {
    check(
        "cat",
        "axis = 0 : i64",
        &[Shape("?x3"), Shape("2x3")],
        expect![[r#"
             module {
               func.func @main_graph(%0: tensor<?x3x!runtime.unknown>, %1: tensor<2x3x!runtime.unknown>) -> (tensor<*x!runtime.unknown>) {
            -    %r = "runtime.cat"(%0, %1) {axis = 0 : i64} : (tensor<?x3x!runtime.unknown>, tensor<2x3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.cat"(%0, %1) {axis = 0 : i64} : (tensor<?x3x!runtime.unknown>, tensor<2x3x!runtime.unknown>) -> tensor<?x3x!runtime.unknown>
            +    %k = "runtime.keep"(%r) : (tensor<?x3x!runtime.unknown>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}

/// Joining known vectors becomes a constant.
///
/// - `%r` becomes a `runtime.constant` of type `tensor<3xi64>`: both inputs are
///   known, so their elements follow one another: 1, then 2 and 3.
/// - `%0` and `%1` are removed: nothing reads them once `%r` is a constant.
/// - `%k` reads `%r` as `tensor<3xi64>`: an operand's type follows its
///   definition.
#[test]
fn cat_contents() {
    check(
        "cat",
        "axis = 0 : i64",
        &[Ints(&[1]), Ints(&[2, 3])],
        expect![[r#"
             module {
               func.func @main_graph() -> (tensor<*x!runtime.unknown>) {
            -    %0 = "runtime.constant"() {value = dense<"0x0100000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
            -    %1 = "runtime.constant"() {value = dense<"0x02000000000000000300000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
            -    %r = "runtime.cat"(%0, %1) {axis = 0 : i64} : (tensor<1xi64>, tensor<2xi64>) -> tensor<*x!runtime.unknown>
            -    %k = "runtime.keep"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
            +    %r = "runtime.constant"() {value = dense<"0x010000000000000002000000000000000300000000000000"> : tensor<3xi64>} : () -> tensor<3xi64>
            +    %k = "runtime.keep"(%r) : (tensor<3xi64>) -> tensor<*x!runtime.unknown>
                 "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
               }
             }
        "#]],
    );
}
