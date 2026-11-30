//! Snapshot tests: each compares a whole output with the one written here. After
//! a change that is meant to alter them, `UPDATE_EXPECT=1 cargo test` rewrites
//! them in place, to be reviewed like any other change.

mod ops;

use std::fmt::Write as _;

use expect_test::{Expect, expect};

use super::*;

/// The causal mask of an attention layer, as an exporter writes it: computed
/// at run time, from the shape of an input whose first dimension is unknown.
const MASK: &str = r#"module {
  func.func @main_graph(%arg0: tensor<?x4xi64>, %arg1: tensor<4x4xf32>) -> (tensor<4x4xf32>) {
    %0 = "runtime.shape"(%arg0) {start = 0 : i64, end = 9223372036854775807 : i64} : (tensor<?x4xi64>) -> tensor<*x!runtime.unknown>
    %1 = "runtime.constant"() {value = dense<"0x0100000000000000"> : tensor<i64>} : () -> tensor<i64>
    %2 = "runtime.take"(%0, %1) {axis = 0 : i64} : (tensor<*x!runtime.unknown>, tensor<i64>) -> tensor<*x!runtime.unknown>
    %3 = "runtime.constant"() {value = dense<"0x0000000000000000"> : tensor<i64>} : () -> tensor<i64>
    %4 = "runtime.range"(%3, %2, %1) : (tensor<i64>, tensor<*x!runtime.unknown>, tensor<i64>) -> tensor<*x!runtime.unknown>
    %5 = "runtime.constant"() {value = dense<"0x04000000000000000100000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
    %6 = "runtime.reshape"(%4, %5) {allowzero = 0 : i64} : (tensor<*x!runtime.unknown>, tensor<2xi64>) -> tensor<*x!runtime.unknown>
    %7 = "runtime.lower_equal"(%4, %6) : (tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
    %8 = "runtime.constant"() {value = dense<"0x00000000"> : tensor<f32>} : () -> tensor<f32>
    %9 = "runtime.constant"() {value = dense<"0xFFFF7FFF"> : tensor<f32>} : () -> tensor<f32>
    %10 = "runtime.select"(%7, %8, %9) : (tensor<*x!runtime.unknown>, tensor<f32>, tensor<f32>) -> tensor<*x!runtime.unknown>
    %11 = "runtime.add"(%arg1, %10) : (tensor<4x4xf32>, tensor<*x!runtime.unknown>) -> tensor<4x4xf32>
    "func.return"(%11) : (tensor<4x4xf32>) -> ()
  }
}
"#;

/// Runs the pass; returns the module, what it printed, and whether it says it
/// modified the module.
fn infer(text: &str, debug: bool) -> Result<(String, String, bool)> {
    let mut module = Module::parse(text).unwrap();
    let mut context = OptContext::new(debug);
    let modified = Infer.run(&mut module, &mut context)?;
    Ok((module.to_string(), context.output().to_string(), modified))
}

#[test]
fn leaves_a_module_with_private_functions_alone() {
    // On its own, the constant's type would be refined.
    let text = r#"module {
  func.func private @one() -> (tensor<*x!runtime.unknown>) {
    %0 = "runtime.constant"() {value = dense<"0x0000803F"> : tensor<1xf32>} : () -> tensor<*x!runtime.unknown>
    "func.return"(%0) : (tensor<*x!runtime.unknown>) -> ()
  }
  func.func @main_graph() -> (tensor<*x!runtime.unknown>) {
    %0 = "func.call"() {callee = @one} : () -> tensor<*x!runtime.unknown>
    "func.return"(%0) : (tensor<*x!runtime.unknown>) -> ()
  }
}
"#;
    let (module, printed, modified) = infer(text, false).unwrap();
    assert_eq!(module, text);
    assert!(!modified);
    assert!(printed.contains("skipped"), "{printed}");
}

/// A module of `body`, with `arguments` and returning `%result` as `r#type`.
fn module(arguments: &str, body: &[&str], result: &str, r#type: &str) -> String {
    let mut text = format!("module {{\n  func.func @main_graph({arguments}) -> ({type}) {{\n");
    for line in body {
        text += &format!("    {line}\n");
    }
    text += &format!("    \"func.return\"({result}) : ({type}) -> ()\n  }}\n}}\n");
    text
}

/// Runs the pass, which has to modify the module, and compares the module it
/// leaves and what it prints.
fn check(input: &str, rewritten: Expect, printed: Expect) {
    let (text, output, modified) = infer(input, false).unwrap();
    assert!(modified);
    rewritten.assert_eq(&text);
    printed.assert_eq(&output);
}

/// A mask computed from the shape of an input is folded into one constant, and
/// the operations that computed it are removed. The mask is zero where a column
/// is at most the row, the lowest `f32` elsewhere.
///
/// - `%10` becomes a constant `4x4` mask: the length of the positions, 4, is a
///   dimension of an input, so the range, the reshape, the comparison and the
///   selection are all known.
/// - `%0` to `%9` are removed: only the computation of `%10` read them.
/// - `%11` reads `%10` as `tensor<4x4xf32>`, the type it now has.
/// - `%11` is not folded: it reads the argument `%arg1`, and it is returned.
#[test]
fn folds_a_causal_mask_into_a_constant() {
    check(
        MASK,
        expect![[r#"
            module {
              func.func @main_graph(%arg0: tensor<?x4xi64>, %arg1: tensor<4x4xf32>) -> (tensor<4x4xf32>) {
                %10 = "runtime.constant"() {value = dense<"0x00000000FFFF7FFFFFFF7FFFFFFF7FFF0000000000000000FFFF7FFFFFFF7FFF000000000000000000000000FFFF7FFF00000000000000000000000000000000"> : tensor<4x4xf32>} : () -> tensor<4x4xf32>
                %11 = "runtime.add"(%arg1, %10) : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
                "func.return"(%11) : (tensor<4x4xf32>) -> ()
              }
            }
        "#]],
        expect![[r#"
            42 variables, 49 constraints, 39 variables known after solving
            0 types refined, 1 operations folded, 10 removed
        "#]],
    );
}

/// Of two dimensions read from an input, only the known one is folded.
///
/// - `%0` is typed `tensor<2xi64>`: the input has two dimensions.
/// - `%2` is typed `tensor<i64>` but not folded: it is the unknown batch size.
/// - `%4` becomes the constant 4, the dimension the input's type states.
/// - `%3` is removed: only `%4` read it.
/// - The operands of `%2` and `%5` take the types of their definitions.
/// - `%5` keeps its type, because the signature fixes the type of a returned
///   value.
#[test]
fn leaves_what_depends_on_an_unknown_dimension() {
    let text = module(
        "%arg0: tensor<?x4xi64>",
        &[
            "%0 = \"runtime.shape\"(%arg0) {start = 0 : i64, end = 9223372036854775807 : i64} : (tensor<?x4xi64>) -> tensor<*x!runtime.unknown>",
            "%1 = \"runtime.constant\"() {value = dense<\"0x0000000000000000\"> : tensor<i64>} : () -> tensor<i64>",
            "%2 = \"runtime.take\"(%0, %1) {axis = 0 : i64} : (tensor<*x!runtime.unknown>, tensor<i64>) -> tensor<*x!runtime.unknown>",
            "%3 = \"runtime.constant\"() {value = dense<\"0x0100000000000000\"> : tensor<i64>} : () -> tensor<i64>",
            "%4 = \"runtime.take\"(%0, %3) {axis = 0 : i64} : (tensor<*x!runtime.unknown>, tensor<i64>) -> tensor<*x!runtime.unknown>",
            "%5 = \"runtime.add\"(%2, %4) : (tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>",
        ],
        "%5",
        "tensor<*x!runtime.unknown>",
    );
    // The batch size, `%2`, is not known; the other dimension, `%4`, is.
    check(
        &text,
        expect![[r#"
            module {
              func.func @main_graph(%arg0: tensor<?x4xi64>) -> (tensor<*x!runtime.unknown>) {
                %0 = "runtime.shape"(%arg0) {start = 0 : i64, end = 9223372036854775807 : i64} : (tensor<?x4xi64>) -> tensor<2xi64>
                %1 = "runtime.constant"() {value = dense<"0x0000000000000000"> : tensor<i64>} : () -> tensor<i64>
                %2 = "runtime.take"(%0, %1) {axis = 0 : i64} : (tensor<2xi64>, tensor<i64>) -> tensor<i64>
                %4 = "runtime.constant"() {value = dense<"0x0400000000000000"> : tensor<i64>} : () -> tensor<i64>
                %5 = "runtime.add"(%2, %4) : (tensor<i64>, tensor<i64>) -> tensor<*x!runtime.unknown>
                "func.return"(%5) : (tensor<*x!runtime.unknown>) -> ()
              }
            }
        "#]],
        expect![[r#"
            21 variables, 21 constraints, 20 variables known after solving
            2 types refined, 1 operations folded, 1 removed
        "#]],
    );
}

/// With debugging on, every constraint is printed before the summary; the test
/// above shows that without it only the summary is.
#[test]
fn prints_the_constraint_graph_when_debugging() {
    let (_, printed, _) = infer(MASK, true).unwrap();
    expect![[r#"
        constraint graph: 14 values, 42 variables, 49 constraints
        line 2: arguments
          element(%arg0) = i64
          shape(%arg0) = [?, 4]
          element(%arg1) = f32
          shape(%arg1) = [4, 4]
        line 3: %0 = runtime.shape(%arg0)
          element(%0) = i64
          shape(%0) <- shape_length[0..9223372036854775807](%arg0)
          contents(%0) <- shape_of[0..9223372036854775807](%arg0)
        line 4: %1 = runtime.constant()
          element(%1) = i64
          shape(%1) = []
          contents(%1) = [1]
        line 5: %2 = runtime.take(%0, %1)
          shape(%2) <- take[axis=0](%0, %1)
          contents(%2) <- take_contents[axis=0](%0, %1)
          element(%2) == element(%0)
        line 6: %3 = runtime.constant()
          element(%3) = i64
          shape(%3) = []
          contents(%3) = [0]
        line 7: %4 = runtime.range(%3, %2, %1)
          shape(%4) = [?]
          shape(%4) <- range_length(%3, %2, %1)
          contents(%4) <- range_contents(%3, %2, %1)
          element(%4) == element(%3)
          element(%3) == element(%2)
          element(%3) == element(%1)
        line 8: %5 = runtime.constant()
          element(%5) = i64
          shape(%5) = [2]
          contents(%5) = [4, 1]
        line 9: %6 = runtime.reshape(%4, %5)
          shape(%6) <- reshape[allowzero=0](%4, %5)
          contents(%6) == contents(%4)
          element(%6) == element(%4)
        line 10: %7 = runtime.lower_equal(%4, %6)
          shape(%7) <- broadcast(%4, %6)
          element(%7) = i1
          element(%4) == element(%6)
          contents(%7) <- lower_equal(%4, %6)
        line 11: %8 = runtime.constant()
          element(%8) = f32
          shape(%8) = []
          contents(%8) = [0.0]
        line 12: %9 = runtime.constant()
          element(%9) = f32
          shape(%9) = []
          contents(%9) = [-3.4028234663852886e38]
        line 13: %10 = runtime.select(%7, %8, %9)
          shape(%10) <- broadcast(%7, %8, %9)
          element(%7) = i1
          element(%10) == element(%8)
          element(%8) == element(%9)
          contents(%10) <- select(%7, %8, %9)
        line 14: %11 = runtime.add(%arg1, %10)
          element(%11) = f32
          shape(%11) = [4, 4]
          shape(%11) <- broadcast(%arg1, %10)
          element(%11) == element(%arg1)
          element(%arg1) == element(%10)
          contents(%11) <- add(%arg1, %10)
        42 variables, 49 constraints, 39 variables known after solving
        0 types refined, 1 operations folded, 10 removed
    "#]]
    .assert_eq(&printed);
}

/// A declared type that contradicts what follows from the module fails the pass:
/// the input has two dimensions, so its shape has two elements, not three.
#[test]
fn facts_that_disagree_are_an_error() {
    let text = module(
        "%arg0: tensor<?x4xi64>",
        &[
            "%0 = \"runtime.shape\"(%arg0) {start = 0 : i64, end = 9223372036854775807 : i64} : (tensor<?x4xi64>) -> tensor<3xi64>",
        ],
        "%0",
        "tensor<3xi64>",
    );
    let error = format!("{:#}", infer(&text, false).unwrap_err());
    expect!["line 3: shape(%0) <- shape_length[0..9223372036854775807](%arg0): known as [3], but also as [2]"]
        .assert_eq(&error);
}

/// Folding matches the runtime: integers wrap, division by zero is left to run
/// time, and slices may walk backwards.
///
/// - `%2` becomes the constant -2147483648: the sum wraps around, as in the
///   runtime.
/// - `%0` is removed: only `%2` read it.
/// - `%4` is typed `tensor<i32>` but not folded: dividing by zero is an error
///   at run time.
/// - `%11` becomes the constant `[50, 30, 10]`: a backwards slice, then a cast
///   to `i32`.
/// - `%5` to `%10` are removed: only the computation of `%11` read them.
/// - `%12` and `%13` are typed from their operands, but their values depend on
///   `%4` and `%arg0`, which are unknown.
/// - Operand types follow the definitions; `%14`, which is returned, keeps its
///   type.
#[test]
fn computes_as_the_runtime_does() {
    let text = module(
        "%arg0: tensor<3xi32>",
        &[
            // 2147483647 + 1 wraps around.
            "%0 = \"runtime.constant\"() {value = dense<\"0xFFFFFF7F\"> : tensor<i32>} : () -> tensor<i32>",
            "%1 = \"runtime.constant\"() {value = dense<\"0x01000000\"> : tensor<i32>} : () -> tensor<i32>",
            "%2 = \"runtime.add\"(%0, %1) : (tensor<i32>, tensor<i32>) -> tensor<*x!runtime.unknown>",
            // Dividing by zero fails when the program runs, so it is left to.
            "%3 = \"runtime.constant\"() {value = dense<\"0x00000000\"> : tensor<i32>} : () -> tensor<i32>",
            "%4 = \"runtime.div\"(%1, %3) : (tensor<i32>, tensor<i32>) -> tensor<*x!runtime.unknown>",
            // [10, 20, 30, 40, 50][4:-10:-2] is [50, 30, 10].
            "%5 = \"runtime.constant\"() {value = dense<\"0x0A0000000000000014000000000000001E0000000000000028000000000000003200000000000000\"> : tensor<5xi64>} : () -> tensor<5xi64>",
            "%6 = \"runtime.constant\"() {value = dense<\"0x0400000000000000\"> : tensor<1xi64>} : () -> tensor<1xi64>",
            "%7 = \"runtime.constant\"() {value = dense<\"0xF6FFFFFFFFFFFFFF\"> : tensor<1xi64>} : () -> tensor<1xi64>",
            "%8 = \"runtime.constant\"() {value = dense<\"0x0000000000000000\"> : tensor<1xi64>} : () -> tensor<1xi64>",
            "%9 = \"runtime.constant\"() {value = dense<\"0xFEFFFFFFFFFFFFFF\"> : tensor<1xi64>} : () -> tensor<1xi64>",
            "%10 = \"runtime.slice\"(%5, %6, %7, %8, %9) : (tensor<5xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<*x!runtime.unknown>",
            "%11 = \"runtime.cast\"(%10) {dtype = i32} : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>",
            "%12 = \"runtime.add\"(%2, %4) : (tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>",
            "%13 = \"runtime.add\"(%arg0, %11) : (tensor<3xi32>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>",
            "%14 = \"runtime.mul\"(%12, %13) : (tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>",
        ],
        "%14",
        "tensor<*x!runtime.unknown>",
    );
    let (text, _, _) = infer(&text, false).unwrap();
    expect![[r#"
        module {
          func.func @main_graph(%arg0: tensor<3xi32>) -> (tensor<*x!runtime.unknown>) {
            %1 = "runtime.constant"() {value = dense<"0x01000000"> : tensor<i32>} : () -> tensor<i32>
            %2 = "runtime.constant"() {value = dense<"0x00000080"> : tensor<i32>} : () -> tensor<i32>
            %3 = "runtime.constant"() {value = dense<"0x00000000"> : tensor<i32>} : () -> tensor<i32>
            %4 = "runtime.div"(%1, %3) : (tensor<i32>, tensor<i32>) -> tensor<i32>
            %11 = "runtime.constant"() {value = dense<"0x320000001E0000000A000000"> : tensor<3xi32>} : () -> tensor<3xi32>
            %12 = "runtime.add"(%2, %4) : (tensor<i32>, tensor<i32>) -> tensor<i32>
            %13 = "runtime.add"(%arg0, %11) : (tensor<3xi32>, tensor<3xi32>) -> tensor<3xi32>
            %14 = "runtime.mul"(%12, %13) : (tensor<i32>, tensor<3xi32>) -> tensor<*x!runtime.unknown>
            "func.return"(%14) : (tensor<*x!runtime.unknown>) -> ()
          }
        }
    "#]]
    .assert_eq(&text);
}

/// Shapes are filled into the types even where no value is known.
///
/// - `%1` is typed `tensor<2x12xf32>`: `[0, -1]` keeps 2 and puts the rest, 3 ×
///   4, in one.
/// - `%2` is typed `tensor<12x2xf32>`: `perm = [1, 0]` swaps the dimensions.
/// - The operands of `%2` and `%3` take those types.
/// - Nothing is folded: the values come from the argument. `%3` is returned, so
///   it keeps its type.
#[test]
fn refines_types_it_cannot_fold() {
    let text = module(
        "%arg0: tensor<2x3x4xf32>",
        &[
            // [0, -1]: the first dimension kept, the rest whatever fits.
            "%0 = \"runtime.constant\"() {value = dense<\"0x0000000000000000FFFFFFFFFFFFFFFF\"> : tensor<2xi64>} : () -> tensor<2xi64>",
            "%1 = \"runtime.reshape\"(%arg0, %0) {allowzero = 0 : i64} : (tensor<2x3x4xf32>, tensor<2xi64>) -> tensor<*x!runtime.unknown>",
            "%2 = \"runtime.permute\"(%1) {perm = [1, 0]} : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>",
            "%3 = \"runtime.neg\"(%2) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>",
        ],
        "%3",
        "tensor<*x!runtime.unknown>",
    );
    // A returned value keeps the type the signature gives it.
    check(
        &text,
        expect![[r#"
            module {
              func.func @main_graph(%arg0: tensor<2x3x4xf32>) -> (tensor<*x!runtime.unknown>) {
                %0 = "runtime.constant"() {value = dense<"0x0000000000000000FFFFFFFFFFFFFFFF"> : tensor<2xi64>} : () -> tensor<2xi64>
                %1 = "runtime.reshape"(%arg0, %0) {allowzero = 0 : i64} : (tensor<2x3x4xf32>, tensor<2xi64>) -> tensor<2x12xf32>
                %2 = "runtime.permute"(%1) {perm = [1, 0]} : (tensor<2x12xf32>) -> tensor<12x2xf32>
                %3 = "runtime.neg"(%2) : (tensor<12x2xf32>) -> tensor<*x!runtime.unknown>
                "func.return"(%3) : (tensor<*x!runtime.unknown>) -> ()
              }
            }
        "#]],
        expect![[r#"
            15 variables, 13 constraints, 11 variables known after solving
            2 types refined, 0 operations folded, 0 removed
        "#]],
    );
}

/// What a `tensor<...>` type says is read, then written back from what was
/// read.
#[test]
fn reads_and_writes_types() {
    let mut table = String::new();
    for text in [
        "tensor<?x16xf32>",
        "tensor<f32>",
        "tensor<*xi64>",
        "tensor<3x!runtime.unknown>",
        "tensor<*x!runtime.unknown>",
        "none",
    ] {
        let (element, dims) = read_type(text);
        let written = write_type(element, dims.as_deref());
        writeln!(
            table,
            "{text}\n  read {element:?} {dims:?}\n  written {written:?}"
        )
        .unwrap();
    }
    expect![[r#"
        tensor<?x16xf32>
          read Some("f32") Some([None, Some(16)])
          written Some("tensor<?x16xf32>")
        tensor<f32>
          read Some("f32") Some([])
          written Some("tensor<f32>")
        tensor<*xi64>
          read Some("i64") None
          written Some("tensor<*xi64>")
        tensor<3x!runtime.unknown>
          read None Some([Some(3)])
          written Some("tensor<3x!runtime.unknown>")
        tensor<*x!runtime.unknown>
          read None None
          written None
        none
          read None None
          written None
    "#]]
    .assert_eq(&table);
}

/// A `dense<...>` attribute gives its type, shape and, for supported types, its
/// elements.
#[test]
fn reads_literals() {
    let mut table = String::new();
    for text in [
        "dense<[[true, false], [false, true]]> : tensor<2x2xi1>",
        "dense<> : tensor<0xi64>",
        // Contents are followed only for element types whose values are.
        "dense<\"0x003C\"> : tensor<1xf16>",
    ] {
        let Literal {
            element,
            dims,
            contents,
        } = Literal::read(text).unwrap();
        writeln!(table, "{text}\n  {element} {dims:?} {contents:?}").unwrap();
    }
    expect![[r#"
        dense<[[true, false], [false, true]]> : tensor<2x2xi1>
          i1 [2, 2] Some([Some(Int(1)), Some(Int(0)), Some(Int(0)), Some(Int(1))])
        dense<> : tensor<0xi64>
          i64 [0] Some([])
        dense<"0x003C"> : tensor<1xf16>
          f16 [1] None
    "#]]
    .assert_eq(&table);
}

/// The constraint graph shortens long lists and marks unknowns with `?`.
#[test]
fn shows_long_lists_shortened() {
    let shown = [
        Fact::Contents((0..10).map(|i| Some(Scalar::Int(i))).collect()).to_string(),
        Fact::Shape(vec![None, Some(16)]).to_string(),
        Scalar::Float(f64::from(f32::MIN)).to_string(),
    ];
    expect![[r#"
        [0, 1, 2, 3, 4, 5, 6, 7, … 10 in all]
        [?, 16]
        -3.4028234663852886e38"#]]
    .assert_eq(&shown.join("\n"));
}
