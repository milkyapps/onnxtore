//! Snapshot tests: each compares a whole output with the one written here. After
//! a change that is meant to alter them, `UPDATE_EXPECT=1 cargo test` rewrites
//! them in place, to be reviewed like any other change.

mod ops;

use std::fmt::Write as _;
use std::rc::Rc;

use expect_test::{Expect, expect};

use super::dim::Dim;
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

/// A private function and a loop, each with a shape to fold, an operation
/// nothing reads and values whose types others spell.
const FUNCTIONS: &str = r#"module {
  func.func private @one(%arg0: tensor<2x3xf32>) -> (tensor<*x!runtime.unknown>) {
    %0 = "runtime.shape"(%arg0) {start = 0 : i64, end = 9 : i64} : (tensor<2x3xf32>) -> tensor<*x!runtime.unknown>
    %1 = "runtime.neg"(%arg0) : (tensor<2x3xf32>) -> tensor<*x!runtime.unknown>
    %2 = "runtime.neg"(%arg0) : (tensor<2x3xf32>) -> tensor<*x!runtime.unknown>
    "func.return"(%2) : (tensor<*x!runtime.unknown>) -> ()
  }
  func.func @main_graph(%arg0: tensor<2x3xf32>) -> (tensor<*x!runtime.unknown>) {
    %0 = "func.call"(%arg0) {callee = @one} : (tensor<2x3xf32>) -> tensor<*x!runtime.unknown>
    %1 = "func.call"(%arg0) {callee = @one} : (tensor<2x3xf32>) -> tensor<*x!runtime.unknown>
    %2 = "test.loop"(%0) ({
    ^bb0(%a: tensor<*x!runtime.unknown>):
      %3 = "runtime.shape"(%arg0) {start = 0 : i64, end = 9 : i64} : (tensor<2x3xf32>) -> tensor<*x!runtime.unknown>
      %4 = "runtime.neg"(%arg0) : (tensor<2x3xf32>) -> tensor<*x!runtime.unknown>
      %5 = "runtime.neg"(%a) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
      "test.yield"(%3, %5) : (tensor<*x!runtime.unknown>, tensor<*x!runtime.unknown>) -> ()
    }) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>
    "func.return"(%2) : (tensor<*x!runtime.unknown>) -> ()
  }
}
"#;

#[test]
fn takes_each_function_by_itself() {
    let (module, printed, modified) = infer(FUNCTIONS, false).unwrap();
    assert!(modified);
    // The unread operations go, but not the call whose result nothing reads.
    // What the loop yields stays as spelled, so the shape it yields is neither
    // folded nor retyped.
    let expected = FUNCTIONS
        .replace(
            "    %0 = \"runtime.shape\"(%arg0) {start = 0 : i64, end = 9 : i64} : (tensor<2x3xf32>) -> tensor<*x!runtime.unknown>\n    %1 = \"runtime.neg\"(%arg0) : (tensor<2x3xf32>) -> tensor<*x!runtime.unknown>\n",
            "",
        )
        .replace(
            "      %4 = \"runtime.neg\"(%arg0) : (tensor<2x3xf32>) -> tensor<*x!runtime.unknown>\n",
            "",
        );
    assert_eq!(module, expected);
    assert!(printed.contains("3 removed"), "{printed}");
    assert_eq!(infer(&module, false).unwrap().0, module);
}

#[test]
fn names_the_line_and_the_function_of_a_contradiction() {
    // Adding a float to an integer in a loop of the private function.
    let text = FUNCTIONS.replace(
        "    \"func.return\"(%2) : (tensor<*x!runtime.unknown>) -> ()\n  }\n  func.func @main_graph",
        "    \"test.once\"() ({\n      %6 = \"runtime.constant\"() {value = dense<1> : tensor<i64>} : () -> tensor<i64>\n      %7 = \"runtime.add\"(%arg0, %6) : (tensor<2x3xf32>, tensor<i64>) -> tensor<*x!runtime.unknown>\n    }) : () -> ()\n    \"func.return\"(%2) : (tensor<*x!runtime.unknown>) -> ()\n  }\n  func.func @main_graph",
    );
    // The constant's declared type is where it shows.
    let line = 1 + text.lines().position(|l| l.contains("%6 = ")).unwrap();
    let error = format!("{:#}", infer(&text, false).unwrap_err());
    assert!(error.starts_with("in @one: "), "{error}");
    assert!(error.contains(&format!("line {line}")), "{error}");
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

/// Solves `text` and reports what the pass knows of `name`: its shape, and its
/// contents when those are known — the solved facts, not only the constraints.
/// A derived fact is not printed, even with debugging on, so this is how a
/// test asserts one.
fn solved(text: &str, name: &str) -> (Vec<Option<Dim>>, Option<Vec<Option<Scalar>>>) {
    let problem = collect::collect(&Module::parse(text).unwrap().function, 2);
    let value = problem.values.iter().position(|v| v == name).unwrap();
    let solution = solve::solve(&problem).unwrap();
    let view = solution.view(value);
    (
        view.shape.unwrap().to_vec(),
        view.contents.map(|items| items.to_vec()),
    )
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
/// - `%5` is not folded either: its contents are the expression
///   `%arg0#0 + 4`.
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
        // One variable more known than before: `%2` has the symbolic
        // dimension as its contents, and `add` now answers the expression
        // `%arg0#0 + 4` for `%5`.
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
          shape(%arg0) = [%arg0#0, 4]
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

/// A `?` dimension of the signature becomes a named symbol, named by
/// `runtime.dim_params` when the argument carries it; an intermediate `?`
/// stays a plain unknown.
///
/// - Both arguments name their first dimension `batch`, and one symbol
///   stands for it in both.
/// - The concatenated axis is the sum of the two symbolic dimensions,
///   `2 * batch` (asserted below, from the solved problem); the written type
///   spells it `?`, like every symbolic dimension.
/// - The type `%0` is refined with the symbolic dimension spelled `?`, the
///   only spelling a module has for a dimension that is not a number.
#[test]
fn signature_dimensions_get_names() {
    let text = module(
        r#"%arg0: tensor<?x4xf32> {runtime.dim_params = ["batch", ""]}, %arg1: tensor<?x4xf32> {runtime.dim_params = ["batch", ""]}"#,
        &[
            "%0 = \"runtime.cat\"(%arg0, %arg1) {axis = 0 : i64} : (tensor<?x4xf32>, tensor<?x4xf32>) -> tensor<*x!runtime.unknown>",
            "%k = \"runtime.keep\"(%0) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>",
        ],
        "%k",
        "tensor<*x!runtime.unknown>",
    );
    let (rewritten, printed, modified) = infer(&text, true).unwrap();
    assert!(modified);
    expect![[r#"
        module {
          func.func @main_graph(%arg0: tensor<?x4xf32> {runtime.dim_params = ["batch", ""]}, %arg1: tensor<?x4xf32> {runtime.dim_params = ["batch", ""]}) -> (tensor<*x!runtime.unknown>) {
            %0 = "runtime.cat"(%arg0, %arg1) {axis = 0 : i64} : (tensor<?x4xf32>, tensor<?x4xf32>) -> tensor<?x4xf32>
            %k = "runtime.keep"(%0) : (tensor<?x4xf32>) -> tensor<*x!runtime.unknown>
            "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
          }
        }
    "#]].assert_eq(&rewritten);
    expect![[r#"
        constraint graph: 4 values, 12 variables, 8 constraints
        line 2: arguments
          element(%arg0) = f32
          shape(%arg0) = [batch, 4]
          element(%arg1) = f32
          shape(%arg1) = [batch, 4]
        line 3: %0 = runtime.cat(%arg0, %arg1)
          shape(%0) <- concat[axis=0](%arg0, %arg1)
          contents(%0) <- concat_contents[axis=0](%arg0, %arg1)
          element(%0) == element(%arg0)
          element(%0) == element(%arg1)
        12 variables, 8 constraints, 6 variables known after solving
        1 types refined, 0 operations folded, 0 removed
    "#]]
    .assert_eq(&printed);
    // The two arguments hold one symbol, not just two equal spellings.
    let problem = collect::collect(&Module::parse(&text).unwrap().function, 2);
    let first_dimension = |name: &str| {
        problem
            .entries
            .iter()
            .find_map(|entry| {
                let Constraint::Is(var, Fact::Shape(dims)) = &entry.constraint else {
                    return None;
                };
                (problem.values[var.value] == name).then(|| dims[0].clone())?
            })
            .unwrap()
    };
    let symbol_of = |dim: Dim| {
        let Dim::Poly { mut terms, .. } = dim else {
            panic!("not a symbol: {dim}");
        };
        let (mut monomial, coefficient) = terms.pop_first().unwrap();
        let (name, power) = monomial.pop_first().unwrap();
        assert_eq!((coefficient, power, monomial.is_empty()), (1, 1, true));
        name
    };
    let (a, b) = (
        symbol_of(first_dimension("%arg0")),
        symbol_of(first_dimension("%arg1")),
    );
    assert_eq!(&*a, &*b);
    assert!(Rc::ptr_eq(&a, &b));
    // And the axis dimension is the sum of the two `batch` dimensions.
    let batch = Dim::sym("batch".into());
    let solution = solve::solve(&problem).unwrap();
    let zero = problem.values.iter().position(|v| v == "%0").unwrap();
    let dims = solution.view(zero).shape.unwrap().to_vec();
    assert_eq!(
        dims,
        vec![Some(batch.add(&batch).unwrap()), Some(Dim::from(4))]
    );
}

/// A `?` dimension of the signature's *result* names the matching dimension
/// of the value returned, through the arguments' interned symbols: the
/// `runtime.dim_params` the lowering carries on a result is consumed, not
/// inert metadata.
///
/// - `%k`, the returned value, holds `batch` at its first dimension only
///   because the result names it there — its own definition states `[?, 4]`
///   (asserted below). The symbol is the argument's own, not a second
///   spelling of it.
/// - The `runtime.shape` of `%k` reads that symbol out: the contents of `%s`
///   are `[batch, 4]` (asserted below), where without the result's names
///   they would be `[?, 4]`.
/// - `%s` is removed: nothing read it, which is the modification the pass
///   reports.
#[test]
fn result_dimensions_name_the_returned_value() {
    let text = r#"module {
  func.func @main_graph(%arg0: tensor<?x4xf32> {runtime.dim_params = ["batch", ""]}) -> (tensor<?x4xf32> {runtime.dim_params = ["batch", ""]}) {
    %k = "runtime.keep"(%arg0) : (tensor<?x4xf32>) -> tensor<?x4xf32>
    %s = "runtime.shape"(%k) : (tensor<?x4xf32>) -> tensor<2xi64>
    "func.return"(%k) : (tensor<?x4xf32>) -> ()
  }
}
"#;
    let (rewritten, printed, modified) = infer(text, false).unwrap();
    assert!(modified);
    expect![[r#"
        module {
          func.func @main_graph(%arg0: tensor<?x4xf32> {runtime.dim_params = ["batch", ""]}) -> (tensor<?x4xf32> {runtime.dim_params = ["batch", ""]}) {
            %k = "runtime.keep"(%arg0) : (tensor<?x4xf32>) -> tensor<?x4xf32>
            "func.return"(%k) : (tensor<?x4xf32>) -> ()
          }
        }
    "#]].assert_eq(&rewritten);
    expect![[r#"
        9 variables, 9 constraints, 7 variables known after solving
        0 types refined, 0 operations folded, 1 removed
    "#]]
    .assert_eq(&printed);
    // The returned value's named dimension is one symbol with the
    // argument's, not two equal spellings.
    let problem = collect::collect(&Module::parse(text).unwrap().function, 2);
    let solution = solve::solve(&problem).unwrap();
    let shape = |name: &str| {
        let value = problem.values.iter().position(|v| v == name).unwrap();
        solution.view(value).shape.unwrap().to_vec()
    };
    let symbol = |dim: &Option<Dim>| {
        let Some(Dim::Poly { constant, terms }) = dim else {
            panic!("not a symbol: {dim:?}");
        };
        assert_eq!((*constant, terms.len()), (0, 1));
        let (monomial, coefficient) = terms.iter().next().unwrap();
        assert_eq!((*coefficient, monomial.len()), (1, 1));
        monomial.keys().next().unwrap().clone()
    };
    assert!(Rc::ptr_eq(
        &symbol(&shape("%arg0")[0]),
        &symbol(&shape("%k")[0])
    ));
    // And the symbol the result named is what `shape` then reads out.
    let batch = Dim::sym("batch".into());
    assert_eq!(shape("%k"), vec![Some(batch.clone()), Some(Dim::from(4))]);
    assert_eq!(
        solved(text, "%s").1,
        Some(vec![Some(Scalar::Symbolic(batch)), Some(Scalar::Int(4))])
    );
}

/// The name a result gives a returned value joins the lattice like any other
/// fact: it agrees with what the rules derive when it is the same symbol,
/// and two *different* expressions claiming one dimension give that
/// dimension up rather than keep one of them (`solve.rs`'s `merge_dim`) — a
/// give-up, never a wrong dimension and never an error.
///
/// - `%k`'s first dimension is derived `batch` from its operands while the
///   returned value's `dim_params` calls it `seq`.
/// - The shape of `%k` solves to `[?, 4]` (asserted below): neither name is
///   claimed at the disputed dimension, and the undisputed `4` stands.
/// - The argument keeps its `batch` untouched.
#[test]
fn a_named_result_dimension_that_disagrees_gives_up() {
    let text = r#"module {
  func.func @main_graph(%arg0: tensor<?x4xf32> {runtime.dim_params = ["batch", ""]}) -> (tensor<?x4xf32> {runtime.dim_params = ["seq", ""]}) {
    %k = "runtime.add"(%arg0, %arg0) : (tensor<?x4xf32>, tensor<?x4xf32>) -> tensor<?x4xf32>
    "func.return"(%k) : (tensor<?x4xf32>) -> ()
  }
}
"#;
    let problem = collect::collect(&Module::parse(text).unwrap().function, 2);
    let solution = solve::solve(&problem).unwrap();
    let shape = |name: &str| {
        let value = problem.values.iter().position(|v| v == name).unwrap();
        solution.view(value).shape.unwrap().to_vec()
    };
    let batch = Dim::sym("batch".into());
    assert_eq!(shape("%k"), vec![None, Some(Dim::from(4))]);
    assert_eq!(shape("%arg0"), vec![Some(batch), Some(Dim::from(4))]);
}

/// The symbol of a named dimension survives being read out of a shape.
///
/// - The contents of `%0` are `[batch, 4]`: `runtime.shape` reports the
///   named dimension as the symbol itself (asserted below, from the solved
///   problem), and the known 4 as a number.
/// - `%2`, the batch size, is typed `tensor<i64>` but not folded: its
///   contents are the symbol, which no constant can hold and no type can
///   spell.
/// - `%4` becomes the constant 4: the dimension the input's type states is
///   still known as a number.
/// - `%5` is not folded either: its contents are now the expression
///   `batch + 4` (asserted below), which is not a number and is no
///   constant's value.
#[test]
fn shape_of_is_symbolic() {
    let text = module(
        r#"%arg0: tensor<?x4xi64> {runtime.dim_params = ["batch", ""]}"#,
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
    let (rewritten, printed, modified) = infer(&text, true).unwrap();
    assert!(modified);
    expect![[r#"
        module {
          func.func @main_graph(%arg0: tensor<?x4xi64> {runtime.dim_params = ["batch", ""]}) -> (tensor<*x!runtime.unknown>) {
            %0 = "runtime.shape"(%arg0) {start = 0 : i64, end = 9223372036854775807 : i64} : (tensor<?x4xi64>) -> tensor<2xi64>
            %1 = "runtime.constant"() {value = dense<"0x0000000000000000"> : tensor<i64>} : () -> tensor<i64>
            %2 = "runtime.take"(%0, %1) {axis = 0 : i64} : (tensor<2xi64>, tensor<i64>) -> tensor<i64>
            %4 = "runtime.constant"() {value = dense<"0x0400000000000000"> : tensor<i64>} : () -> tensor<i64>
            %5 = "runtime.add"(%2, %4) : (tensor<i64>, tensor<i64>) -> tensor<*x!runtime.unknown>
            "func.return"(%5) : (tensor<*x!runtime.unknown>) -> ()
          }
        }
    "#]].assert_eq(&rewritten);
    expect![[r#"
        constraint graph: 7 values, 21 variables, 21 constraints
        line 2: arguments
          element(%arg0) = i64
          shape(%arg0) = [batch, 4]
        line 3: %0 = runtime.shape(%arg0)
          element(%0) = i64
          shape(%0) <- shape_length[0..9223372036854775807](%arg0)
          contents(%0) <- shape_of[0..9223372036854775807](%arg0)
        line 4: %1 = runtime.constant()
          element(%1) = i64
          shape(%1) = []
          contents(%1) = [0]
        line 5: %2 = runtime.take(%0, %1)
          shape(%2) <- take[axis=0](%0, %1)
          contents(%2) <- take_contents[axis=0](%0, %1)
          element(%2) == element(%0)
        line 6: %3 = runtime.constant()
          element(%3) = i64
          shape(%3) = []
          contents(%3) = [1]
        line 7: %4 = runtime.take(%0, %3)
          shape(%4) <- take[axis=0](%0, %3)
          contents(%4) <- take_contents[axis=0](%0, %3)
          element(%4) == element(%0)
        line 8: %5 = runtime.add(%2, %4)
          shape(%5) <- broadcast(%2, %4)
          element(%5) == element(%2)
          element(%2) == element(%4)
          contents(%5) <- add(%2, %4)
        21 variables, 21 constraints, 20 variables known after solving
        2 types refined, 1 operations folded, 1 removed
    "#]]
    .assert_eq(&printed);
    // The solved contents, not just the constraints: `batch` as a symbol in
    // `runtime.shape` and through the `take` of it.
    let module = Module::parse(&text).unwrap();
    let problem = collect::collect(&module.function, 2);
    let solution = solve::solve(&problem).unwrap();
    let view = |name: &str| {
        let value = problem.values.iter().position(|v| v == name).unwrap();
        solution.view(value)
    };
    let contents = |name: &str| view(name).contents.unwrap().to_vec();
    let batch = || Scalar::Symbolic(Dim::sym("batch".into()));
    assert_eq!(contents("%0"), vec![Some(batch()), Some(Scalar::Int(4))]);
    assert_eq!(contents("%2"), vec![Some(batch())]);
    // The known dimension still comes out as a number, and the sum of the
    // two is the expression, in normal form.
    assert_eq!(contents("%4"), vec![Some(Scalar::Int(4))]);
    assert_eq!(
        contents("%5"),
        vec![Some(Scalar::Symbolic(
            Dim::sym("batch".into()).add(&Dim::from(4)).unwrap()
        ))]
    );
}

/// A `reshape` infers its `-1` through symbolic dimensions: the input's element
/// count and the product of the other output dimensions are both multiples of
/// `batch`, and their quotient — 8 — is exact whatever `batch` is, so it is
/// known even though `batch` never will be.
///
/// - The contents of `%s` are `[batch, 16, 1024]`: the named dimension is the
///   symbol itself, as `shape_of_is_symbolic` shows.
/// - The contents of `%g` are the target `[batch, 16, -1, 128]`, the symbol in
///   place (asserted below).
/// - The shape of `%r` solves to `[batch, 16, 8, 128]` (asserted below): the
///   input holds `16384 · batch` elements and the other dimensions `2048 ·
///   batch`, which `Dim::div_exact` divides exactly — a proven quotient, not a
///   guess.
/// - The written type spells the symbolic dimension as `?`: the module text a
///   type may hold, as `signature_dimensions_get_names` states.
/// - Nothing is folded: the input's shape is known, its values are not.
#[test]
fn reshape_infers_minus_one_symbolically() {
    let text = module(
        r#"%arg0: tensor<?x16x1024xf32> {runtime.dim_params = ["batch", "", ""]}"#,
        &[
            "%s = \"runtime.shape\"(%arg0) {start = 0 : i64, end = 9223372036854775807 : i64} : (tensor<?x16x1024xf32>) -> tensor<*x!runtime.unknown>",
            "%i = \"runtime.constant\"() {value = dense<\"0x0000000000000000\"> : tensor<1xi64>} : () -> tensor<1xi64>",
            "%b = \"runtime.take\"(%s, %i) {axis = 0 : i64} : (tensor<*x!runtime.unknown>, tensor<1xi64>) -> tensor<*x!runtime.unknown>",
            "%t = \"runtime.constant\"() {value = dense<\"0x1000000000000000FFFFFFFFFFFFFFFF8000000000000000\"> : tensor<3xi64>} : () -> tensor<3xi64>",
            "%g = \"runtime.cat\"(%b, %t) {axis = 0 : i64} : (tensor<*x!runtime.unknown>, tensor<3xi64>) -> tensor<*x!runtime.unknown>",
            "%r = \"runtime.reshape\"(%arg0, %g) {allowzero = 0 : i64} : (tensor<?x16x1024xf32>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>",
            "%k = \"runtime.keep\"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>",
        ],
        "%k",
        "tensor<*x!runtime.unknown>",
    );
    let (rewritten, printed, modified) = infer(&text, true).unwrap();
    assert!(modified);
    expect![[r#"
        module {
          func.func @main_graph(%arg0: tensor<?x16x1024xf32> {runtime.dim_params = ["batch", "", ""]}) -> (tensor<*x!runtime.unknown>) {
            %s = "runtime.shape"(%arg0) {start = 0 : i64, end = 9223372036854775807 : i64} : (tensor<?x16x1024xf32>) -> tensor<3xi64>
            %i = "runtime.constant"() {value = dense<"0x0000000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
            %b = "runtime.take"(%s, %i) {axis = 0 : i64} : (tensor<3xi64>, tensor<1xi64>) -> tensor<1xi64>
            %t = "runtime.constant"() {value = dense<"0x1000000000000000FFFFFFFFFFFFFFFF8000000000000000"> : tensor<3xi64>} : () -> tensor<3xi64>
            %g = "runtime.cat"(%b, %t) {axis = 0 : i64} : (tensor<1xi64>, tensor<3xi64>) -> tensor<4xi64>
            %r = "runtime.reshape"(%arg0, %g) {allowzero = 0 : i64} : (tensor<?x16x1024xf32>, tensor<4xi64>) -> tensor<?x16x8x128xf32>
            %k = "runtime.keep"(%r) : (tensor<?x16x8x128xf32>) -> tensor<*x!runtime.unknown>
            "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
          }
        }
    "#]].assert_eq(&rewritten);
    expect![[r#"
        constraint graph: 8 values, 24 variables, 21 constraints
        line 2: arguments
          element(%arg0) = f32
          shape(%arg0) = [batch, 16, 1024]
        line 3: %s = runtime.shape(%arg0)
          element(%s) = i64
          shape(%s) <- shape_length[0..9223372036854775807](%arg0)
          contents(%s) <- shape_of[0..9223372036854775807](%arg0)
        line 4: %i = runtime.constant()
          element(%i) = i64
          shape(%i) = [1]
          contents(%i) = [0]
        line 5: %b = runtime.take(%s, %i)
          shape(%b) <- take[axis=0](%s, %i)
          contents(%b) <- take_contents[axis=0](%s, %i)
          element(%b) == element(%s)
        line 6: %t = runtime.constant()
          element(%t) = i64
          shape(%t) = [3]
          contents(%t) = [16, -1, 128]
        line 7: %g = runtime.cat(%b, %t)
          shape(%g) <- concat[axis=0](%b, %t)
          contents(%g) <- concat_contents[axis=0](%b, %t)
          element(%g) == element(%b)
          element(%g) == element(%t)
        line 8: %r = runtime.reshape(%arg0, %g)
          shape(%r) <- reshape[allowzero=0](%arg0, %g)
          contents(%r) == contents(%arg0)
          element(%r) == element(%arg0)
        24 variables, 21 constraints, 19 variables known after solving
        4 types refined, 0 operations folded, 0 removed
    "#]]
    .assert_eq(&printed);
    // The target, carried through as expressions: its contents are the target
    // itself, the symbol among them; its shape is its rank, 4.
    let batch = || Dim::sym("batch".into());
    let (shape, contents) = solved(&text, "%g");
    assert_eq!(shape, vec![Some(Dim::from(4))]);
    assert_eq!(
        contents,
        Some(vec![
            Some(Scalar::Symbolic(batch())),
            Some(Scalar::Int(16)),
            Some(Scalar::Int(-1)),
            Some(Scalar::Int(128)),
        ]),
    );
    let (shape, _) = solved(&text, "%r");
    assert_eq!(
        shape,
        vec![
            Some(batch()),
            Some(Dim::from(16)),
            Some(Dim::from(8)),
            Some(Dim::from(128)),
        ],
    );
}

/// The same `reshape` with `127` last: `2032 · batch` does not divide `16384 ·
/// batch` exactly, so the `-1` stays unknown rather than becoming some other
/// number.
#[test]
fn reshape_gives_up_on_an_inexact_quotient() {
    let text = module(
        r#"%arg0: tensor<?x16x1024xf32> {runtime.dim_params = ["batch", "", ""]}"#,
        &[
            "%s = \"runtime.shape\"(%arg0) {start = 0 : i64, end = 9223372036854775807 : i64} : (tensor<?x16x1024xf32>) -> tensor<*x!runtime.unknown>",
            "%i = \"runtime.constant\"() {value = dense<\"0x0000000000000000\"> : tensor<1xi64>} : () -> tensor<1xi64>",
            "%b = \"runtime.take\"(%s, %i) {axis = 0 : i64} : (tensor<*x!runtime.unknown>, tensor<1xi64>) -> tensor<*x!runtime.unknown>",
            "%t = \"runtime.constant\"() {value = dense<\"0x1000000000000000FFFFFFFFFFFFFFFF7F00000000000000\"> : tensor<3xi64>} : () -> tensor<3xi64>",
            "%g = \"runtime.cat\"(%b, %t) {axis = 0 : i64} : (tensor<*x!runtime.unknown>, tensor<3xi64>) -> tensor<*x!runtime.unknown>",
            "%r = \"runtime.reshape\"(%arg0, %g) {allowzero = 0 : i64} : (tensor<?x16x1024xf32>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>",
            "%k = \"runtime.keep\"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>",
        ],
        "%k",
        "tensor<*x!runtime.unknown>",
    );
    check(
        &text,
        expect![[r#"
            module {
              func.func @main_graph(%arg0: tensor<?x16x1024xf32> {runtime.dim_params = ["batch", "", ""]}) -> (tensor<*x!runtime.unknown>) {
                %s = "runtime.shape"(%arg0) {start = 0 : i64, end = 9223372036854775807 : i64} : (tensor<?x16x1024xf32>) -> tensor<3xi64>
                %i = "runtime.constant"() {value = dense<"0x0000000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
                %b = "runtime.take"(%s, %i) {axis = 0 : i64} : (tensor<3xi64>, tensor<1xi64>) -> tensor<1xi64>
                %t = "runtime.constant"() {value = dense<"0x1000000000000000FFFFFFFFFFFFFFFF7F00000000000000"> : tensor<3xi64>} : () -> tensor<3xi64>
                %g = "runtime.cat"(%b, %t) {axis = 0 : i64} : (tensor<1xi64>, tensor<3xi64>) -> tensor<4xi64>
                %r = "runtime.reshape"(%arg0, %g) {allowzero = 0 : i64} : (tensor<?x16x1024xf32>, tensor<4xi64>) -> tensor<?x16x?x127xf32>
                %k = "runtime.keep"(%r) : (tensor<?x16x?x127xf32>) -> tensor<*x!runtime.unknown>
                "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
              }
            }
        "#]],
        expect![[r#"
            24 variables, 21 constraints, 19 variables known after solving
            4 types refined, 0 operations folded, 0 removed
        "#]],
    );
    let (shape, _) = solved(&text, "%r");
    assert_eq!(
        shape,
        vec![
            Some(Dim::sym("batch".into())),
            Some(Dim::from(16)),
            None,
            Some(Dim::from(127)),
        ],
    );
}

/// A `reshape` whose `-1` would only follow from dividing by a symbolic
/// dimension: the input is `p × q × 1024` and the target is `[q, q, -1]`, so
/// the divisor is `q · q`, which provably does not divide `1024 · p · q` — one
/// `q` too many. The dimension stays unknown.
///
/// A sum, the `[p + 1, -1]` case, cannot be a target yet: no rule computes one
/// (see Step 5d of `target/plan.md`), and `Dim::div_exact` refuses a sum
/// divisor either way — `dim.rs` tests that directly.
#[test]
fn reshape_gives_up_on_a_symbolic_divisor() {
    let text = module(
        r#"%arg0: tensor<?x?x1024xf32> {runtime.dim_params = ["p", "q", ""]}"#,
        &[
            "%s = \"runtime.shape\"(%arg0) {start = 0 : i64, end = 9223372036854775807 : i64} : (tensor<?x?x1024xf32>) -> tensor<*x!runtime.unknown>",
            "%i = \"runtime.constant\"() {value = dense<\"0x01000000000000000100000000000000\"> : tensor<2xi64>} : () -> tensor<2xi64>",
            "%b = \"runtime.take\"(%s, %i) {axis = 0 : i64} : (tensor<*x!runtime.unknown>, tensor<2xi64>) -> tensor<*x!runtime.unknown>",
            "%t = \"runtime.constant\"() {value = dense<\"0xFFFFFFFFFFFFFFFF\"> : tensor<1xi64>} : () -> tensor<1xi64>",
            "%g = \"runtime.cat\"(%b, %t) {axis = 0 : i64} : (tensor<*x!runtime.unknown>, tensor<1xi64>) -> tensor<*x!runtime.unknown>",
            "%r = \"runtime.reshape\"(%arg0, %g) {allowzero = 0 : i64} : (tensor<?x?x1024xf32>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>",
            "%k = \"runtime.keep\"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>",
        ],
        "%k",
        "tensor<*x!runtime.unknown>",
    );
    check(
        &text,
        expect![[r#"
            module {
              func.func @main_graph(%arg0: tensor<?x?x1024xf32> {runtime.dim_params = ["p", "q", ""]}) -> (tensor<*x!runtime.unknown>) {
                %s = "runtime.shape"(%arg0) {start = 0 : i64, end = 9223372036854775807 : i64} : (tensor<?x?x1024xf32>) -> tensor<3xi64>
                %i = "runtime.constant"() {value = dense<"0x01000000000000000100000000000000"> : tensor<2xi64>} : () -> tensor<2xi64>
                %b = "runtime.take"(%s, %i) {axis = 0 : i64} : (tensor<3xi64>, tensor<2xi64>) -> tensor<2xi64>
                %t = "runtime.constant"() {value = dense<"0xFFFFFFFFFFFFFFFF"> : tensor<1xi64>} : () -> tensor<1xi64>
                %g = "runtime.cat"(%b, %t) {axis = 0 : i64} : (tensor<2xi64>, tensor<1xi64>) -> tensor<3xi64>
                %r = "runtime.reshape"(%arg0, %g) {allowzero = 0 : i64} : (tensor<?x?x1024xf32>, tensor<3xi64>) -> tensor<?x?x?xf32>
                %k = "runtime.keep"(%r) : (tensor<?x?x?xf32>) -> tensor<*x!runtime.unknown>
                "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
              }
            }
        "#]],
        expect![[r#"
            24 variables, 21 constraints, 19 variables known after solving
            4 types refined, 0 operations folded, 0 removed
        "#]],
    );
    let q = || Dim::sym("q".into());
    let (shape, _) = solved(&text, "%r");
    assert_eq!(shape, vec![Some(q()), Some(q()), None]);
}

/// A `reshape` whose input holds a plain unknown: the `?` of `%s`, an
/// operation result, is not a named dimension (`signature_dimensions_get_names`),
/// so no product of the input's dimensions exists and the `-1` stays unknown —
/// exactly as before symbolic dimensions.
#[test]
fn reshape_leaves_minus_one_unknown_for_an_unnamed_dimension() {
    let text = module(
        "%arg0: tensor<?x16x1024xf32>",
        &[
            "%s = \"runtime.keep\"(%arg0) : (tensor<?x16x1024xf32>) -> tensor<?x16x1024xf32>",
            "%t = \"runtime.constant\"() {value = dense<\"0x1000000000000000FFFFFFFFFFFFFFFF8000000000000000\"> : tensor<3xi64>} : () -> tensor<3xi64>",
            "%r = \"runtime.reshape\"(%s, %t) {allowzero = 0 : i64} : (tensor<?x16x1024xf32>, tensor<3xi64>) -> tensor<*x!runtime.unknown>",
            "%k = \"runtime.keep\"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>",
        ],
        "%k",
        "tensor<*x!runtime.unknown>",
    );
    check(
        &text,
        expect![[r#"
            module {
              func.func @main_graph(%arg0: tensor<?x16x1024xf32>) -> (tensor<*x!runtime.unknown>) {
                %s = "runtime.keep"(%arg0) : (tensor<?x16x1024xf32>) -> tensor<?x16x1024xf32>
                %t = "runtime.constant"() {value = dense<"0x1000000000000000FFFFFFFFFFFFFFFF8000000000000000"> : tensor<3xi64>} : () -> tensor<3xi64>
                %r = "runtime.reshape"(%s, %t) {allowzero = 0 : i64} : (tensor<?x16x1024xf32>, tensor<3xi64>) -> tensor<16x?x128xf32>
                %k = "runtime.keep"(%r) : (tensor<16x?x128xf32>) -> tensor<*x!runtime.unknown>
                "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
              }
            }
        "#]],
        expect![[r#"
            15 variables, 10 constraints, 9 variables known after solving
            1 types refined, 0 operations folded, 0 removed
        "#]],
    );
    let (shape, _) = solved(&text, "%r");
    assert_eq!(shape, vec![Some(Dim::from(16)), None, Some(Dim::from(128))]);
}

/// A target dimension *computed* at run time is never claimed as an output
/// dimension: `%d` is `batch - 1`, and the `reshape` runtime keys its `0`
/// and `-1` markers on the value an element holds, not on whether a
/// compiler proved it constant (`runtime/src/ops/reshape.rs:20-27`). At
/// `batch = 1` the element is `0`, where `reshape` keeps the input's
/// dimension instead; at `batch = 0` it is `-1`, where `reshape` infers
/// the position. The rules cannot tell which of the three a run does, so
/// the position stays unknown — asserted below, from the solved problem,
/// since a claimed `batch - 1` and an unknown both spell `?` in a type.
///
/// - The contents of `%g` are the target `[batch - 1, 16, -1, 128]`.
/// - The shape of `%r` is `[?, 16, ?, 128]`: no `batch - 1` is claimed at
///   the front, and the `-1` gives up too, its divisor now holding an
///   unknown dimension.
#[test]
fn reshape_gives_up_on_a_computed_target_dimension() {
    let text = module(
        r#"%arg0: tensor<?x16x1024xf32> {runtime.dim_params = ["batch", "", ""]}"#,
        &[
            "%s = \"runtime.shape\"(%arg0) {start = 0 : i64, end = 9223372036854775807 : i64} : (tensor<?x16x1024xf32>) -> tensor<*x!runtime.unknown>",
            "%i = \"runtime.constant\"() {value = dense<\"0x0000000000000000\"> : tensor<1xi64>} : () -> tensor<1xi64>",
            "%b = \"runtime.take\"(%s, %i) {axis = 0 : i64} : (tensor<*x!runtime.unknown>, tensor<1xi64>) -> tensor<*x!runtime.unknown>",
            "%one = \"runtime.constant\"() {value = dense<\"0x0100000000000000\"> : tensor<1xi64>} : () -> tensor<1xi64>",
            "%d = \"runtime.sub\"(%b, %one) : (tensor<*x!runtime.unknown>, tensor<1xi64>) -> tensor<*x!runtime.unknown>",
            "%t = \"runtime.constant\"() {value = dense<\"0x1000000000000000FFFFFFFFFFFFFFFF8000000000000000\"> : tensor<3xi64>} : () -> tensor<3xi64>",
            "%g = \"runtime.cat\"(%d, %t) {axis = 0 : i64} : (tensor<*x!runtime.unknown>, tensor<3xi64>) -> tensor<*x!runtime.unknown>",
            "%r = \"runtime.reshape\"(%arg0, %g) {allowzero = 0 : i64} : (tensor<?x16x1024xf32>, tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>",
            "%k = \"runtime.keep\"(%r) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>",
        ],
        "%k",
        "tensor<*x!runtime.unknown>",
    );
    let (rewritten, _, modified) = infer(&text, false).unwrap();
    assert!(modified);
    expect![[r#"
        module {
          func.func @main_graph(%arg0: tensor<?x16x1024xf32> {runtime.dim_params = ["batch", "", ""]}) -> (tensor<*x!runtime.unknown>) {
            %s = "runtime.shape"(%arg0) {start = 0 : i64, end = 9223372036854775807 : i64} : (tensor<?x16x1024xf32>) -> tensor<3xi64>
            %i = "runtime.constant"() {value = dense<"0x0000000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
            %b = "runtime.take"(%s, %i) {axis = 0 : i64} : (tensor<3xi64>, tensor<1xi64>) -> tensor<1xi64>
            %one = "runtime.constant"() {value = dense<"0x0100000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
            %d = "runtime.sub"(%b, %one) : (tensor<1xi64>, tensor<1xi64>) -> tensor<1xi64>
            %t = "runtime.constant"() {value = dense<"0x1000000000000000FFFFFFFFFFFFFFFF8000000000000000"> : tensor<3xi64>} : () -> tensor<3xi64>
            %g = "runtime.cat"(%d, %t) {axis = 0 : i64} : (tensor<1xi64>, tensor<3xi64>) -> tensor<4xi64>
            %r = "runtime.reshape"(%arg0, %g) {allowzero = 0 : i64} : (tensor<?x16x1024xf32>, tensor<4xi64>) -> tensor<?x16x?x128xf32>
            %k = "runtime.keep"(%r) : (tensor<?x16x?x128xf32>) -> tensor<*x!runtime.unknown>
            "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
          }
        }
    "#]]
    .assert_eq(&rewritten);
    // The target carries the expression as such ...
    let batch = Dim::sym("batch".into());
    let (shape, contents) = solved(&text, "%g");
    assert_eq!(shape, vec![Some(Dim::from(4))]);
    assert_eq!(
        contents,
        Some(vec![
            Some(Scalar::Symbolic(batch.add(&Dim::from(-1)).unwrap())),
            Some(Scalar::Int(16)),
            Some(Scalar::Int(-1)),
            Some(Scalar::Int(128)),
        ]),
    );
    // ... but it claims no output dimension: the solved shape of `%r` holds
    // no `batch - 1` at the front, only the two known constants.
    let (shape, _) = solved(&text, "%r");
    assert_eq!(
        shape,
        vec![None, Some(Dim::from(16)), None, Some(Dim::from(128))]
    );
}

/// Broadcasting a dimension known to be one against a symbolic dimension is
/// neutral: `1` against `batch` is `batch`, and the other dimensions still
/// agree as numbers.
#[test]
fn broadcasts_a_one_against_a_symbol() {
    let text = module(
        r#"%arg0: tensor<?x4xf32> {runtime.dim_params = ["batch", ""]}, %arg1: tensor<1x4xf32>"#,
        &[
            "%0 = \"runtime.add\"(%arg0, %arg1) : (tensor<?x4xf32>, tensor<1x4xf32>) -> tensor<*x!runtime.unknown>",
            "%k = \"runtime.keep\"(%0) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>",
        ],
        "%k",
        "tensor<*x!runtime.unknown>",
    );
    check(
        &text,
        expect![[r#"
            module {
              func.func @main_graph(%arg0: tensor<?x4xf32> {runtime.dim_params = ["batch", ""]}, %arg1: tensor<1x4xf32>) -> (tensor<*x!runtime.unknown>) {
                %0 = "runtime.add"(%arg0, %arg1) : (tensor<?x4xf32>, tensor<1x4xf32>) -> tensor<?x4xf32>
                %k = "runtime.keep"(%0) : (tensor<?x4xf32>) -> tensor<*x!runtime.unknown>
                "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
              }
            }
        "#]],
        expect![[r#"
            12 variables, 8 constraints, 6 variables known after solving
            1 types refined, 0 operations folded, 0 removed
        "#]],
    );
    let batch = || Dim::sym("batch".into());
    let (shape, _) = solved(&text, "%0");
    assert_eq!(shape, vec![Some(batch()), Some(Dim::from(4))]);
}

/// A symbolic dimension disagreeing with a number gives up *that dimension*
/// only: `batch` against `2` tells nothing about the first dimension, while
/// the `4` against `4` still agrees and the second dimension is known. The
/// written type of both is `?x4` — a give-up, not an error.
#[test]
fn broadcast_gives_up_only_the_dimension_that_disagrees() {
    let text = module(
        r#"%arg0: tensor<?x4xf32> {runtime.dim_params = ["batch", ""]}, %arg1: tensor<2x4xf32>"#,
        &[
            "%0 = \"runtime.add\"(%arg0, %arg1) : (tensor<?x4xf32>, tensor<2x4xf32>) -> tensor<*x!runtime.unknown>",
            "%k = \"runtime.keep\"(%0) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>",
        ],
        "%k",
        "tensor<*x!runtime.unknown>",
    );
    check(
        &text,
        expect![[r#"
            module {
              func.func @main_graph(%arg0: tensor<?x4xf32> {runtime.dim_params = ["batch", ""]}, %arg1: tensor<2x4xf32>) -> (tensor<*x!runtime.unknown>) {
                %0 = "runtime.add"(%arg0, %arg1) : (tensor<?x4xf32>, tensor<2x4xf32>) -> tensor<?x4xf32>
                %k = "runtime.keep"(%0) : (tensor<?x4xf32>) -> tensor<*x!runtime.unknown>
                "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
              }
            }
        "#]],
        expect![[r#"
            12 variables, 8 constraints, 6 variables known after solving
            1 types refined, 0 operations folded, 0 removed
        "#]],
    );
    let (shape, _) = solved(&text, "%0");
    assert_eq!(shape, vec![None, Some(Dim::from(4))]);
}

/// Two inner dimensions named the same symbol agree: `matmul` checks them as
/// values, so a `2 × batch` matrix times a `batch × 3` matrix is a `2 × 3`,
/// with the symbol consumed by the product and nothing left to spell.
#[test]
fn matmul_agrees_on_a_symbolic_inner_dimension() {
    let text = module(
        r#"%arg0: tensor<2x?xf32> {runtime.dim_params = ["", "batch"]}, %arg1: tensor<?x3xf32> {runtime.dim_params = ["batch", ""]}"#,
        &[
            "%0 = \"runtime.matmul\"(%arg0, %arg1) : (tensor<2x?xf32>, tensor<?x3xf32>) -> tensor<*x!runtime.unknown>",
            "%k = \"runtime.keep\"(%0) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>",
        ],
        "%k",
        "tensor<*x!runtime.unknown>",
    );
    check(
        &text,
        expect![[r#"
            module {
              func.func @main_graph(%arg0: tensor<2x?xf32> {runtime.dim_params = ["", "batch"]}, %arg1: tensor<?x3xf32> {runtime.dim_params = ["batch", ""]}) -> (tensor<*x!runtime.unknown>) {
                %0 = "runtime.matmul"(%arg0, %arg1) : (tensor<2x?xf32>, tensor<?x3xf32>) -> tensor<2x3xf32>
                %k = "runtime.keep"(%0) : (tensor<2x3xf32>) -> tensor<*x!runtime.unknown>
                "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
              }
            }
        "#]],
        expect![[r#"
            12 variables, 7 constraints, 6 variables known after solving
            1 types refined, 0 operations folded, 0 removed
        "#]],
    );
    let (shape, _) = solved(&text, "%0");
    assert_eq!(shape, vec![Some(Dim::from(2)), Some(Dim::from(3))]);
}

/// Inner dimensions named by two different symbols cannot prove agreement:
/// `matmul` gives up the whole shape — the shape of `%0` is still nothing,
/// its type stays a `*`, and only the element type, which the operation
/// states outright, is refined. It tells nothing about the dimensions, and
/// the pass does not fail: the runtime would take whichever dimensions the
/// operands hold, and guessing one here could state a wrong dimension.
#[test]
fn matmul_gives_up_on_a_symbolic_inner_disagreement() {
    let text = module(
        r#"%arg0: tensor<2x?xf32> {runtime.dim_params = ["", "p"]}, %arg1: tensor<?x3xf32> {runtime.dim_params = ["q", ""]}"#,
        &[
            "%0 = \"runtime.matmul\"(%arg0, %arg1) : (tensor<2x?xf32>, tensor<?x3xf32>) -> tensor<*x!runtime.unknown>",
            "%k = \"runtime.keep\"(%0) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>",
        ],
        "%k",
        "tensor<*x!runtime.unknown>",
    );
    check(
        &text,
        expect![[r#"
            module {
              func.func @main_graph(%arg0: tensor<2x?xf32> {runtime.dim_params = ["", "p"]}, %arg1: tensor<?x3xf32> {runtime.dim_params = ["q", ""]}) -> (tensor<*x!runtime.unknown>) {
                %0 = "runtime.matmul"(%arg0, %arg1) : (tensor<2x?xf32>, tensor<?x3xf32>) -> tensor<*xf32>
                %k = "runtime.keep"(%0) : (tensor<*xf32>) -> tensor<*x!runtime.unknown>
                "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
              }
            }
        "#]],
        expect![[r#"
            12 variables, 7 constraints, 5 variables known after solving
            1 types refined, 0 operations folded, 0 removed
        "#]],
    );
    let problem = collect::collect(&Module::parse(&text).unwrap().function, 2);
    let solution = solve::solve(&problem).unwrap();
    let zero = problem.values.iter().position(|v| v == "%0").unwrap();
    assert!(solution.view(zero).shape.is_none());
}

/// `squeeze` without axes drops only dimensions known to be the number one.
/// The `1` is dropped; the named `?` is kept, because nothing proves it is
/// not one — and keeping it is also what keeps the result's rank matching a
/// trusted declared type that spells a `?`: an exporter that squeezed a
/// traced dimension of size one wrote a `1` there, not a `?`.
#[test]
fn squeeze_without_axes_keeps_named_dimensions() {
    let text = module(
        r#"%arg0: tensor<1x?x4xf32> {runtime.dim_params = ["", "batch", ""]}"#,
        &[
            "%0 = \"runtime.squeeze_dims\"(%arg0) : (tensor<1x?x4xf32>) -> tensor<*x!runtime.unknown>",
            "%k = \"runtime.keep\"(%0) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>",
        ],
        "%k",
        "tensor<*x!runtime.unknown>",
    );
    check(
        &text,
        expect![[r#"
            module {
              func.func @main_graph(%arg0: tensor<1x?x4xf32> {runtime.dim_params = ["", "batch", ""]}) -> (tensor<*x!runtime.unknown>) {
                %0 = "runtime.squeeze_dims"(%arg0) : (tensor<1x?x4xf32>) -> tensor<?x4xf32>
                %k = "runtime.keep"(%0) : (tensor<?x4xf32>) -> tensor<*x!runtime.unknown>
                "func.return"(%k) : (tensor<*x!runtime.unknown>) -> ()
              }
            }
        "#]],
        expect![[r#"
            9 variables, 5 constraints, 4 variables known after solving
            1 types refined, 0 operations folded, 0 removed
        "#]],
    );
    let batch = || Dim::sym("batch".into());
    let (shape, _) = solved(&text, "%0");
    assert_eq!(shape, vec![Some(batch()), Some(Dim::from(4))]);
}

/// A slice that provably covers a whole symbolic dimension keeps it: `0` to
/// the largest value a dimension can hold, one step at a time, is the entire
/// dimension whatever a symbolic one turns out to be — `Slice` clamps its
/// bounds to the dimension's length — so the symbol passes through instead
/// of being dropped. This is the shape most dynamic exporters emit.
///
/// - The shape of `%s` solves to `[batch, 4]` (asserted below, from the
///   solved problem): the sliced dimension keeps `batch`, the untouched one
///   keeps its number. A dropped symbol and a kept one would both spell `?`
///   in a type, so the assertion is the point.
#[test]
fn slice_keeps_a_whole_symbolic_dimension() {
    let text = module(
        r#"%arg0: tensor<?x4xf32> {runtime.dim_params = ["batch", ""]}"#,
        &[
            "%starts = \"runtime.constant\"() {value = dense<\"0x0000000000000000\"> : tensor<1xi64>} : () -> tensor<1xi64>",
            "%ends = \"runtime.constant\"() {value = dense<\"0xFFFFFFFFFFFFFF7F\"> : tensor<1xi64>} : () -> tensor<1xi64>",
            "%axes = \"runtime.constant\"() {value = dense<\"0x0000000000000000\"> : tensor<1xi64>} : () -> tensor<1xi64>",
            "%steps = \"runtime.constant\"() {value = dense<\"0x0100000000000000\"> : tensor<1xi64>} : () -> tensor<1xi64>",
            "%s = \"runtime.slice\"(%arg0, %starts, %ends, %axes, %steps) : (tensor<?x4xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<*x!runtime.unknown>",
            "%k = \"runtime.keep\"(%s) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>",
        ],
        "%k",
        "tensor<*x!runtime.unknown>",
    );
    let batch = Dim::sym("batch".into());
    let (shape, _) = solved(&text, "%s");
    assert_eq!(shape, vec![Some(batch), Some(Dim::from(4))]);
}

/// Contents arithmetic builds with dimension expressions, exactly, and gives
/// up rather than guess.
///
/// - The contents of `%4` are `batch + 1`, and those of `%6` are that times
///   16, `16 * batch + 16`: this is where `p + 1` comes from.
/// - The contents of `%7` are `batch + 1` again: dividing `%6` by 16 has a
///   provably exact quotient, which `Dim::div_exact` proves.
/// - `%9` says nothing about its contents: `batch + 1` over 2 is not
///   provably exact, and a guessed quotient is a wrong dimension.
/// - Nothing is folded: a symbolic element is no constant's value. The
///   types of `%0`, `%2`, `%4`, `%6` and `%7` are refined, the returned
///   `%9` keeps its signature type.
#[test]
fn computes_with_symbolic_contents() {
    let text = module(
        r#"%arg0: tensor<?x4xi64> {runtime.dim_params = ["batch", ""]}"#,
        &[
            "%0 = \"runtime.shape\"(%arg0) {start = 0 : i64, end = 9223372036854775807 : i64} : (tensor<?x4xi64>) -> tensor<*x!runtime.unknown>",
            "%1 = \"runtime.constant\"() {value = dense<\"0x0000000000000000\"> : tensor<i64>} : () -> tensor<i64>",
            "%2 = \"runtime.take\"(%0, %1) {axis = 0 : i64} : (tensor<*x!runtime.unknown>, tensor<i64>) -> tensor<*x!runtime.unknown>",
            "%3 = \"runtime.constant\"() {value = dense<\"0x0100000000000000\"> : tensor<i64>} : () -> tensor<i64>",
            "%4 = \"runtime.add\"(%2, %3) : (tensor<*x!runtime.unknown>, tensor<i64>) -> tensor<*x!runtime.unknown>",
            "%5 = \"runtime.constant\"() {value = dense<\"0x1000000000000000\"> : tensor<i64>} : () -> tensor<i64>",
            "%6 = \"runtime.mul\"(%4, %5) : (tensor<*x!runtime.unknown>, tensor<i64>) -> tensor<*x!runtime.unknown>",
            "%7 = \"runtime.div\"(%6, %5) : (tensor<*x!runtime.unknown>, tensor<i64>) -> tensor<*x!runtime.unknown>",
            "%8 = \"runtime.constant\"() {value = dense<\"0x0200000000000000\"> : tensor<i64>} : () -> tensor<i64>",
            "%9 = \"runtime.div\"(%7, %8) : (tensor<*x!runtime.unknown>, tensor<i64>) -> tensor<*x!runtime.unknown>",
        ],
        "%9",
        "tensor<*x!runtime.unknown>",
    );
    check(
        &text,
        expect![[r#"
            module {
              func.func @main_graph(%arg0: tensor<?x4xi64> {runtime.dim_params = ["batch", ""]}) -> (tensor<*x!runtime.unknown>) {
                %0 = "runtime.shape"(%arg0) {start = 0 : i64, end = 9223372036854775807 : i64} : (tensor<?x4xi64>) -> tensor<2xi64>
                %1 = "runtime.constant"() {value = dense<"0x0000000000000000"> : tensor<i64>} : () -> tensor<i64>
                %2 = "runtime.take"(%0, %1) {axis = 0 : i64} : (tensor<2xi64>, tensor<i64>) -> tensor<i64>
                %3 = "runtime.constant"() {value = dense<"0x0100000000000000"> : tensor<i64>} : () -> tensor<i64>
                %4 = "runtime.add"(%2, %3) : (tensor<i64>, tensor<i64>) -> tensor<i64>
                %5 = "runtime.constant"() {value = dense<"0x1000000000000000"> : tensor<i64>} : () -> tensor<i64>
                %6 = "runtime.mul"(%4, %5) : (tensor<i64>, tensor<i64>) -> tensor<i64>
                %7 = "runtime.div"(%6, %5) : (tensor<i64>, tensor<i64>) -> tensor<i64>
                %8 = "runtime.constant"() {value = dense<"0x0200000000000000"> : tensor<i64>} : () -> tensor<i64>
                %9 = "runtime.div"(%7, %8) : (tensor<i64>, tensor<i64>) -> tensor<*x!runtime.unknown>
                "func.return"(%9) : (tensor<*x!runtime.unknown>) -> ()
              }
            }
        "#]],
        expect![[r#"
            33 variables, 36 constraints, 31 variables known after solving
            5 types refined, 0 operations folded, 0 removed
        "#]],
    );
    // The solved contents, asserted from the solved problem.
    let batch = Dim::sym("batch".into());
    let plus_one = || batch.add(&Dim::from(1)).unwrap();
    let (_, contents) = solved(&text, "%2");
    assert_eq!(
        contents.unwrap(),
        vec![Some(Scalar::Symbolic(batch.clone()))]
    );
    let (_, contents) = solved(&text, "%4");
    assert_eq!(contents.unwrap(), vec![Some(Scalar::Symbolic(plus_one()))]);
    let product = Dim::from(16).mul(&plus_one()).unwrap();
    let (_, contents) = solved(&text, "%6");
    assert_eq!(
        contents.unwrap(),
        vec![Some(Scalar::Symbolic(product.clone()))]
    );
    let (_, contents) = solved(&text, "%7");
    assert_eq!(contents.unwrap(), vec![Some(Scalar::Symbolic(plus_one()))]);
    // An inexact quotient tells nothing, rather than a guessed one.
    let (_, contents) = solved(&text, "%9");
    assert!(contents.is_none());
    // In normal form, as written.
    assert_eq!(plus_one().to_string(), "batch + 1");
    assert_eq!(product.to_string(), "16 * batch + 16");
}

/// The fold wants every element to be a number: a value known down to its
/// contents is still not folded when one of them is a symbol.
///
/// - `%0` has shape `[2]` and contents `[batch, 4]` — everything a fold asks
///   for except that `batch` is not a number: it stays `runtime.shape`, with
///   its type refined to `tensor<2xi64>`.
/// - `%2` is the `cat` of that with the known constant `[4]`: its contents
///   `[batch, 4, 4]` are all known, its shape `[3]` is all numbers, and
///   still nothing folds — `encode` refuses a symbolic element.
#[test]
fn symbolic_contents_are_never_folded() {
    let text = module(
        r#"%arg0: tensor<?x4xi64> {runtime.dim_params = ["batch", ""]}"#,
        &[
            "%0 = \"runtime.shape\"(%arg0) {start = 0 : i64, end = 9223372036854775807 : i64} : (tensor<?x4xi64>) -> tensor<*x!runtime.unknown>",
            "%1 = \"runtime.constant\"() {value = dense<\"0x0400000000000000\"> : tensor<1xi64>} : () -> tensor<1xi64>",
            "%2 = \"runtime.cat\"(%0, %1) {axis = 0 : i64} : (tensor<*x!runtime.unknown>, tensor<1xi64>) -> tensor<*x!runtime.unknown>",
            "%3 = \"runtime.keep\"(%2) : (tensor<*x!runtime.unknown>) -> tensor<*x!runtime.unknown>",
        ],
        "%3",
        "tensor<*x!runtime.unknown>",
    );
    check(
        &text,
        expect![[r#"
            module {
              func.func @main_graph(%arg0: tensor<?x4xi64> {runtime.dim_params = ["batch", ""]}) -> (tensor<*x!runtime.unknown>) {
                %0 = "runtime.shape"(%arg0) {start = 0 : i64, end = 9223372036854775807 : i64} : (tensor<?x4xi64>) -> tensor<2xi64>
                %1 = "runtime.constant"() {value = dense<"0x0400000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
                %2 = "runtime.cat"(%0, %1) {axis = 0 : i64} : (tensor<2xi64>, tensor<1xi64>) -> tensor<3xi64>
                %3 = "runtime.keep"(%2) : (tensor<3xi64>) -> tensor<*x!runtime.unknown>
                "func.return"(%3) : (tensor<*x!runtime.unknown>) -> ()
              }
            }
        "#]],
        expect![[r#"
            15 variables, 12 constraints, 11 variables known after solving
            2 types refined, 0 operations folded, 0 removed
        "#]],
    );
    // Known contents, every one of them: the symbol is what no constant can
    // hold.
    let (_, contents) = solved(&text, "%2");
    assert_eq!(
        contents.unwrap(),
        vec![
            Some(Scalar::Symbolic(Dim::sym("batch".into()))),
            Some(Scalar::Int(4)),
            Some(Scalar::Int(4)),
        ]
    );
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
        // What `write_type` takes is what a fact holds, not what a type text
        // says: the numbers it reads become dimension values.
        let shape = dims.as_ref().map(|d| {
            d.iter()
                .cloned()
                .map(|d| d.map(Dim::from))
                .collect::<Vec<_>>()
        });
        let written = write_type(element, shape.as_deref());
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
        Fact::Shape(vec![None, Some(Dim::from(16))]).to_string(),
        Scalar::Float(f64::from(f32::MIN)).to_string(),
    ];
    expect![[r#"
        [0, 1, 2, 3, 4, 5, 6, 7, … 10 in all]
        [?, 16]
        -3.4028234663852886e38"#]]
    .assert_eq(&shown.join("\n"));
}
