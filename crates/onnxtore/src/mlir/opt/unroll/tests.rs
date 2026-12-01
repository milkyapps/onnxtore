use super::*;
use crate::mlir::opt::simplify::Simplify;

/// Runs a pass; returns the module, what it printed, and whether it says it
/// modified the module.
fn apply(pass: &dyn Pass, text: &str) -> (String, String, bool) {
    let mut module = Module::parse(text).unwrap();
    let mut context = OptContext::new(false);
    let modified = pass.run(&mut module, &mut context).unwrap();
    module.check_names().unwrap();
    (module.to_string(), context.output().to_string(), modified)
}

/// Three iterations of a loop swapping two values, which reads its counter and
/// a constant of its own, and yields one value it did not change.
const LOOP: &str = r#"module {
  func.func @main_graph(%arg0: tensor<f32>, %arg1: tensor<f32>) -> (tensor<f32>, tensor<f32>, tensor<f32>) {
    %lower = "arith.constant"() {value = 0 : index} : () -> index
    %upper = "arith.constant"() {value = 3 : index} : () -> index
    %step = "arith.constant"() {value = 1 : index} : () -> index
    %0, %1, %2 = "scf.for"(%lower, %upper, %step, %arg0, %arg1, %arg1) ({
    ^bb0(%i: index, %a: tensor<f32>, %b: tensor<f32>, %c: tensor<f32>):
      %w = "runtime.weight"() {name = "w"} : () -> tensor<f32>
      %3 = "test.step"(%i, %a, %w) : (index, tensor<f32>, tensor<f32>) -> tensor<f32>
      "scf.yield"(%b, %3, %c) : (tensor<f32>, tensor<f32>, tensor<f32>) -> ()
    }) : (index, index, index, tensor<f32>, tensor<f32>, tensor<f32>) -> (tensor<f32>, tensor<f32>, tensor<f32>)
    "func.return"(%0, %1, %2) : (tensor<f32>, tensor<f32>, tensor<f32>) -> ()
  }
}
"#;

const UNROLLED: &str = r#"module {
  func.func @main_graph(%arg0: tensor<f32>, %arg1: tensor<f32>) -> (tensor<f32>, tensor<f32>, tensor<f32>) {
    %lower = "arith.constant"() {value = 0 : index} : () -> index
    %upper = "arith.constant"() {value = 3 : index} : () -> index
    %step = "arith.constant"() {value = 1 : index} : () -> index
    %w = "runtime.weight"() {name = "w"} : () -> tensor<f32>
    %i.0 = "arith.constant"() {value = 0 : index} : () -> index
    %_3.0 = "test.step"(%i.0, %arg0, %w) : (index, tensor<f32>, tensor<f32>) -> tensor<f32>
    %i.1 = "arith.constant"() {value = 1 : index} : () -> index
    %_3.1 = "test.step"(%i.1, %arg1, %w) : (index, tensor<f32>, tensor<f32>) -> tensor<f32>
    %i.2 = "arith.constant"() {value = 2 : index} : () -> index
    %_3.2 = "test.step"(%i.2, %_3.0, %w) : (index, tensor<f32>, tensor<f32>) -> tensor<f32>
    "func.return"(%_3.1, %_3.2, %arg1) : (tensor<f32>, tensor<f32>, tensor<f32>) -> ()
  }
}
"#;

#[test]
fn puts_a_copy_of_the_block_for_each_iteration() {
    let (module, printed, modified) = apply(&Unroll, LOOP);
    assert_eq!(module, UNROLLED);
    assert!(modified);
    assert_eq!(
        printed,
        "1 loops unrolled into 3 copies, 0 too large to be\n"
    );
    let (again, _, modified) = apply(&Unroll, &module);
    assert!(!modified && again == module);
}

#[test]
fn counts_the_iterations_as_the_loop_does() {
    for (lower, upper, step, counters) in [
        (0, 0, 1, vec![]),
        (5, 2, 1, vec![]),
        (0, 5, 2, vec![0, 2, 4]),
        (-4, 3, 3, vec![-4, -1, 2]),
        (i64::MAX - 1, i64::MAX, 5, vec![i64::MAX - 1]),
        (i64::MIN, i64::MIN + 1, i64::MAX, vec![i64::MIN]),
    ] {
        let text = LOOP
            .replace("value = 0 : index", &format!("value = {lower} : index"))
            .replace("value = 3 : index", &format!("value = {upper} : index"))
            .replace("value = 1 : index", &format!("value = {step} : index"));
        let (module, printed, _) = apply(&Unroll, &text);
        let found: Vec<i64> = Module::parse(&module)
            .unwrap()
            .function
            .operations
            .iter()
            .filter(|op| op.results.iter().any(|r| r.starts_with("%i.")))
            .filter_map(number)
            .collect();
        assert_eq!(found, counters, "{lower} {upper} {step}: {printed}");
        assert!(!module.contains("scf.for"), "{module}");
        if counters.is_empty() {
            // The results are what the loop began with.
            let returned = "\"func.return\"(%arg0, %arg1, %arg1)";
            assert!(module.contains(returned), "{module}");
        }
    }
}

#[test]
fn leaves_what_it_cannot_count_or_copy() {
    for (text, large) in [
        // Too many copies, of a bound too large to count them even.
        (
            LOOP.replace("value = 3 : index", "value = 10001 : index"),
            1,
        ),
        (
            LOOP.replace(
                "value = 3 : index",
                &format!("value = {} : index", i64::MAX),
            ),
            1,
        ),
        // A bound that is no constant, a step the lowering refuses, a loop of
        // another dialect and types that differ.
        (
            LOOP.replace("%upper = \"arith.constant\"", "%upper = \"test.bound\""),
            0,
        ),
        (LOOP.replace("value = 1 : index", "value = 0 : index"), 0),
        (LOOP.replace("\"scf.for\"", "\"test.loop\""), 0),
        (LOOP.replace("%c: tensor<f32>)", "%c: tensor<?xf32>)"), 0),
    ] {
        let (module, printed, modified) = apply(&Unroll, &text);
        assert!(!modified && module == text, "{module}");
        let expected = format!("0 loops unrolled into 0 copies, {large} too large to be\n");
        assert_eq!(printed, expected, "{text}");
    }
    // Just within the limit: one operation in each copy, the counter unread.
    let most = format!("value = {LIMIT} : index");
    let counting = LOOP.replace("value = 3 : index", &most).replace(
        "      %3 = \"test.step\"(%i, %a, %w) : (index, tensor<f32>, tensor<f32>) -> tensor<f32>\n      \"scf.yield\"(%b, %3, %c)",
        "      %3 = \"test.step\"(%a, %w) : (tensor<f32>, tensor<f32>) -> tensor<f32>\n      \"scf.yield\"(%b, %3, %c)",
    );
    assert!(apply(&Unroll, &counting).2);
}

/// A loop in a loop, running as often as the outer counter says.
const NESTED: &str = r#"module {
  func.func @main_graph(%arg0: tensor<f32>) -> (tensor<f32>) {
    %0 = "arith.constant"() {value = 0 : index} : () -> index
    %1 = "arith.constant"() {value = 1 : index} : () -> index
    %2 = "arith.constant"() {value = 3 : index} : () -> index
    %3 = "scf.for"(%0, %2, %1, %arg0) ({
    ^bb0(%i: index, %a: tensor<f32>):
      %end = "arith.addi"(%i, %1) : (index, index) -> index
      %4 = "scf.for"(%0, %end, %1, %a) ({
      ^bb0(%j: index, %b: tensor<f32>):
        %number = "arith.index_cast"(%j) : (index) -> i64
        %vector = "tensor.from_elements"(%number, %number) : (i64, i64) -> tensor<2xi64>
        %5 = "test.step"(%b, %vector) : (tensor<f32>, tensor<2xi64>) -> tensor<f32>
        "scf.yield"(%5) : (tensor<f32>) -> ()
      }) : (index, index, index, tensor<f32>) -> tensor<f32>
      "scf.yield"(%4) : (tensor<f32>) -> ()
    }) : (index, index, index, tensor<f32>) -> tensor<f32>
    "func.return"(%3) : (tensor<f32>) -> ()
  }
}
"#;

#[test]
fn unrolls_inner_loops_once_their_bounds_are_computed() {
    // The outer loop first: the inner ones depend on its counter.
    let (once, printed, _) = apply(&Unroll, NESTED);
    assert_eq!(
        printed,
        "1 loops unrolled into 3 copies, 0 too large to be\n"
    );
    assert_eq!(once.matches("scf.for").count(), 3);
    let (computed, printed, _) = apply(&Simplify, &once);
    assert!(printed.contains("3 numbers computed"), "{printed}");
    // One, two and three iterations.
    let (twice, printed, _) = apply(&Unroll, &computed);
    assert_eq!(
        printed,
        "3 loops unrolled into 6 copies, 0 too large to be\n"
    );
    assert!(!twice.contains("scf.for"), "{twice}");
    // Their counters make constants, the vectors included.
    let (result, printed, _) = apply(&Simplify, &twice);
    assert!(printed.contains("12 numbers computed"), "{printed}");
    assert!(!result.contains("from_elements"), "{result}");
    // The last iteration's counter is 2, twice.
    let vector = "dense<\"0x02000000000000000200000000000000\"> : tensor<2xi64>";
    assert!(result.contains(vector), "{result}");
    assert_eq!(result.matches("test.step").count(), 6);
}
