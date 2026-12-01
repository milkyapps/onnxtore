use super::*;

/// A module of one function of `%x`, 2 by 16 by 4, and `%w`, 4 by 8, running
/// `lines` and returning `returned`, each of the type given with it.
fn module(lines: &[&str], returned: &[(&str, &str)]) -> Module {
    let (values, types): (Vec<&str>, Vec<&str>) = returned.iter().copied().unzip();
    let (values, types) = (values.join(", "), types.join(", "));
    let text = format!(
        "module {{\n  func.func private @note(tensor<2x16x8xf32>) -> ()\n  \
         func.func @main_graph(%x: tensor<2x16x4xf32>, %w: tensor<4x8xf32>) -> ({types}) {{\n    \
         {}\n    \"func.return\"({values}) : ({types}) -> ()\n  }}\n}}\n",
        lines.join("\n    "),
    );
    Module::parse(&text).unwrap()
}

/// Runs the pass, and says whether it changed the module.
fn run(module: &mut Module) -> bool {
    Narrow.run(module, &mut OptContext::new(false)).unwrap()
}

const FIVE: &str = "%five = \"runtime.constant\"() {value = dense<\"0x0500000000000000\"> : tensor<1xi64>} : () -> tensor<1xi64>";

#[test]
fn computes_the_row_taken_and_no_more() {
    let lines = [
        FIVE,
        "%0 = \"runtime.matmul\"(%x, %w) : (tensor<2x16x4xf32>, tensor<4x8xf32>) -> tensor<2x16x8xf32>",
        "%1 = \"runtime.sigmoid\"(%0) : (tensor<2x16x8xf32>) -> tensor<2x16x8xf32>",
        "%2 = \"runtime.mul\"(%0, %1) : (tensor<2x16x8xf32>, tensor<2x16x8xf32>) -> tensor<2x16x8xf32>",
        "%3 = \"runtime.take\"(%2, %five) {axis = 1 : i64} : (tensor<2x16x8xf32>, tensor<1xi64>) -> tensor<2x1x8xf32>",
    ];
    let mut found = module(&lines, &[("%3", "tensor<2x1x8xf32>")]);
    assert!(run(&mut found));
    let text = found.to_string();
    // The product is of the one row of `%x`, which is cut out of it; what
    // follows is of that row too, and takes it as the only one.
    for expected in [
        "%x.narrow = \"runtime.slice\"(%x, %x.starts, %x.ends, %x.axes, %narrow.none)",
        "-> tensor<2x1x4xf32>",
        "%0 = \"runtime.matmul\"(%x.narrow, %w) : (tensor<2x1x4xf32>, tensor<4x8xf32>) -> tensor<2x1x8xf32>",
        "%1 = \"runtime.sigmoid\"(%0) : (tensor<2x1x8xf32>) -> tensor<2x1x8xf32>",
        "%2 = \"runtime.mul\"(%0, %1) : (tensor<2x1x8xf32>, tensor<2x1x8xf32>) -> tensor<2x1x8xf32>",
        "%five.narrow = \"runtime.constant\"() {value = dense<\"0x0000000000000000\"> : tensor<1xi64>}",
        "%3 = \"runtime.take\"(%2, %five.narrow) {axis = 1 : i64} : (tensor<2x1x8xf32>, tensor<1xi64>) -> tensor<2x1x8xf32>",
    ] {
        assert!(text.contains(expected), "{expected}\n{text}");
    }
    // Once narrowed, it stays as it is.
    let again = found.clone();
    assert!(!run(&mut found));
    assert_eq!(found, again);
}

#[test]
fn keeps_whole_what_something_reads_all_of() {
    let take = "%1 = \"runtime.take\"(%0, %five) {axis = 1 : i64} : (tensor<2x16x8xf32>, tensor<1xi64>) -> tensor<2x1x8xf32>";
    let product = "%0 = \"runtime.matmul\"(%x, %w) : (tensor<2x16x4xf32>, tensor<4x8xf32>) -> tensor<2x16x8xf32>";
    let one = ("%1", "tensor<2x1x8xf32>");
    // Returned, and given to a call.
    let before = module(&[FIVE, product, take], &[one, ("%0", "tensor<2x16x8xf32>")]);
    let mut found = before.clone();
    assert!(!run(&mut found));
    assert_eq!(found, before);
    let call = "\"func.call\"(%0) {callee = @note} : (tensor<2x16x8xf32>) -> ()";
    let before = module(&[FIVE, product, take, call], &[one]);
    let mut found = before.clone();
    assert!(!run(&mut found));
    assert_eq!(found, before);

    // A reduction along the rows reads them all.
    let sum = "%2 = \"runtime.softmax\"(%0) {axis = 1 : i64} : (tensor<2x16x8xf32>) -> tensor<2x16x8xf32>";
    let taken = "%1 = \"runtime.take\"(%2, %five) {axis = 1 : i64} : (tensor<2x16x8xf32>, tensor<1xi64>) -> tensor<2x1x8xf32>";
    let before = module(&[FIVE, product, sum, taken], &[one]);
    let mut found = before.clone();
    assert!(!run(&mut found));
    assert_eq!(found, before);
}

#[test]
fn reshapes_into_the_rows_kept() {
    let lines = [
        FIVE,
        "%s = \"runtime.constant\"() {value = dense<\"0x0200000000000000100000000000000002000000000000000400000000000000\"> : tensor<4xi64>} : () -> tensor<4xi64>",
        "%0 = \"runtime.matmul\"(%x, %w) : (tensor<2x16x4xf32>, tensor<4x8xf32>) -> tensor<2x16x8xf32>",
        "%1 = \"runtime.reshape\"(%0, %s) {allowzero = 0 : i64} : (tensor<2x16x8xf32>, tensor<4xi64>) -> tensor<2x16x2x4xf32>",
        "%2 = \"runtime.take\"(%1, %five) {axis = 1 : i64} : (tensor<2x16x2x4xf32>, tensor<1xi64>) -> tensor<2x1x2x4xf32>",
    ];
    let mut found = module(&lines, &[("%2", "tensor<2x1x2x4xf32>")]);
    assert!(run(&mut found));
    let text = found.to_string();
    for expected in [
        "%s.narrow = \"runtime.constant\"() {value = dense<\"0x0200000000000000010000000000000002000000000000000400000000000000\">",
        "%1 = \"runtime.reshape\"(%0, %s.narrow) {allowzero = 0 : i64} : (tensor<2x1x8xf32>, tensor<4xi64>) -> tensor<2x1x2x4xf32>",
        "-> tensor<2x1x8xf32>",
    ] {
        assert!(text.contains(expected), "{expected}\n{text}");
    }
}

#[test]
fn writes_the_size_kept_into_a_shape_not_known() {
    let lines = [
        FIVE,
        "%s = \"runtime.shape\"(%x) {end = 3 : i64, start = 0 : i64} : (tensor<2x16x4xf32>) -> tensor<3xi64>",
        "%0 = \"runtime.neg\"(%x) : (tensor<2x16x4xf32>) -> tensor<2x16x4xf32>",
        "%1 = \"runtime.reshape\"(%0, %s) {allowzero = 0 : i64} : (tensor<2x16x4xf32>, tensor<3xi64>) -> tensor<2x16x4xf32>",
        "%2 = \"runtime.take\"(%1, %five) {axis = 1 : i64} : (tensor<2x16x4xf32>, tensor<1xi64>) -> tensor<2x1x4xf32>",
    ];
    let mut found = module(&lines, &[("%2", "tensor<2x1x4xf32>")]);
    assert!(run(&mut found));
    let text = found.to_string();
    for expected in [
        "%s.size = \"runtime.constant\"() {value = dense<\"0x0100000000000000\"> : tensor<1xi64>}",
        "%s.at = \"runtime.constant\"() {value = dense<\"0x0100000000000000\"> : tensor<1xi64>}",
        "%s.narrow = \"runtime.update_slice\"(%s, %s.size, %s.at)",
        "%1 = \"runtime.reshape\"(%0, %s.narrow) {allowzero = 0 : i64} : (tensor<2x1x4xf32>, tensor<3xi64>) -> tensor<2x1x4xf32>",
    ] {
        assert!(text.contains(expected), "{expected}\n{text}");
    }
}

#[test]
fn finds_a_dimension_under_another_shape() {
    let dims = |sizes: &[i64]| -> Vec<Option<i64>> {
        sizes.iter().map(|&s| (s >= 0).then_some(s)).collect()
    };
    let found = |result: &[i64], input: &[i64], d| counterpart(&dims(result), &dims(input), d);
    // The positions of a batch of heads, put back together.
    assert_eq!(found(&[-1, 16, 2048], &[-1, 16, 16, 128], 1), Some(1));
    assert_eq!(found(&[-1, 16, 16, 128], &[-1, 16, 2048], 1), Some(1));
    assert_eq!(found(&[1, 5, 8], &[5, 2, 4], 1), Some(0));
    // Merged with another, or after other elements.
    assert_eq!(found(&[-1, 256, 128], &[-1, 16, 16, 128], 1), None);
    assert_eq!(found(&[16, 4], &[4, 16], 0), None);
    // Sizes not known on both sides of it may differ between the shapes.
    assert_eq!(found(&[-1, 2, -1], &[-1, 2, -1], 1), None);
}
