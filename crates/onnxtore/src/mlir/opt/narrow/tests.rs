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

/// Two layers of attention over four positions, each weighing itself and those
/// before it, of which the second position of the last is returned.
fn attention(attributes: &str) -> Module {
    let layer = |n: usize, from: &str| {
        let (x, mask) = ("tensor<2x4x3xf32>", "tensor<4x4xf32>");
        let (turned, weights) = ("tensor<2x3x4xf32>", "tensor<2x4x4xf32>");
        format!(
            "%q{n} = \"runtime.matmul\"({from}, %w) : ({x}, tensor<3x3xf32>) -> {x}\n    \
             %k{n} = \"runtime.permute\"({from}) {{perm = [0, 2, 1]}} : ({x}) -> {turned}\n    \
             %s{n} = \"runtime.matmul\"(%q{n}, %k{n}) : ({x}, {turned}) -> {weights}\n    \
             %a{n} = \"runtime.add\"(%s{n}, %mask) : ({weights}, {mask}) -> {weights}\n    \
             %p{n} = \"runtime.softmax\"(%a{n}) {{axis = -1 : i64}} : ({weights}) -> {weights}\n    \
             %o{n} = \"runtime.matmul\"(%p{n}, {from}) : ({weights}, {x}) -> {x}"
        )
    };
    let text = format!(
        "module {{\n  func.func @main_graph(%x: tensor<2x4x3xf32>, %w: tensor<3x3xf32>) -> (tensor<2x1x3xf32>){attributes} {{\n    \
         %mask = \"runtime.constant\"() {{value = dense<\"0x00000000FFFF7FFFFFFF7FFFFFFF7FFF0000000000000000FFFF7FFFFFFF7FFF000000000000000000000000FFFF7FFF00000000000000000000000000000000\"> : tensor<4x4xf32>}} : () -> tensor<4x4xf32>\n    \
         %one = \"runtime.constant\"() {{value = dense<\"0x0100000000000000\"> : tensor<1xi64>}} : () -> tensor<1xi64>\n    \
         {}\n    {}\n    \
         %r = \"runtime.take\"(%o1, %one) {{axis = 1 : i64}} : (tensor<2x4x3xf32>, tensor<1xi64>) -> tensor<2x1x3xf32>\n    \
         \"func.return\"(%r) : (tensor<2x1x3xf32>) -> ()\n  }}\n}}\n",
        layer(0, "%x"),
        layer(1, "%o0"),
    );
    Module::parse(&text).unwrap()
}

#[test]
fn narrows_each_layer_to_what_the_next_weighs() {
    let mut found = attention(" attributes {runtime.assume_finite}");
    assert!(run(&mut found));
    let text = found.to_string();
    for expected in [
        // The last layer gives the second position, weighing the first two.
        "%q1 = \"runtime.matmul\"(%o0.narrow, %w) : (tensor<2x1x3xf32>, tensor<3x3xf32>) -> tensor<2x1x3xf32>",
        "%p1 = \"runtime.softmax\"(%a1) {axis = -1 : i64} : (tensor<2x1x2xf32>) -> tensor<2x1x2xf32>",
        "%o1 = \"runtime.matmul\"(%p1, %o0) : (tensor<2x1x2xf32>, tensor<2x2x3xf32>) -> tensor<2x1x3xf32>",
        // So the first computes those two only, from the first two.
        "%o0 = \"runtime.matmul\"(%p0, %x.narrow) : (tensor<2x2x2xf32>, tensor<2x2x3xf32>) -> tensor<2x2x3xf32>",
    ] {
        assert!(text.contains(expected), "{expected}\n{text}");
    }
    assert!(!run(&mut found), "{found}");

    // Without the declaration, the keys of all positions are read.
    let mut found = attention("");
    assert!(run(&mut found));
    let text = found.to_string();
    let expected = "%p1 = \"runtime.softmax\"(%a1) {axis = -1 : i64} : (tensor<2x1x4xf32>) -> tensor<2x1x4xf32>";
    assert!(text.contains(expected), "{text}");
}

#[test]
fn keeps_whole_only_the_dimensions_whose_sizes_are_read() {
    let lines = |start: &str| {
        [
            FIVE.to_string(),
            format!("%{start} = \"runtime.constant\"() {{value = dense<\"0x0000000000000000\"> : tensor<i64>}} : () -> tensor<i64>"),
            "%0 = \"runtime.neg\"(%x) : (tensor<2x16x4xf32>) -> tensor<2x16x4xf32>".into(),
            "%s = \"runtime.shape\"(%0) {end = 3 : i64, start = 0 : i64} : (tensor<2x16x4xf32>) -> tensor<3xi64>".into(),
            format!("%n = \"runtime.take\"(%s, %{start}) {{axis = 0 : i64}} : (tensor<3xi64>, tensor<i64>) -> tensor<i64>"),
            "%1 = \"runtime.take\"(%0, %five) {axis = 1 : i64} : (tensor<2x16x4xf32>, tensor<1xi64>) -> tensor<2x1x4xf32>".into(),
        ]
    };
    let returned = [("%1", "tensor<2x1x4xf32>"), ("%n", "tensor<i64>")];
    let narrowed = |lines: &[String]| {
        let lines: Vec<&str> = lines.iter().map(String::as_str).collect();
        let mut found = module(&lines, &returned);
        run(&mut found);
        found.to_string()
    };
    // The first size, of the batch, is read: the rows are cut all the same,
    // and the `shape` reads what is left.
    let text = narrowed(&lines("first"));
    let expected = "%s = \"runtime.shape\"(%0) {end = 3 : i64, start = 0 : i64} : (tensor<2x1x4xf32>) -> tensor<3xi64>";
    assert!(text.contains(expected), "{text}");
    // The second, of the rows, keeps them whole.
    let mut second = lines("first");
    second[1] = second[1].replace("0x0000000000000000", "0x0100000000000000");
    let text = narrowed(&second);
    let expected = "%0 = \"runtime.neg\"(%x) : (tensor<2x16x4xf32>) -> tensor<2x16x4xf32>";
    assert!(text.contains(expected), "{text}");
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
    // Between sizes not known, as many as the elements the other side holds.
    let repeated = [-1, 8, -1, 16, 128];
    assert_eq!(found(&[-1, 16, 16, 128], &repeated, 2), Some(3));
    assert_eq!(found(&[-1, 16, 16, 128], &repeated, 1), None);
    // Merged with another, or after other elements.
    assert_eq!(found(&[-1, 256, 128], &[-1, 16, 16, 128], 1), None);
    assert_eq!(found(&[16, 4], &[4, 16], 0), None);
    // Sizes not known on both sides of it may differ between the shapes.
    assert_eq!(found(&[-1, 2, -1], &[-1, 2, -1], 1), None);
}
