use super::*;

/// A function of `%x`, 5 by 4, `%y`, 5 by 4, and `%w`, 4 by 8, running
/// `lines`, whose values declare `attributes`.
fn module(attributes: &str, lines: &[String]) -> Module {
    let text = format!(
        "module {{\n  func.func @main_graph(%x: tensor<5x4xf32>, %y: tensor<5x4xf32>, %w: tensor<4x8xf32>) -> (){attributes} {{\n    \
         {}\n    \"func.return\"() : () -> ()\n  }}\n}}\n",
        lines.join("\n    "),
    );
    Module::parse(&text).unwrap()
}

/// A constant vector of one `i64`.
fn one(name: &str, value: i64) -> String {
    let bytes: String = value
        .to_le_bytes()
        .iter()
        .map(|b| format!("{b:02X}"))
        .collect();
    format!(
        "{name} = \"runtime.constant\"() {{value = dense<\"0x{bytes}\"> : tensor<1xi64>}} : () -> tensor<1xi64>"
    )
}

/// The first `rows` of `from`, of `columns` columns.
fn first(name: &str, from: &str, rows: i64, columns: i64) -> [String; 4] {
    let (start, end) = (format!("{name}.start"), format!("{name}.end"));
    let of = format!("tensor<5x{columns}xf32>");
    [
        one(&start, 0),
        one(&end, rows),
        format!("{name}.none = \"runtime.none\"() : () -> none"),
        format!(
            "{name} = \"runtime.slice\"({from}, {start}, {end}, {start}, {name}.none) : ({of}, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, none) -> tensor<{rows}x{columns}xf32>"
        ),
    ]
}

fn product(name: &str, a: &str, rows: i64) -> String {
    format!(
        "{name} = \"runtime.matmul\"({a}, %w) : (tensor<{rows}x4xf32>, tensor<4x8xf32>) -> tensor<{rows}x8xf32>"
    )
}

/// The numbers of the parts of `name`.
fn numbers(found: &HashMap<&str, Value>, name: &str) -> Vec<u32> {
    found[name].parts().map(|(_, n)| n).collect()
}

#[test]
fn rows_computed_from_the_same_rows_have_the_same_numbers() {
    let mut lines = Vec::new();
    for rows in [2, 3] {
        lines.extend(first(&format!("%x{rows}"), "%x", rows, 4));
        lines.push(product(&format!("%p{rows}"), &format!("%x{rows}"), rows));
        lines.push(format!(
            "%s{rows} = \"runtime.sigmoid\"(%p{rows}) : (tensor<{rows}x8xf32>) -> tensor<{rows}x8xf32>"
        ));
    }
    lines.extend(first("%y2", "%y", 2, 4));
    lines.push(product("%q", "%y2", 2));
    let module = module("", &lines);
    let found = analyze(&module.function);
    // Both dimensions are short, so that each element is a part: two rows of
    // them are the first two of three.
    for (value, columns) in [("%x", 4), ("%p", 8), ("%s", 8)] {
        let (two, three) = (format!("{value}2"), format!("{value}3"));
        let first = &numbers(&found, &three)[..2 * columns];
        assert_eq!(numbers(&found, &two), first, "{value}");
    }
    // Rows differ from each other, from what was computed of them, and from
    // those of another.
    let all: Vec<u32> = ["%x3", "%p3", "%s3", "%q"]
        .iter()
        .flat_map(|name| numbers(&found, name))
        .collect();
    let mut distinct = all.clone();
    distinct.sort_unstable();
    distinct.dedup();
    assert_eq!(distinct.len(), all.len(), "{all:?}");
}

#[test]
fn parts_taken_apart_and_put_back_are_the_whole() {
    let split = "tensor<5x2x2xf32>";
    let turned = "tensor<2x5x2xf32>";
    let four = "tensor<5x4xf32>";
    let shape = |name: &str, sizes: &[i64]| {
        let bytes: String = sizes
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .map(|b| format!("{b:02X}"))
            .collect();
        let r#type = format!("tensor<{}xi64>", sizes.len());
        format!(
            "{name} = \"runtime.constant\"() {{value = dense<\"0x{bytes}\"> : {type}}} : () -> {type}"
        )
    };
    let lines = [
        shape("%split", &[5, 2, 2]),
        shape("%joined", &[5, 4]),
        format!(
            "%0 = \"runtime.reshape\"(%x, %split) {{allowzero = 0 : i64}} : ({four}, tensor<3xi64>) -> {split}"
        ),
        format!("%1 = \"runtime.permute\"(%0) {{perm = [1, 0, 2]}} : ({split}) -> {turned}"),
        format!("%2 = \"runtime.permute\"(%1) {{perm = [1, 0, 2]}} : ({turned}) -> {split}"),
        format!(
            "%3 = \"runtime.reshape\"(%2, %joined) {{allowzero = 0 : i64}} : ({split}, tensor<2xi64>) -> {four}"
        ),
        // Put together from its parts.
        shape("%zero", &[0]),
        format!(
            "%4 = \"runtime.cat\"(%x, %y) {{axis = 0 : i64}} : ({four}, {four}) -> tensor<10x4xf32>"
        ),
        "%5 = \"runtime.take\"(%4, %zero) {axis = 0 : i64} : (tensor<10x4xf32>, tensor<1xi64>) -> tensor<1x4xf32>".to_string(),
    ];
    let module = module("", &lines);
    let found = analyze(&module.function);
    assert_eq!(numbers(&found, "%3"), numbers(&found, "%x"));
    assert_eq!(numbers(&found, "%4")[..20], numbers(&found, "%x"));
    assert_eq!(numbers(&found, "%5"), numbers(&found, "%x")[..4]);
}

/// Rows of `%x` multiplied by `%w`, two of them and then three, both
/// returned.
#[test]
fn takes_the_rows_made_before_from_the_product_that_made_them() {
    let mut lines = Vec::new();
    for rows in [2, 3] {
        lines.extend(first(&format!("%x{rows}"), "%x", rows, 4));
        lines.push(product(&format!("%p{rows}"), &format!("%x{rows}"), rows));
    }
    let declared = " attributes {runtime.assume_finite}";
    let mut found = module(declared, &lines);
    // Read by something, the call.
    let call = "\"test.read\"(%p2, %p3) : (tensor<2x8xf32>, tensor<3x8xf32>) -> ()";
    let text = found.to_string().replace(
        "    \"func.return\"",
        &format!("    {call}\n    \"func.return\""),
    );
    found = Module::parse(&text).unwrap();
    let mut context = OptContext::new(false);
    assert!(Reuse.run(&mut found, &mut context).unwrap());
    let text = found.to_string();
    for expected in [
        "%p3.full = \"runtime.matmul\"(%x3, %w) : (tensor<3x4xf32>, tensor<4x8xf32>) -> tensor<3x8xf32>",
        "%p3.old = \"runtime.take\"(%p2, %p3.indices) {axis = 0 : i64} : (tensor<2x8xf32>, tensor<2xi64>) -> tensor<2x8xf32>",
        "%p3.new = \"runtime.take\"(%p3.full, %p3.indices_1) {axis = 0 : i64} : (tensor<3x8xf32>, tensor<1xi64>) -> tensor<1x8xf32>",
        "%p3 = \"runtime.cat\"(%p3.old, %p3.new) {axis = 0 : i64} : (tensor<2x8xf32>, tensor<1x8xf32>) -> tensor<3x8xf32>",
    ] {
        assert!(text.contains(expected), "{expected}\n{text}");
    }
    // What is left of `%p3.full` to take is not read, and stays.
    assert!(!Reuse.run(&mut found, &mut context).unwrap(), "{found}");
    // Without the declaration, nothing is taken.
    let mut found = module("", &lines);
    let before = found.clone();
    assert!(!Reuse.run(&mut found, &mut context).unwrap());
    assert_eq!(found, before);
}

#[test]
fn what_is_weighed_by_zero_does_not_count() {
    // Scores of 2 positions and of 3, each weighing itself and those before it.
    let layer = |n: i64, mask: &str| {
        let (q, v) = (format!("tensor<{n}x4xf32>"), format!("tensor<{n}x4xf32>"));
        let (k, s) = (format!("tensor<4x{n}xf32>"), format!("tensor<{n}x{n}xf32>"));
        let r#type = &s;
        let mut lines = first(&format!("%x{n}"), "%x", n, 4).to_vec();
        lines.extend([
            format!("%mask{n} = \"runtime.constant\"() {{value = dense<\"0x{mask}\"> : {type}}} : () -> {type}"),
            format!("%k{n} = \"runtime.permute\"(%x{n}) {{perm = [1, 0]}} : ({q}) -> {k}"),
            format!("%s{n} = \"runtime.matmul\"(%x{n}, %k{n}) : ({q}, {k}) -> {s}"),
            format!("%a{n} = \"runtime.add\"(%s{n}, %mask{n}) : ({s}, {s}) -> {s}"),
            format!("%p{n} = \"runtime.softmax\"(%a{n}) {{axis = -1 : i64}} : ({s}) -> {s}"),
            format!("%o{n} = \"runtime.matmul\"(%p{n}, %x{n}) : ({s}, {v}) -> {v}"),
        ]);
        lines
    };
    let (low, zero) = ("FFFF7FFF", "00000000");
    let two = [zero, low, zero, zero].concat();
    let three = [zero, low, low, zero, zero, low, zero, zero, zero].concat();
    let lines: Vec<String> = [layer(2, &two), layer(3, &three)].concat();
    let declared = module(" attributes {runtime.assume_finite}", &lines);
    let found = analyze(&declared.function);
    assert_eq!(numbers(&found, "%o2"), numbers(&found, "%o3")[..8]);
    // Without the declaration, the third position may count in what the others
    // weigh.
    let plain = module("", &lines);
    let found = analyze(&plain.function);
    let (two, three) = (numbers(&found, "%o2"), numbers(&found, "%o3"));
    assert!(
        two.iter().zip(&three).all(|(a, b)| a != b),
        "{two:?} {three:?}"
    );
}
