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

/// A module of `body`, with `arguments` and returning `%result` as `r#type`.
fn module(arguments: &str, body: &[&str], result: &str, r#type: &str) -> String {
    let mut text = format!("module {{\n  func.func @main_graph({arguments}) -> ({type}) {{\n");
    for line in body {
        text += &format!("    {line}\n");
    }
    text += &format!("    \"func.return\"({result}) : ({type}) -> ()\n  }}\n}}\n");
    text
}

#[test]
fn folds_a_causal_mask_into_a_constant() {
    let (text, printed, modified) = infer(MASK, false).unwrap();
    // Zero where a column is at most the row, the lowest f32 elsewhere.
    let rows = [
        "00000000FFFF7FFFFFFF7FFFFFFF7FFF",
        "0000000000000000FFFF7FFFFFFF7FFF",
        "000000000000000000000000FFFF7FFF",
        "00000000000000000000000000000000",
    ];
    let expected = module(
        "%arg0: tensor<?x4xi64>, %arg1: tensor<4x4xf32>",
        &[
            &format!(
                "%10 = \"runtime.constant\"() {{value = dense<\"0x{}\"> : tensor<4x4xf32>}} : () -> tensor<4x4xf32>",
                rows.concat()
            ),
            "%11 = \"runtime.add\"(%arg1, %10) : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>",
        ],
        "%11",
        "tensor<4x4xf32>",
    );
    assert_eq!(text, expected);
    assert!(modified);
    assert!(
        printed.contains("0 types refined, 1 operations folded, 10 removed"),
        "{printed}"
    );
}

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
    let (text, _, _) = infer(&text, false).unwrap();
    // The batch size is not known; the other dimension is.
    assert!(text.contains("%2 = \"runtime.take\"(%0, %1)"), "{text}");
    assert!(
        text.contains(
            "%4 = \"runtime.constant\"() {value = dense<\"0x0400000000000000\"> : tensor<i64>}"
        ),
        "{text}"
    );
    assert!(!text.contains("%3 ="), "{text}");
    assert!(
        text.contains("\"runtime.add\"(%2, %4) : (tensor<i64>, tensor<i64>)"),
        "{text}"
    );
}

#[test]
fn prints_the_constraint_graph_when_debugging() {
    let (_, quiet, _) = infer(MASK, false).unwrap();
    assert!(!quiet.contains("constraint graph"), "{quiet}");
    let (_, printed, _) = infer(MASK, true).unwrap();
    for line in [
        "constraint graph: 14 values, 42 variables, ",
        "line 2: arguments\n  element(%arg0) = i64\n  shape(%arg0) = [?, 4]\n",
        "line 4: %1 = runtime.constant()\n  element(%1) = i64\n  shape(%1) = []\n  contents(%1) = [1]\n",
        "line 5: %2 = runtime.take(%0, %1)\n",
        "  contents(%2) <- take_contents[axis=0](%0, %1)\n",
        "  shape(%6) <- reshape[allowzero=0](%4, %5)\n",
        "  contents(%6) == contents(%4)\n",
        "  shape(%10) <- broadcast(%7, %8, %9)\n",
    ] {
        assert!(printed.contains(line), "missing {line:?} in:\n{printed}");
    }
}

#[test]
fn facts_that_disagree_are_an_error() {
    // The input has two dimensions, so its shape has two elements, not three.
    let text = module(
        "%arg0: tensor<?x4xi64>",
        &[
            "%0 = \"runtime.shape\"(%arg0) {start = 0 : i64, end = 9223372036854775807 : i64} : (tensor<?x4xi64>) -> tensor<3xi64>",
        ],
        "%0",
        "tensor<3xi64>",
    );
    let error = format!("{:#}", infer(&text, false).unwrap_err());
    assert!(
        error.starts_with("line 3: shape(%0) <- shape_length"),
        "{error}"
    );
    assert!(error.ends_with("known as [3], but also as [2]"), "{error}");
}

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
    for line in [
        "%2 = \"runtime.constant\"() {value = dense<\"0x00000080\"> : tensor<i32>}",
        "%4 = \"runtime.div\"(%1, %3)",
        "%11 = \"runtime.constant\"() {value = dense<\"0x320000001E0000000A000000\"> : tensor<3xi32>}",
        "%13 = \"runtime.add\"(%arg0, %11) : (tensor<3xi32>, tensor<3xi32>) -> tensor<3xi32>",
    ] {
        assert!(text.contains(line), "missing {line:?} in:\n{text}");
    }
    assert!(!text.contains("runtime.slice"), "{text}");
}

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
    let (text, _, modified) = infer(&text, false).unwrap();
    assert!(modified);
    for line in [
        ") -> tensor<2x12xf32>\n",
        "%2 = \"runtime.permute\"(%1) {perm = [1, 0]} : (tensor<2x12xf32>) -> tensor<12x2xf32>\n",
        // A returned value keeps the type the signature gives it.
        "%3 = \"runtime.neg\"(%2) : (tensor<12x2xf32>) -> tensor<*x!runtime.unknown>\n",
    ] {
        assert!(text.contains(line), "missing {line:?} in:\n{text}");
    }
}

#[test]
fn reads_and_writes_types() {
    for (text, element, dims) in [
        ("tensor<?x16xf32>", Some("f32"), Some(vec![None, Some(16)])),
        ("tensor<f32>", Some("f32"), Some(vec![])),
        ("tensor<*xi64>", Some("i64"), None),
        ("tensor<3x!runtime.unknown>", None, Some(vec![Some(3)])),
        ("tensor<*x!runtime.unknown>", None, None),
    ] {
        assert_eq!(read_type(text), (element, dims.clone()), "{text}");
        let written = write_type(element, dims.as_deref());
        assert_eq!(
            written.as_deref(),
            (element.is_some() || dims.is_some()).then_some(text)
        );
    }
    assert_eq!(read_type("none"), (None, None));
}

#[test]
fn reads_literals() {
    let literal = Literal::read("dense<[[true, false], [false, true]]> : tensor<2x2xi1>").unwrap();
    assert_eq!(literal.dims, [2, 2]);
    let flags: Vec<_> = [1, 0, 0, 1].map(|i| Some(Scalar::Int(i))).into();
    assert_eq!(literal.contents.unwrap(), flags);
    let empty = Literal::read("dense<> : tensor<0xi64>").unwrap();
    assert_eq!(empty.contents.unwrap(), []);
    // Followed only for element types whose values are.
    let half = Literal::read("dense<\"0x003C\"> : tensor<1xf16>").unwrap();
    assert!(half.contents.is_none());
}

#[test]
fn shows_long_lists_shortened() {
    let items = Fact::Contents((0..10).map(|i| Some(Scalar::Int(i))).collect());
    assert_eq!(items.to_string(), "[0, 1, 2, 3, 4, 5, 6, 7, … 10 in all]");
    assert_eq!(Fact::Shape(vec![None, Some(16)]).to_string(), "[?, 16]");
    assert_eq!(
        Scalar::Float(f64::from(f32::MIN)).to_string(),
        "-3.4028234663852886e38"
    );
}
