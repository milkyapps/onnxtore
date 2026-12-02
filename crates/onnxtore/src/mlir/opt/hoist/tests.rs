use super::*;

/// A table prepared from a weight, its shape taken, then multiplied by the
/// input; a small sum of constants; and a sum of what is given.
const MODULE: &str = r#"module attributes {runtime.weights = "m.safetensors"} {
  func.func @main_graph(%x: tensor<1x100xf32>) -> (tensor<1x100xf32>, tensor<1xi64>, tensor<200x100xf32>) {
    %w = "runtime.weight"() {name = "table"} : () -> tensor<200x100xf32>
    %c = "runtime.constant"() {value = dense<"0x0100000000000000"> : tensor<1xi64>} : () -> tensor<1xi64>
    %s = "runtime.mul"(%w, %w) : (tensor<200x100xf32>, tensor<200x100xf32>) -> tensor<200x100xf32>
    %t = "runtime.permute"(%s) {perm = [1, 0]} : (tensor<200x100xf32>) -> tensor<100x200xf32>
    %a = "runtime.matmul"(%x, %t) : (tensor<1x100xf32>, tensor<100x200xf32>) -> tensor<1x200xf32>
    %two = "runtime.add"(%c, %c) : (tensor<1xi64>, tensor<1xi64>) -> tensor<1xi64>
    %y = "runtime.matmul"(%a, %s) : (tensor<1x200xf32>, tensor<200x100xf32>) -> tensor<1x100xf32>
    %r = "runtime.reshape"(%s, %c) {allowzero = 0 : i64} : (tensor<200x100xf32>, tensor<1xi64>) -> tensor<20000xf32>
    %sq = "runtime.sqrt"(%w) : (tensor<200x100xf32>) -> tensor<200x100xf32>
    "func.return"(%y, %two, %sq) : (tensor<1x100xf32>, tensor<1xi64>, tensor<200x100xf32>) -> ()
  }
}
"#;

/// What each operation of a function makes, and its name.
fn operations(function: &Function) -> Vec<String> {
    let operations = function.operations.iter();
    operations
        .map(|op| format!("{} {}", op.results.join(" "), op.name))
        .collect()
}

#[test]
fn moves_what_weights_and_constants_alone_decide() {
    let mut module = Module::parse(MODULE).unwrap();
    let mut context = OptContext::new(false);
    assert!(Hoist.run(&mut module, &mut context).unwrap());
    let [once] = module.callees.as_slice() else {
        panic!("{module}");
    };
    assert_eq!(once.name, "main_graph.once");
    // The reshape follows what moves, though it has no work, and takes the
    // constant with it, which the sum still reads too. The sum is too little
    // work, and nothing read what it makes but the function itself.
    assert_eq!(
        operations(once),
        [
            "%w runtime.weight",
            "%c runtime.constant",
            "%s runtime.mul",
            "%t runtime.permute",
            "%r runtime.reshape",
            "%sq runtime.sqrt",
            " func.return",
        ]
    );
    assert_eq!(
        operations(&module.function),
        [
            "%s %t %sq func.call",
            "%c runtime.constant",
            "%a runtime.matmul",
            "%two runtime.add",
            "%y runtime.matmul",
            " func.return",
        ]
    );
    let text = module.to_string();
    let call = r#"%s, %t, %sq = "func.call"() {callee = @main_graph.once, runtime.once} : () -> (tensor<200x100xf32>, tensor<100x200xf32>, tensor<200x100xf32>)"#;
    assert!(text.contains(call), "{text}");
    assert_eq!(Module::parse(&text).unwrap(), module);
    assert_eq!(
        context.output(),
        "@main_graph: 4 operations are computed once, in @main_graph.once\n"
    );
    // Nothing is left to move.
    assert!(!Hoist.run(&mut module, &mut context).unwrap());
    assert_eq!(module.to_string(), text);
}

#[test]
fn leaves_little_work_and_what_depends_on_what_is_given() {
    // A sum too small to keep; a product of an argument; and what a call gives.
    let text = r#"module {
  func.func private @given() -> (tensor<200x100xf32>) {
    %w = "runtime.weight"() {name = "w"} : () -> tensor<200x100xf32>
    "func.return"(%w) : (tensor<200x100xf32>) -> ()
  }
  func.func @main_graph(%x: tensor<200x100xf32>) -> (tensor<200x100xf32>, tensor<2xf32>) {
    %c = "runtime.constant"() {value = dense<[1.0, 2.0]> : tensor<2xf32>} : () -> tensor<2xf32>
    %s = "runtime.add"(%c, %c) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    %g = "func.call"() {callee = @given} : () -> tensor<200x100xf32>
    %a = "runtime.mul"(%x, %g) : (tensor<200x100xf32>, tensor<200x100xf32>) -> tensor<200x100xf32>
    %b = "runtime.mul"(%g, %g) : (tensor<200x100xf32>, tensor<200x100xf32>) -> tensor<200x100xf32>
    %d = "runtime.add"(%a, %b) : (tensor<200x100xf32>, tensor<200x100xf32>) -> tensor<200x100xf32>
    "func.return"(%d, %s) : (tensor<200x100xf32>, tensor<2xf32>) -> ()
  }
}
"#;
    let mut module = Module::parse(text).unwrap();
    let before = module.to_string();
    let mut context = OptContext::new(false);
    assert!(!Hoist.run(&mut module, &mut context).unwrap());
    assert_eq!(module.to_string(), before);
}
