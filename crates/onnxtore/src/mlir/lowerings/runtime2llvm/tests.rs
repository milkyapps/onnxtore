use super::*;
use std::fs;

const MODULE: &str = r#"module {
  func.func @main_graph(%arg0: tensor<2xf32> {runtime.name = "x"}) -> (tensor<2xf32> {runtime.name = "y"}, tensor<2xf32>, tensor<2xf32>) {
    %0 = "runtime.constant"() {value = dense<"0x4122005C"> : tensor<1xf32>} : () -> tensor<1xf32>
    %none = "runtime.none"() : () -> none
    %1 = "runtime.mul"(%0, %0) : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xf32>
    %2 = "runtime.clamp"(%arg0, %1, %none) : (tensor<2xf32>, tensor<1xf32>, none) -> tensor<2xf32>
    %3, %4 = "runtime.split"(%2, %none) {axis = 0 : i64} : (tensor<2xf32>, none) -> (tensor<1xf32>, tensor<1xf32>)
    %5 = "runtime.cat"(%3, %3) {axis = 0 : i64} : (tensor<1xf32>, tensor<1xf32>) -> tensor<2xf32>
    "func.return"(%5, %5, %arg0) : (tensor<2xf32>, tensor<2xf32>, tensor<2xf32>) -> ()
  }
}
"#;

fn lower_text(text: &str) -> Result<String> {
    let lifetimes = Lifetimes::read(text.as_bytes())?;
    let mut out = Vec::new();
    emit(text.as_bytes(), &lifetimes, "m", &mut out)?;
    Ok(String::from_utf8(out)?)
}

#[test]
fn calls_the_runtime_and_releases_after_the_last_use() {
    let text = lower_text(MODULE).unwrap();
    // `A"`, NUL and a backslash: only the first is written as itself.
    assert!(text.contains(r#"@data1 = private constant [4 x i8] c"A\22\00\5C", align 16"#));
    let body: Vec<&str> = text
        .lines()
        .filter(|l| l.contains("call ") || l.contains("store ptr %"))
        .map(str::trim)
        .collect();
    let expected = [
        "%v0 = call ptr @runtime_constant(ptr %rt, i32 1, i64 1, ptr @data0, ptr @data1, i64 4)",
        "%v1 = call ptr @runtime_mul(ptr %rt, ptr %v0, ptr %v0)",
        // Used twice by one operation, released once.
        "call void @runtime_release(ptr %rt, ptr %v0)",
        // The input is borrowed and the omitted operand is null.
        "%v2 = call ptr @runtime_clamp(ptr %rt, ptr %arg0, ptr %v1, ptr null)",
        "call void @runtime_release(ptr %rt, ptr %v1)",
        "call void @runtime_split(ptr %rt, ptr %v2, ptr null, i64 0, ptr %v3.results, i64 2)",
        "call void @runtime_release(ptr %rt, ptr %v2)",
        // Never read.
        "call void @runtime_release(ptr %rt, ptr %v4)",
        "store ptr %v3, ptr %v5.inputs.0",
        "store ptr %v3, ptr %v5.inputs.1",
        "%v5 = call ptr @runtime_cat(ptr %rt, ptr %v5.inputs, i64 2, i64 0)",
        "call void @runtime_release(ptr %rt, ptr %v3)",
        "store ptr %v5, ptr %out0.addr",
        "%out1 = call ptr @runtime_retain(ptr %rt, ptr %v5)",
        "store ptr %out1, ptr %out1.addr",
        "%out2 = call ptr @runtime_retain(ptr %rt, ptr %arg0)",
        "store ptr %out2, ptr %out2.addr",
    ];
    assert_eq!(body, expected, "{text}");
    assert!(text.contains("define void @onnxtore_m_run(ptr %rt, ptr %inputs, ptr %outputs)"));
    assert!(text.contains("declare void @runtime_split(ptr, ptr, ptr, i64, ptr, i64)"));
}

#[test]
fn fetches_weights_by_name() {
    let module = r#"module attributes {runtime.weights = "m.safetensors"} {
  func.func @main_graph() -> (tensor<2048xf32>) {
    %0 = "runtime.weight"() {name = "a\22b"} : () -> tensor<2048xf32>
    "func.return"(%0) : (tensor<2048xf32>) -> ()
  }
}
"#;
    let text = lower_text(module).unwrap();
    for line in [
        r#"@data0 = private constant [14 x i8] c"m.safetensors\00""#,
        r#"@data1 = private constant [4 x i8] c"a\22b\00""#,
        "%v0 = call ptr @runtime_weight(ptr %rt, ptr @data0, ptr @data1)",
        "declare ptr @runtime_weight(ptr, ptr, ptr)",
    ] {
        assert!(text.contains(line), "missing {line}\nin:\n{text}");
    }
    let unnamed = module.replace(r#"attributes {runtime.weights = "m.safetensors"} "#, "");
    assert!(lower_text(&unnamed).is_err());
}

#[test]
fn describes_the_model() {
    let text = lower_text(MODULE).unwrap();
    // `\09` is a tab and `\0A` a newline.
    let expected = concat!(
        r"input\09f32\092\09x\0A",
        r"output\09f32\092\09y\0A",
        r"output\09f32\092\09output1\0A",
        r"output\09f32\092\09output2\0A",
        r"operations\094\0A\00",
    );
    assert!(text.contains("@onnxtore_m_info = constant ["), "{text}");
    assert!(text.contains(expected), "{text}");
}

#[test]
fn writes_literals() {
    assert_eq!(float("1.0e0 : f32").unwrap(), "0x3FF0000000000000");
    assert_eq!(float("0xFF800000 : f32").unwrap(), "0xFFF0000000000000");
    let bytes = |text| {
        let mut out = Vec::new();
        Dense::parse(text).unwrap().write(&mut out).unwrap();
        String::from_utf8(out).unwrap()
    };
    assert_eq!(
        bytes("dense<[[true], [false]]> : tensor<2x1xi1>"),
        r#"[2 x i8] c"\01\00""#
    );
    assert_eq!(bytes("dense<> : tensor<0xi64>"), "[0 x i8] zeroinitializer");
    let short = Dense::parse("dense<\"0x00\"> : tensor<2xf32>").unwrap();
    assert!(short.write(&mut Vec::new()).is_err());
}

#[test]
fn rejects_bad_modules() {
    for broken in [
        MODULE.replace("runtime.mul", "runtime.mystery"),
        MODULE.replace("(%0, %0)", "(%0, %9)"),
        MODULE.replace("func.return", "runtime.relu"),
    ] {
        assert!(lower_text(&broken).is_err(), "{broken}");
    }
}

#[test]
fn writes_beside_the_input() {
    let directory = std::env::temp_dir().join(format!("onnxtore-llvm-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let input = directory.join("my.model.runtime.mlir");
    fs::write(&input, MODULE).unwrap();
    lower(&input, &|_| ()).unwrap();
    let text = fs::read_to_string(directory.join("my.model.ll")).unwrap();
    assert!(text.contains("@onnxtore_my_model_run("));
    // The optimized module makes the same file.
    assert_eq!(
        output_path(&directory.join("my.model.runtime.opt.mlir")),
        output_path(&input)
    );
    fs::remove_dir_all(directory).unwrap();
}
