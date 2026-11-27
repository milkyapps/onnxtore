use super::*;

fn value(name: &str, elem_type: i32, dims: &[&str]) -> onnx::ValueInfo {
    let dim = dims
        .iter()
        .map(|d| match d.parse() {
            Ok(size) => onnx::Dimension {
                dim_value: Some(size),
                dim_param: None,
            },
            Err(_) => onnx::Dimension {
                dim_value: None,
                dim_param: Some(d.to_string()),
            },
        })
        .collect();
    onnx::ValueInfo {
        name: name.into(),
        r#type: Some(onnx::Type {
            tensor_type: Some(onnx::TensorType {
                elem_type,
                shape: Some(onnx::Shape { dim }),
            }),
        }),
    }
}

fn node(op: &str, inputs: &[&str], outputs: &[&str]) -> onnx::Node {
    onnx::Node {
        op_type: op.into(),
        input: inputs.iter().map(|s| s.to_string()).collect(),
        output: outputs.iter().map(|s| s.to_string()).collect(),
        ..Default::default()
    }
}

/// x -> Add(x, w) -> a custom op with an omitted input and two outputs.
fn model() -> onnx::Model {
    let mut custom = node("Thing", &["sum", ""], &["y", ""]);
    custom.domain = "com.example".into();
    custom.attribute = vec![onnx::Attribute {
        name: "alpha".into(),
        r#type: attribute_type::FLOAT,
        f: 1.0,
        ..Default::default()
    }];
    onnx::Model {
        graph: Some(onnx::Graph {
            input: vec![value("x", 1, &["batch", "2"])],
            output: vec![value("y", 1, &["batch", "2"])],
            initializer: vec![onnx::Tensor {
                name: "w".into(),
                dims: vec![2],
                data_type: 1,
                float_data: vec![1.0, 2.0],
                ..Default::default()
            }],
            node: vec![node("Add", &["x", "w"], &["sum"]), custom],
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn emit(model: &onnx::Model) -> Result<String> {
    let mut out = Vec::new();
    write_model(&mut out, model, Path::new("."), "m.safetensors", &|_| ())?;
    Ok(String::from_utf8(out)?)
}

#[test]
fn maps_each_construct() {
    let text = emit(&model()).unwrap();
    let expected = [
        r#"func.func @main_graph(%arg0: tensor<?x2xf32> {onnx.name = "x", onnx.dim_params = ["batch", ""]})"#,
        r#"%0 = "onnx.Constant"() {onnx.output_names = ["w"], value = dense<"0x0000803F00000040"> : tensor<2xf32>} : () -> tensor<2xf32>"#,
        r#"%1 = "onnx.Add"(%arg0, %0) {onnx.output_names = ["sum"]} : (tensor<?x2xf32>, tensor<2xf32>) -> tensor<*x!onnx.unknown>"#,
        r#"%2 = "onnx.NoValue"() {value} : () -> none"#,
        r#"%3, %4 = "onnx.Custom"(%1, %2)"#,
        r#"domain_name = "com.example", function_name = "Thing", alpha = 1.0e0 : f32}"#,
        r#"-> (tensor<?x2xf32>, none)"#,
        r#""onnx.Return"(%3) : (tensor<?x2xf32>) -> ()"#,
    ];
    for line in expected {
        assert!(text.contains(line), "missing {line}\nin:\n{text}");
    }
}

#[test]
fn moves_large_constants_to_the_weights() {
    let mut model = model();
    let graph = model.graph.as_mut().unwrap();
    // One float more than stays inline, once as an initializer and once held by
    // a `Constant` node.
    let large = onnx::Tensor {
        name: "w".into(),
        dims: vec![1025],
        data_type: 1,
        raw_data: vec![7; 4100],
        ..Default::default()
    };
    graph.initializer = vec![large.clone()];
    let mut constant = node("Constant", &[], &["c"]);
    constant.attribute = vec![onnx::Attribute {
        name: "value".into(),
        r#type: attribute_type::TENSOR,
        t: Some(large),
        ..Default::default()
    }];
    graph.node.insert(0, constant);

    let weights = take_weights(&mut model, Path::new(".")).unwrap();
    let names: Vec<&str> = weights.iter().map(|w| w.name.as_str()).collect();
    assert_eq!(names, ["w", "c"]);
    assert!(
        weights
            .iter()
            .all(|w| w.bytes == [7; 4100] && w.shape == [1025])
    );

    let text = emit(&model).unwrap();
    for line in [
        r#"onnx.weights = "m.safetensors","#,
        r#"%0 = "onnx.Constant"() {onnx.output_names = ["w"], weight = "w"} : () -> tensor<1025xf32>"#,
        r#"%1 = "onnx.Constant"() {onnx.output_names = ["c"], weight = "c"} : () -> tensor<1025xf32>"#,
    ] {
        assert!(text.contains(line), "missing {line}\nin:\n{text}");
    }
}

#[test]
fn rejects_what_it_cannot_represent() {
    let mut subgraph = model();
    subgraph.graph.as_mut().unwrap().node[0].attribute = vec![onnx::Attribute {
        name: "body".into(),
        r#type: 5,
        ..Default::default()
    }];
    assert!(emit(&subgraph).is_err());

    let mut unordered = model();
    unordered.graph.as_mut().unwrap().node.reverse();
    assert!(emit(&unordered).is_err());

    let mut short = model();
    short.graph.as_mut().unwrap().initializer[0].dims = vec![3];
    assert!(emit(&short).is_err());
}

#[test]
fn reads_external_data() {
    let directory = std::env::temp_dir().join(format!("onnxtore-ext-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    fs::write(directory.join("w.data"), [9, 1, 2, 9]).unwrap();
    let entry = |key: &str, value: &str| onnx::Entry {
        key: key.into(),
        value: value.into(),
    };
    let mut tensor = onnx::Tensor {
        dims: vec![2],
        data_type: 2,
        data_location: 1,
        external_data: vec![
            entry("location", "w.data"),
            entry("offset", "1"),
            entry("length", "2"),
        ],
        ..Default::default()
    };
    assert_eq!(tensor_bytes(&tensor, &directory).unwrap().as_ref(), [1, 2]);
    tensor.external_data[0] = entry("location", "../w.data");
    assert!(tensor_bytes(&tensor, &directory).is_err());
    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn converts_replacing_what_was_there() {
    let root = std::env::temp_dir().join(format!("onnxtore-mlir-{}", std::process::id()));
    let (models, temp, out) = (root.join("models/a"), root.join("temp/a"), root.join("out"));
    fs::create_dir_all(&models).unwrap();
    let path = models.join("m.onnx");
    fs::write(&path, model().encode_to_vec()).unwrap();
    let (dest, pack) = (temp.join("a.m.onnx.mlir"), out.join("a.m.safetensors"));
    let convert = || convert(&path, &dest, &pack, &|_| ());
    convert().unwrap();
    // The text asks for the weights by the pack's name.
    let text = fs::read_to_string(&dest).unwrap();
    assert!(
        text.contains(r#"onnx.weights = "a.m.safetensors","#),
        "{text}"
    );
    fs::write(&dest, "stale").unwrap();
    convert().unwrap();
    assert_eq!(fs::read_to_string(&dest).unwrap(), text);
    assert!(pack.is_file());
    // Nothing is written beside the model.
    assert_eq!(fs::read_dir(&models).unwrap().count(), 1);
    let dotted = output_path(Path::new("a/model.v2.onnx"));
    assert_eq!(dotted, Path::new("a/model.v2.onnx.mlir"));
    // A failure keeps the previous output and leaves nothing partial behind.
    fs::write(&path, "not protobuf").unwrap();
    assert!(convert().is_err());
    assert_eq!(fs::read_dir(&temp).unwrap().count(), 1);
    fs::remove_dir_all(root).unwrap();
}
