//! A scenario as an ONNX model of one node, for the libraries that run ONNX.
//!
//! The operands that are constants in the compiled model (shapes, axes, slice
//! bounds) are initializers. The others are inputs of the graph, so that nothing
//! can be computed ahead of a call.

use prost::Message;

use super::{Result, unsupported};
use crate::data::Data;
use crate::proto::{
    Attribute, Dimension, Graph, Model, Node, OperatorSet, Shape, Tensor, TensorType, Type,
    ValueInfo, attribute_type,
};
use crate::scenario::Op;

const MICROSOFT: &str = "com.microsoft";

pub struct Built {
    pub bytes: Vec<u8>,
    /// The operands the graph takes as inputs, by position, named `i<position>`.
    pub inputs: Vec<usize>,
}

fn int(name: &str, value: i64) -> Attribute {
    Attribute {
        name: name.into(),
        i: value,
        r#type: attribute_type::INT,
        ..Attribute::default()
    }
}

fn ints(name: &str, values: &[i64]) -> Attribute {
    Attribute {
        name: name.into(),
        ints: values.to_vec(),
        r#type: attribute_type::INTS,
        ..Attribute::default()
    }
}

fn float(name: &str, value: f32) -> Attribute {
    Attribute {
        name: name.into(),
        f: value,
        r#type: attribute_type::FLOAT,
        ..Attribute::default()
    }
}

fn string(name: &str, value: &str) -> Attribute {
    Attribute {
        name: name.into(),
        s: value.into(),
        r#type: attribute_type::STRING,
        ..Attribute::default()
    }
}

fn constant(name: String, data: &Data) -> Tensor {
    Tensor {
        name,
        dims: data.dims.clone(),
        data_type: data.dtype,
        raw_data: data.bytes.clone(),
        ..Tensor::default()
    }
}

fn value(name: String, data: &Data) -> ValueInfo {
    let dim = data
        .dims
        .iter()
        .map(|d| Dimension {
            dim_value: Some(*d),
            dim_param: None,
        })
        .collect();
    ValueInfo {
        name,
        r#type: Some(Type {
            tensor_type: Some(TensorType {
                elem_type: data.dtype,
                shape: Some(Shape { dim }),
            }),
        }),
    }
}

/// The operator, its domain, its attributes, and which operands are constants.
type Operator = (&'static str, &'static str, Vec<Attribute>, &'static [usize]);

fn operator(op: Op) -> Result<Operator> {
    let plain = |name| Ok((name, "", Vec::new(), &[][..]));
    match op {
        Op::Add => plain("Add"),
        Op::Sub => plain("Sub"),
        Op::Mul => plain("Mul"),
        Op::Div => plain("Div"),
        Op::Powf => plain("Pow"),
        Op::MaxPair => plain("Max"),
        Op::Neg => plain("Neg"),
        Op::Recip => plain("Reciprocal"),
        Op::Sqrt => plain("Sqrt"),
        Op::Log => plain("Log"),
        Op::Sin => plain("Sin"),
        Op::Cos => plain("Cos"),
        Op::Equal => plain("Equal"),
        Op::Lower => plain("Less"),
        Op::LowerEqual => plain("LessOrEqual"),
        Op::BoolAnd => plain("And"),
        Op::Select => plain("Where"),
        Op::Clamp => Ok(("Clip", "", vec![], &[1, 2])),
        Op::Cast { to } => Ok(("Cast", "", vec![int("to", to.into())], &[])),
        Op::Relu => plain("Relu"),
        Op::Sigmoid => plain("Sigmoid"),
        Op::Tanh => plain("Tanh"),
        Op::Elu { alpha } => Ok(("Elu", "", vec![float("alpha", alpha)], &[])),
        Op::Gelu => Ok(("Gelu", "", vec![string("approximate", "none")], &[])),
        Op::Softmax { axis } => Ok(("Softmax", "", vec![int("axis", axis)], &[])),
        Op::MeanDim { keep, .. } => {
            Ok(("ReduceMean", "", vec![int("keepdims", keep.into())], &[1]))
        }
        Op::SumDim { keep, .. } => Ok(("ReduceSum", "", vec![int("keepdims", keep.into())], &[1])),
        Op::Argmin { axis } => Ok((
            "ArgMin",
            "",
            vec![int("axis", axis), int("keepdims", 0)],
            &[],
        )),
        Op::Shape { start, end } => {
            Ok(("Shape", "", vec![int("start", start), int("end", end)], &[]))
        }
        Op::Reshape => Ok(("Reshape", "", vec![int("allowzero", 1)], &[1])),
        Op::Permute { order } => Ok(("Transpose", "", vec![ints("perm", order)], &[])),
        Op::Squeeze { .. } => Ok(("Squeeze", "", vec![], &[1])),
        Op::Unsqueeze { .. } => Ok(("Unsqueeze", "", vec![], &[1])),
        Op::Expand => Ok(("Expand", "", vec![], &[1])),
        Op::Repeat => Ok(("Tile", "", vec![], &[1])),
        Op::Slice { .. } => Ok(("Slice", "", vec![], &[1, 2, 3, 4])),
        Op::Pad { mode, .. } => {
            let name = match mode {
                runtime::pad_mode::REFLECT => "reflect",
                runtime::pad_mode::EDGE => "edge",
                runtime::pad_mode::WRAP => "wrap",
                _ => "constant",
            };
            Ok(("Pad", "", vec![string("mode", name)], &[1]))
        }
        Op::Cat { axis } => Ok(("Concat", "", vec![int("axis", axis)], &[])),
        Op::Split { axis, parts } => Ok((
            "Split",
            "",
            vec![int("axis", axis), int("num_outputs", parts as i64)],
            &[],
        )),
        Op::Take { axis } => Ok(("Gather", "", vec![int("axis", axis)], &[])),
        Op::GatherNd => plain("GatherND"),
        Op::ScatterNd => plain("ScatterND"),
        // Every operand is an input, or there would be nothing left to run.
        Op::Range => plain("Range"),
        Op::Full { value } => {
            let tensor = constant(
                String::new(),
                &Data {
                    dims: vec![1],
                    ..crate::data::float(value)
                },
            );
            let attribute = Attribute {
                name: "value".into(),
                t: Some(tensor),
                r#type: attribute_type::TENSOR,
                ..Attribute::default()
            };
            Ok(("ConstantOfShape", "", vec![attribute], &[]))
        }
        Op::Matmul => plain("MatMul"),
        Op::Conv {
            stride,
            pads,
            dilation,
        } => Ok((
            "Conv",
            "",
            vec![
                ints("strides", &[stride]),
                ints("pads", &pads),
                ints("dilations", &[dilation]),
                int("group", 1),
            ],
            &[],
        )),
        Op::ConvTranspose { stride } => Ok((
            "ConvTranspose",
            "",
            vec![ints("strides", &[stride]), int("group", 1)],
            &[],
        )),
        Op::LayerNorm { epsilon } => Ok((
            "LayerNormalization",
            "",
            vec![int("axis", -1), float("epsilon", epsilon)],
            &[],
        )),
        Op::Stft { .. } => Ok(("STFT", "", vec![int("onesided", 1)], &[1, 3])),
        Op::MatmulNbits { k, n, bits, block } => Ok((
            "MatMulNBits",
            MICROSOFT,
            vec![
                int("K", k),
                int("N", n),
                int("bits", bits),
                int("block_size", block),
                // Computed in `f32`, as the runtime does.
                int("accuracy_level", 1),
            ],
            &[],
        )),
        Op::GatherBlockQuantized { bits, block } => Ok((
            "GatherBlockQuantized",
            MICROSOFT,
            vec![
                int("bits", bits),
                int("block_size", block),
                int("gather_axis", 0),
                int("quantize_axis", 1),
            ],
            &[],
        )),
        _ => unsupported(),
    }
}

/// The model that runs `op` on operands like `data`, giving results like
/// `expected`.
pub fn build(op: Op, data: &[Data], expected: &[Data]) -> Result<Built> {
    let (op_type, domain, attribute, constants) = operator(op)?;
    let names: Vec<String> = (0..data.len()).map(|i| format!("i{i}")).collect();
    let outputs: Vec<String> = (0..expected.len()).map(|i| format!("o{i}")).collect();
    let (mut inputs, mut initializer, mut positions) = (Vec::new(), Vec::new(), Vec::new());
    for (i, operand) in data.iter().enumerate() {
        if constants.contains(&i) {
            initializer.push(constant(names[i].clone(), operand));
        } else {
            inputs.push(value(names[i].clone(), operand));
            positions.push(i);
        }
    }
    let node = Node {
        input: names,
        output: outputs.clone(),
        name: "node".into(),
        op_type: op_type.into(),
        attribute,
        domain: domain.into(),
        overload: String::new(),
    };
    let graph = Graph {
        node: vec![node],
        name: "scenario".into(),
        initializer,
        input: inputs,
        output: outputs
            .into_iter()
            .zip(expected)
            .map(|(name, like)| value(name, like))
            .collect(),
        ..Graph::default()
    };
    let set = |domain: &str, version| OperatorSet {
        domain: domain.into(),
        version,
    };
    let model = Model {
        ir_version: 9,
        graph: Some(graph),
        opset_import: vec![set("", 20), set(MICROSOFT, 1)],
        ..Model::default()
    };
    Ok(Built {
        bytes: model.encode_to_vec(),
        inputs: positions,
    })
}
