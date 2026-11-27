//! What is measured, in no library's terms.

use crate::data::{Data, Gen, count};

/// An operation and its attributes. Its operands are those of the ONNX
/// operator, in the same order; omitted optional ones are left off the end.
#[derive(Clone, Copy)]
pub enum Op {
    // The runtime's own functions, mostly without a counterpart elsewhere.
    Lifecycle,
    Retain,
    TensorNew,
    TensorRead,
    TensorDtype,
    TensorRank,
    TensorDims,
    Constant,
    /// Reads the index of a file of that many tensors, of that many bytes each.
    LoadWeights {
        tensors: usize,
        size: usize,
    },
    CachedWeight {
        tensors: usize,
        size: usize,
    },
    /// Loads a file and reads its one tensor.
    FirstWeight {
        size: usize,
    },

    Add,
    Sub,
    Mul,
    Div,
    Powf,
    MaxPair,
    Neg,
    Recip,
    Sqrt,
    Log,
    Sin,
    Cos,
    Equal,
    Lower,
    LowerEqual,
    BoolAnd,
    Select,
    Clamp,
    Cast {
        to: i32,
    },

    Relu,
    Sigmoid,
    Tanh,
    Elu {
        alpha: f32,
    },
    Gelu,
    Softmax {
        axis: i64,
    },

    MeanDim {
        axis: i64,
        keep: bool,
    },
    SumDim {
        axis: i64,
        keep: bool,
    },
    Argmin {
        axis: i64,
    },

    Shape {
        start: i64,
        end: i64,
    },
    Reshape,
    Permute {
        order: &'static [i64],
    },
    Squeeze {
        axis: i64,
    },
    Unsqueeze {
        axis: i64,
    },
    Expand,
    Repeat,
    /// Keeps `start..end` of one axis.
    Slice {
        axis: i64,
        start: i64,
        end: i64,
    },
    /// Pads the last of three dimensions.
    Pad {
        mode: i32,
        before: i64,
        after: i64,
    },
    Cat {
        axis: i64,
    },
    Split {
        axis: i64,
        parts: usize,
    },

    Take {
        axis: i64,
    },
    GatherNd,
    ScatterNd,
    Range,
    Full {
        value: f32,
    },

    Matmul,
    /// One dimensional.
    Conv {
        stride: i64,
        pads: [i64; 2],
        dilation: i64,
    },
    /// One dimensional, unpadded.
    ConvTranspose {
        stride: i64,
    },
    LayerNorm {
        epsilon: f32,
    },
    /// Real signal, one-sided.
    Stft {
        step: usize,
        size: usize,
    },

    MatmulNbits {
        k: i64,
        n: i64,
        bits: i64,
        block: i64,
    },
    GatherBlockQuantized {
        bits: i64,
        block: i64,
    },
}

impl Op {
    /// The runtime function measured, without its `runtime_` prefix.
    pub fn name(self) -> &'static str {
        match self {
            Op::Lifecycle => "new",
            Op::Retain => "retain",
            Op::TensorNew => "tensor_new",
            Op::TensorRead => "tensor_read",
            Op::TensorDtype => "tensor_dtype",
            Op::TensorRank => "tensor_rank",
            Op::TensorDims => "tensor_dims",
            Op::Constant => "constant",
            Op::LoadWeights { .. } => "load_weights",
            Op::CachedWeight { .. } | Op::FirstWeight { .. } => "weight",
            Op::Add => "add",
            Op::Sub => "sub",
            Op::Mul => "mul",
            Op::Div => "div",
            Op::Powf => "powf",
            Op::MaxPair => "max_pair",
            Op::Neg => "neg",
            Op::Recip => "recip",
            Op::Sqrt => "sqrt",
            Op::Log => "log",
            Op::Sin => "sin",
            Op::Cos => "cos",
            Op::Equal => "equal",
            Op::Lower => "lower",
            Op::LowerEqual => "lower_equal",
            Op::BoolAnd => "bool_and",
            Op::Select => "select",
            Op::Clamp => "clamp",
            Op::Cast { .. } => "cast",
            Op::Relu => "relu",
            Op::Sigmoid => "sigmoid",
            Op::Tanh => "tanh",
            Op::Elu { .. } => "elu",
            Op::Gelu => "gelu",
            Op::Softmax { .. } => "softmax",
            Op::MeanDim { .. } => "mean_dim",
            Op::SumDim { .. } => "sum_dim",
            Op::Argmin { .. } => "argmin",
            Op::Shape { .. } => "shape",
            Op::Reshape => "reshape",
            Op::Permute { .. } => "permute",
            Op::Squeeze { .. } => "squeeze_dims",
            Op::Unsqueeze { .. } => "unsqueeze_dims",
            Op::Expand => "expand",
            Op::Repeat => "repeat",
            Op::Slice { .. } => "slice",
            Op::Pad { .. } => "pad",
            Op::Cat { .. } => "cat",
            Op::Split { .. } => "split",
            Op::Take { .. } => "take",
            Op::GatherNd => "gather_nd",
            Op::ScatterNd => "scatter_nd",
            Op::Range => "range",
            Op::Full { .. } => "full",
            Op::Matmul => "matmul",
            Op::Conv { .. } => "conv",
            Op::ConvTranspose { .. } => "conv_transpose",
            Op::LayerNorm { .. } => "layer_norm",
            Op::Stft { .. } => "stft",
            Op::MatmulNbits { .. } => "matmul_nbits",
            Op::GatherBlockQuantized { .. } => "gather_block_quantized",
        }
    }

    /// Other runtime functions the same call goes through.
    pub fn also(self) -> &'static [&'static str] {
        match self {
            Op::Lifecycle => &["destroy"],
            Op::Retain => &["release"],
            _ => &[],
        }
    }
}

/// How much one call does, for the throughput column.
#[derive(Clone, Copy)]
pub enum Work {
    /// Elements of the result.
    Elements(u64),
    /// Multiply-accumulate operations.
    Macs(u64),
    /// Bytes copied.
    Bytes(u64),
    /// Nothing that grows with the sizes: only metadata changes.
    Call,
}

impl Work {
    /// The elements of a result of shape `dims`.
    pub fn of(dims: &[i64]) -> Self {
        Self::Elements(count(dims))
    }
}

type Inputs = Box<dyn Fn(&mut Gen) -> Vec<Data>>;

pub struct Scenario {
    pub op: Op,
    pub name: String,
    pub work: Work,
    inputs: Inputs,
}

impl Scenario {
    /// The name without the backend.
    pub fn id(&self) -> String {
        format!("{}/{}", self.op.name(), self.name)
    }

    /// Builds the operands, which only selected scenarios need.
    pub fn inputs(&self) -> Vec<Data> {
        (self.inputs)(&mut Gen::new(&self.id()))
    }
}

#[derive(Default)]
pub struct Scenarios(pub Vec<Scenario>);

impl Scenarios {
    pub fn add(
        &mut self,
        op: Op,
        name: impl Into<String>,
        work: Work,
        inputs: impl Fn(&mut Gen) -> Vec<Data> + 'static,
    ) {
        self.0.push(Scenario {
            op,
            name: name.into(),
            work,
            inputs: Box::new(inputs),
        });
    }

    /// Fails if the runtime exports a function no scenario covers.
    pub fn assert_complete(&self) {
        let source = include_str!("../../../crates/runtime/src/lib.rs");
        let missing: Vec<&str> = source
            .split("fn runtime_")
            .skip(1)
            .filter_map(|rest| rest.split_once('(').map(|(name, _)| name))
            .filter(|function| {
                !self
                    .0
                    .iter()
                    .any(|s| s.op.name() == *function || s.op.also().contains(function))
            })
            .collect();
        assert!(missing.is_empty(), "no benchmark for {missing:?}");
    }
}
