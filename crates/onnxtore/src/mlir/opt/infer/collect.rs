//! Writing down what the signature and each operation say, in one pass over
//! the function.

use std::collections::HashMap;

use super::rules::{Arith, Compare, Rule};
use super::{Aspect, Constraint, Entry, Fact, Literal, Problem, Value, Var, read_type};
use crate::mlir::ast::{Module, Operation};

/// The line of the signature; the operations follow it, one per line.
const SIGNATURE: usize = 2;

/// The constraints of `module`.
pub fn collect(module: &Module) -> Problem {
    let mut builder = Builder::default();
    builder
        .problem
        .headers
        .insert(SIGNATURE, "arguments".into());
    for argument in &module.function.arguments {
        let value = builder.value(&argument.id);
        builder.declared(SIGNATURE, value, &argument.r#type);
    }
    for (index, op) in module.function.operations.iter().enumerate() {
        let line = SIGNATURE + 1 + index;
        builder.problem.headers.insert(line, header(op));
        let results: Vec<Value> = op.results.iter().map(|r| builder.value(r)).collect();
        for (value, r#type) in results.iter().zip(&op.result_types) {
            builder.declared(line, *value, r#type);
        }
        if let [result] = results.as_slice() {
            builder.operation(line, op, *result);
        }
    }
    builder.problem
}

/// `%2 = runtime.add(%0, %1)`
fn header(op: &Operation) -> String {
    let call = format!("{}({})", op.name, op.operands.join(", "));
    match op.results.as_slice() {
        [] => call,
        results => format!("{} = {call}", results.join(", ")),
    }
}

fn element(value: Value) -> Var {
    Var {
        value,
        aspect: Aspect::Element,
    }
}

fn shape(value: Value) -> Var {
    Var {
        value,
        aspect: Aspect::Shape,
    }
}

fn contents(value: Value) -> Var {
    Var {
        value,
        aspect: Aspect::Contents,
    }
}

/// The value of an attribute, as spelled.
fn attribute<'a>(op: &'a Operation, name: &str) -> Option<&'a str> {
    op.attributes
        .iter()
        .find(|a| a.name == name)
        .and_then(|a| a.value.as_deref())
}

/// `5 : i64`
fn integer(op: &Operation, name: &str) -> Option<i64> {
    attribute(op, name)?.strip_suffix(" : i64")?.parse().ok()
}

/// `[0, 2, 1]`
fn integers(op: &Operation, name: &str) -> Option<Vec<i64>> {
    let list = attribute(op, name)?.strip_prefix('[')?.strip_suffix(']')?;
    list.split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(|item| item.parse().ok())
        .collect()
}

#[derive(Default)]
struct Builder {
    problem: Problem,
    ids: HashMap<String, Value>,
}

impl Builder {
    /// The value called `name`, made the first time it is seen.
    fn value(&mut self, name: &str) -> Value {
        if let Some(value) = self.ids.get(name) {
            return *value;
        }
        let value = self.problem.values.len();
        self.problem.values.push(name.to_string());
        self.ids.insert(name.to_string(), value);
        value
    }

    fn add(&mut self, line: usize, constraint: Constraint) {
        // A constant's declared type says again what its value does.
        let entries = self.problem.entries.iter().rev();
        if entries
            .take_while(|e| e.line == line)
            .any(|e| e.constraint == constraint)
        {
            return;
        }
        self.problem.entries.push(Entry { constraint, line });
    }

    fn is(&mut self, line: usize, var: Var, fact: Fact) {
        self.add(line, Constraint::Is(var, fact));
    }

    fn same(&mut self, line: usize, a: Var, b: Var) {
        self.add(line, Constraint::Same(a, b));
    }

    fn rule(&mut self, line: usize, rule: Rule, inputs: Vec<Value>, output: Var) {
        self.add(
            line,
            Constraint::Rule {
                rule,
                inputs,
                output,
            },
        );
    }

    /// What a declared type says of `value`.
    fn declared(&mut self, line: usize, value: Value, r#type: &str) {
        let (known, dims) = read_type(r#type);
        if let Some(known) = known {
            self.is(line, element(value), Fact::Element(known.to_string()));
        }
        if let Some(dims) = dims {
            self.is(line, shape(value), Fact::Shape(dims));
        }
    }

    /// What `op`, with the single result `out`, says. An operation without rules
    /// says nothing more than its declared types.
    fn operation(&mut self, line: usize, op: &Operation, out: Value) {
        let Some(name) = op.name.strip_prefix("runtime.") else {
            return;
        };
        // An omitted optional operand is `None`.
        let operands: Vec<Option<Value>> = op
            .operands
            .iter()
            .enumerate()
            .map(|(i, operand)| {
                let omitted = op.operand_types.get(i).is_some_and(|t| t == "none");
                (!omitted).then(|| self.value(operand))
            })
            .collect();
        let x = |i: usize| operands.get(i).copied().flatten();
        // The operands that are there, in order.
        let present: Vec<Value> = operands.iter().flatten().copied().collect();

        match name {
            "constant" => {
                let Some(literal) = attribute(op, "value").and_then(Literal::read) else {
                    return;
                };
                self.is(line, element(out), Fact::Element(literal.element));
                let dims = literal.dims.iter().map(|d| Some(*d)).collect();
                self.is(line, shape(out), Fact::Shape(dims));
                if let Some(items) = literal.contents {
                    self.is(line, contents(out), Fact::Contents(items));
                }
            }
            "full" => {
                let Some(target) = x(0) else { return };
                self.rule(line, Rule::FullShape, vec![target], shape(out));
                let Some(literal) = attribute(op, "value").and_then(Literal::read) else {
                    return;
                };
                self.is(line, element(out), Fact::Element(literal.element));
                if let Some([Some(value)]) = literal.contents.as_deref() {
                    let rule = Rule::FullContents { value: *value };
                    self.rule(line, rule, vec![target], contents(out));
                }
            }
            "add" | "sub" | "mul" | "div" | "powf" | "max_pair" => {
                let (Some(a), Some(b)) = (x(0), x(1)) else {
                    return;
                };
                self.rule(line, Rule::Broadcast, vec![a, b], shape(out));
                self.same(line, element(out), element(a));
                // The exponent of `powf` may be of another type.
                if name != "powf" {
                    self.same(line, element(a), element(b));
                }
                let arith = match name {
                    "add" => Arith::Add,
                    "sub" => Arith::Sub,
                    "mul" => Arith::Mul,
                    "div" => Arith::Div,
                    _ => return,
                };
                self.rule(line, Rule::Arith(arith), vec![a, b], contents(out));
            }
            "equal" | "lower" | "lower_equal" | "bool_and" => {
                let (Some(a), Some(b)) = (x(0), x(1)) else {
                    return;
                };
                self.rule(line, Rule::Broadcast, vec![a, b], shape(out));
                self.is(line, element(out), Fact::Element("i1".into()));
                self.same(line, element(a), element(b));
                let compare = match name {
                    "equal" => Compare::Equal,
                    "lower" => Compare::Lower,
                    "lower_equal" => Compare::LowerEqual,
                    _ => Compare::And,
                };
                self.rule(line, Rule::Compare(compare), vec![a, b], contents(out));
            }
            "select" => {
                let (Some(flags), Some(yes), Some(no)) = (x(0), x(1), x(2)) else {
                    return;
                };
                let inputs = vec![flags, yes, no];
                self.rule(line, Rule::Broadcast, inputs.clone(), shape(out));
                self.is(line, element(flags), Fact::Element("i1".into()));
                self.same(line, element(out), element(yes));
                self.same(line, element(yes), element(no));
                self.rule(line, Rule::Select, inputs, contents(out));
            }
            "neg" => {
                let Some(input) = x(0) else { return };
                self.same(line, shape(out), shape(input));
                self.same(line, element(out), element(input));
                self.rule(line, Rule::Neg, vec![input], contents(out));
            }
            // Element-wise, or like it: the shape and type of the first operand.
            "recip" | "sqrt" | "log" | "sin" | "cos" | "relu" | "sigmoid" | "tanh" | "elu"
            | "gelu" | "softmax" | "clamp" | "layer_norm" => {
                let Some(input) = x(0) else { return };
                self.same(line, shape(out), shape(input));
                self.same(line, element(out), element(input));
            }
            "cast" => {
                let (Some(input), Some(to)) = (x(0), attribute(op, "dtype")) else {
                    return;
                };
                self.is(line, element(out), Fact::Element(to.to_string()));
                self.same(line, shape(out), shape(input));
                let rule = Rule::Cast { to: to.to_string() };
                self.rule(line, rule, vec![input], contents(out));
            }
            "shape" => {
                let Some(input) = x(0) else { return };
                let start = integer(op, "start").unwrap_or(0);
                let end = integer(op, "end").unwrap_or(i64::MAX);
                self.is(line, element(out), Fact::Element("i64".into()));
                let length = Rule::ShapeLength { start, end };
                self.rule(line, length, vec![input], shape(out));
                let of = Rule::ShapeOf { start, end };
                self.rule(line, of, vec![input], contents(out));
            }
            // The same elements, in the same order, under another shape.
            "reshape" | "squeeze_dims" | "unsqueeze_dims" => {
                let Some(input) = x(0) else { return };
                let rule = match name {
                    "reshape" => Rule::Reshape {
                        allowzero: integer(op, "allowzero") == Some(1),
                    },
                    "squeeze_dims" => Rule::Squeeze {
                        axes: x(1).is_some(),
                    },
                    _ => Rule::Unsqueeze,
                };
                self.rule(line, rule, present, shape(out));
                self.same(line, contents(out), contents(input));
                self.same(line, element(out), element(input));
            }
            "permute" => {
                let (Some(input), Some(perm)) = (x(0), integers(op, "perm")) else {
                    return;
                };
                self.rule(line, Rule::Permute { perm }, vec![input], shape(out));
                self.same(line, element(out), element(input));
            }
            "expand" => {
                let (Some(input), Some(target)) = (x(0), x(1)) else {
                    return;
                };
                let inputs = vec![input, target];
                self.rule(line, Rule::Expand, inputs.clone(), shape(out));
                self.rule(line, Rule::ExpandContents, inputs, contents(out));
                self.same(line, element(out), element(input));
            }
            "slice" => {
                let Some(input) = x(0) else { return };
                let (axes, steps) = (x(3).is_some(), x(4).is_some());
                let rule = Rule::Slice { axes, steps };
                self.rule(line, rule, present.clone(), shape(out));
                let rule = Rule::SliceContents { axes, steps };
                self.rule(line, rule, present, contents(out));
                self.same(line, element(out), element(input));
            }
            "take" => {
                let (Some(data), Some(indices), Some(axis)) = (x(0), x(1), integer(op, "axis"))
                else {
                    return;
                };
                let inputs = vec![data, indices];
                self.rule(line, Rule::Take { axis }, inputs.clone(), shape(out));
                let rule = Rule::TakeContents { axis };
                self.rule(line, rule, inputs, contents(out));
                self.same(line, element(out), element(data));
            }
            "range" => {
                let (Some(start), Some(limit), Some(delta)) = (x(0), x(1), x(2)) else {
                    return;
                };
                let inputs = vec![start, limit, delta];
                // One dimension, however long.
                self.is(line, shape(out), Fact::Shape(vec![None]));
                self.rule(line, Rule::RangeLength, inputs.clone(), shape(out));
                self.rule(line, Rule::RangeContents, inputs, contents(out));
                self.same(line, element(out), element(start));
                self.same(line, element(start), element(limit));
                self.same(line, element(start), element(delta));
            }
            "mean_dim" | "sum_dim" => {
                let Some(input) = x(0) else { return };
                let rule = Rule::Reduce {
                    keepdims: integer(op, "keepdims") != Some(0),
                    noop: integer(op, "noop_with_empty_axes") == Some(1),
                    axes: x(1).is_some(),
                };
                self.rule(line, rule, present, shape(out));
                self.same(line, element(out), element(input));
            }
            "argmin" => {
                let (Some(input), Some(axis)) = (x(0), integer(op, "axis")) else {
                    return;
                };
                let keepdims = integer(op, "keepdims") != Some(0);
                let rule = Rule::ArgReduce { axis, keepdims };
                self.rule(line, rule, vec![input], shape(out));
                self.is(line, element(out), Fact::Element("i64".into()));
            }
            "matmul" => {
                let (Some(a), Some(b)) = (x(0), x(1)) else {
                    return;
                };
                self.rule(line, Rule::Matmul, vec![a, b], shape(out));
                self.same(line, element(out), element(a));
                self.same(line, element(a), element(b));
            }
            "matmul_nbits" => {
                let (Some(a), Some(n)) = (x(0), integer(op, "N")) else {
                    return;
                };
                self.rule(line, Rule::MatmulNbits { n }, vec![a], shape(out));
                self.same(line, element(out), element(a));
            }
            "gather_block_quantized" => {
                let (Some(data), Some(indices), Some(scales), Some(bits)) =
                    (x(0), x(1), x(2), integer(op, "bits"))
                else {
                    return;
                };
                let rule = Rule::GatherBlockQuantized { bits };
                self.rule(line, rule, vec![data, indices], shape(out));
                self.same(line, element(out), element(scales));
            }
            "scatter_nd" => {
                let Some(data) = x(0) else { return };
                self.same(line, shape(out), shape(data));
                self.same(line, element(out), element(data));
            }
            "cat" => {
                let Some(axis) = integer(op, "axis") else {
                    return;
                };
                if present.len() != op.operands.len() {
                    return;
                }
                self.rule(line, Rule::Concat { axis }, present.clone(), shape(out));
                let rule = Rule::ConcatContents { axis };
                self.rule(line, rule, present.clone(), contents(out));
                for input in present {
                    self.same(line, element(out), element(input));
                }
            }
            _ => {}
        }
    }
}
