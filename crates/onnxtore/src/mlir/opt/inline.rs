//! Inlining: a call to a private function becomes the operations of that
//! function, and the functions nothing calls any more go.
//!
//! ```mlir
//! %2 = "func.call"(%0) {callee = @double}  ──►  %double.1 = "runtime.add"(%0, %0)
//! ```
//!
//! What the later passes learn and move then crosses what were the boundaries
//! of a function: a model linked into a driver's module becomes a part of it,
//! such as of its loop.
//!
//! The values of an inlined function are renamed after it, `%1` of `@f` to
//! `%f.1`, and its arguments and results are the values the call passes. Calls
//! to the host stay, as do those to functions marked for the GPU, and a call
//! giving its results other types than the function returns inside, which
//! nothing here can convert. The names a signature gives dimensions
//! (`runtime.dim_params`) are not kept.

use std::collections::{HashMap, HashSet};

use anyhow::Result;

use super::{OptContext, Pass};
use crate::mlir::ast::{Function, Module, Operation};
use crate::mlir::dialects::wgpu;

/// The pass.
pub struct Inline;

impl Pass for Inline {
    fn name(&self) -> &'static str {
        "inline"
    }

    fn run(&self, module: &mut Module, context: &mut OptContext) -> Result<bool> {
        let mut inliner = Inliner {
            functions: HashMap::new(),
            inlined: 0,
            kept: Vec::new(),
        };
        // Each function comes after those it calls, which so have no calls left
        // to inline by the time they are.
        let mut callees = Vec::with_capacity(module.callees.len());
        for mut function in std::mem::take(&mut module.callees) {
            inliner.function(&mut function);
            inliner
                .functions
                .insert(format!("@{}", function.name), function.clone());
            callees.push(function);
        }
        inliner.function(&mut module.function);

        // What the public function calls, directly or not, from the last.
        let mut called = HashSet::new();
        note_calls(&module.function, &mut called);
        for function in callees.iter().rev() {
            if called.contains(&format!("@{}", function.name)) {
                note_calls(function, &mut called);
            }
        }
        let before = callees.len();
        callees.retain(|f| called.contains(&format!("@{}", f.name)));
        let removed = before - callees.len();
        module.callees = callees;

        for kept in &inliner.kept {
            context.writeln(format_args!(
                "a call to {kept} stays: its types differ from those inside"
            ));
        }
        context.writeln(format_args!(
            "{} calls inlined, {removed} functions removed",
            inliner.inlined
        ));
        Ok(inliner.inlined + removed > 0)
    }
}

/// The callee a call names, as it spells it.
fn callee(op: &Operation) -> Option<&str> {
    let attribute = op.attributes.iter().find(|a| a.name == "callee")?;
    attribute
        .value
        .as_deref()
        .filter(|_| op.name == "func.call")
}

fn note_calls(function: &Function, called: &mut HashSet<String>) {
    let operations = function.operations.iter().flat_map(|op| op.nested());
    called.extend(operations.filter_map(callee).map(str::to_string));
}

struct Inliner {
    /// The private functions inlined into so far, by the name calls give them.
    functions: HashMap<String, Function>,
    inlined: usize,
    /// The functions of the calls left for their types.
    kept: Vec<String>,
}

/// A function being inlined into.
#[derive(Default)]
struct Caller {
    /// The names its values have.
    taken: HashSet<String>,
    /// For each result of an inlined call, the value to read instead.
    instead: HashMap<String, String>,
}

impl Caller {
    /// A name no value has, for the one called `name` in the function `of`.
    fn fresh(&mut self, of: &str, name: &str) -> String {
        let plain = format!("%{of}.{}", name.trim_start_matches('%'));
        let mut fresh = plain.clone();
        let mut next = 0;
        while !self.taken.insert(fresh.clone()) {
            next += 1;
            fresh = format!("{plain}_{next}");
        }
        fresh
    }
}

impl Inliner {
    fn function(&mut self, function: &mut Function) {
        let mut caller = Caller::default();
        function.definitions(&mut |name, _| {
            caller.taken.insert(name.to_string());
        });
        self.block(&mut function.operations, &mut caller);
    }

    /// Inlines the calls of a block and of those within it, in the order of the
    /// text, in which values are defined before they are read.
    fn block(&mut self, operations: &mut Vec<Operation>, caller: &mut Caller) {
        for mut op in std::mem::take(operations) {
            for operand in &mut op.operands {
                if let Some(value) = caller.instead.get(operand) {
                    operand.clone_from(value);
                }
            }
            if let Some(body) = self.expand(&op, caller) {
                operations.extend(body);
                self.inlined += 1;
                continue;
            }
            for region in &mut op.regions {
                self.block(&mut region.operations, caller);
            }
            operations.push(op);
        }
    }

    /// The operations to put in place of `call`, if it is one to inline, noting
    /// what its results are then called.
    fn expand(&mut self, call: &Operation, caller: &mut Caller) -> Option<Vec<Operation>> {
        let name = callee(call)?;
        let function = self.functions.get(name)?;
        if function.attributes.iter().any(|a| a.name == wgpu::TARGET.0) {
            return None;
        }
        let (returning, body) = function.operations.split_last()?;
        if returning.name != "func.return" {
            return None;
        }
        let mut types = HashMap::new();
        function.definitions(&mut |name, r#type| {
            types.insert(name, r#type);
        });
        // A call that does not fit is left for the lowering to report.
        let fits = call.operands.len() == function.arguments.len()
            && call.results.len() == returning.operands.len();
        if !fits {
            return None;
        }
        let same = returning
            .operands
            .iter()
            .zip(&call.result_types)
            .all(|(value, spelled)| types.get(value.as_str()) == Some(&spelled.as_str()));
        if !same {
            self.kept.push(name.to_string());
            return None;
        }

        // What each value of the function is called in the caller.
        let mut names: HashMap<String, String> = function
            .arguments
            .iter()
            .map(|a| a.id.clone())
            .zip(call.operands.iter().cloned())
            .collect();
        for op in body {
            op.definitions(&mut |value, _| {
                names.insert(value.to_string(), caller.fresh(&name[1..], value));
            });
        }
        let rename = |value: &mut String| {
            if let Some(new) = names.get(value) {
                value.clone_from(new);
            }
        };
        let mut body = body.to_vec();
        rename_block(&mut body, &rename);
        for (result, value) in call.results.iter().zip(&returning.operands) {
            let mut value = value.clone();
            rename(&mut value);
            caller.instead.insert(result.clone(), value);
        }
        Some(body)
    }
}

/// Renames every value of a block, where it is defined and where it is read.
fn rename_block(operations: &mut [Operation], rename: &impl Fn(&mut String)) {
    for op in operations {
        op.results.iter_mut().for_each(rename);
        op.operands.iter_mut().for_each(rename);
        for region in &mut op.regions {
            region.arguments.iter_mut().for_each(|a| rename(&mut a.id));
            rename_block(&mut region.operations, rename);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs the pass; returns the module, what it printed, and whether it says
    /// it modified the module.
    fn inline(text: &str) -> (String, String, bool) {
        let mut module = Module::parse(text).unwrap();
        let mut context = OptContext::new(false);
        let modified = Inline.run(&mut module, &mut context).unwrap();
        module.check_names().unwrap();
        (module.to_string(), context.output().to_string(), modified)
    }

    /// A function with a loop, calling one calling the host, itself called
    /// twice; one marked for the GPU; one that returns its argument.
    const CALLS: &str = r#"module {
  func.func private @note(tensor<2xf32>) -> ()
  func.func private @twice(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
    "func.call"(%arg0) {callee = @note} : (tensor<2xf32>) -> ()
    %0 = "runtime.add"(%arg0, %arg0) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%0) : (tensor<2xf32>) -> ()
  }
  func.func private @wgpu_0(%arg0: tensor<2xf32>) -> (tensor<2xf32>) attributes {runtime.target = "wgpu"} {
    %0 = "runtime.neg"(%arg0) : (tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%0) : (tensor<2xf32>) -> ()
  }
  func.func private @same(%arg0: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
    "func.return"(%arg0, %arg0) : (tensor<2xf32>, tensor<2xf32>) -> ()
  }
  func.func private @model(%x: tensor<2xf32>) -> (tensor<2xf32>) {
    %0 = "test.loop"(%x) ({
    ^bb0(%a: tensor<2xf32>):
      %1 = "func.call"(%a) {callee = @twice} : (tensor<2xf32>) -> tensor<2xf32>
      "test.yield"(%1) : (tensor<2xf32>) -> ()
    }) : (tensor<2xf32>) -> tensor<2xf32>
    %2 = "func.call"(%0) {callee = @wgpu_0} : (tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%2) : (tensor<2xf32>) -> ()
  }
  func.func @main_graph(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
    %0, %1 = "func.call"(%arg0) {callee = @same} : (tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>)
    %2 = "func.call"(%1) {callee = @model} : (tensor<2xf32>) -> tensor<2xf32>
    %3 = "func.call"(%2) {callee = @model} : (tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%3) : (tensor<2xf32>) -> ()
  }
}
"#;

    const INLINED: &str = r#"module {
  func.func private @note(tensor<2xf32>) -> ()
  func.func private @wgpu_0(%arg0: tensor<2xf32>) -> (tensor<2xf32>) attributes {runtime.target = "wgpu"} {
    %0 = "runtime.neg"(%arg0) : (tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%0) : (tensor<2xf32>) -> ()
  }
  func.func @main_graph(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
    %model.0 = "test.loop"(%arg0) ({
    ^bb0(%model.a: tensor<2xf32>):
      "func.call"(%model.a) {callee = @note} : (tensor<2xf32>) -> ()
      %model.twice.0 = "runtime.add"(%model.a, %model.a) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
      "test.yield"(%model.twice.0) : (tensor<2xf32>) -> ()
    }) : (tensor<2xf32>) -> tensor<2xf32>
    %model.2 = "func.call"(%model.0) {callee = @wgpu_0} : (tensor<2xf32>) -> tensor<2xf32>
    %model.0_1 = "test.loop"(%model.2) ({
    ^bb0(%model.a_1: tensor<2xf32>):
      "func.call"(%model.a_1) {callee = @note} : (tensor<2xf32>) -> ()
      %model.twice.0_1 = "runtime.add"(%model.a_1, %model.a_1) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
      "test.yield"(%model.twice.0_1) : (tensor<2xf32>) -> ()
    }) : (tensor<2xf32>) -> tensor<2xf32>
    %model.2_1 = "func.call"(%model.0_1) {callee = @wgpu_0} : (tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%model.2_1) : (tensor<2xf32>) -> ()
  }
}
"#;

    #[test]
    fn puts_each_function_in_place_of_its_calls() {
        let (module, printed, modified) = inline(CALLS);
        assert_eq!(module, INLINED);
        assert!(modified);
        // `@twice` in `@model`, `@same`, and `@model` twice.
        assert_eq!(printed, "4 calls inlined, 3 functions removed\n");
        let (again, _, modified) = inline(&module);
        assert!(!modified && again == module);
    }

    #[test]
    fn keeps_a_call_whose_types_the_function_spells_otherwise() {
        // Inside, the sum is of any size.
        let text = CALLS.replace(
            "    %0 = \"runtime.add\"(%arg0, %arg0) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>\n    \"func.return\"(%0) : (tensor<2xf32>)",
            "    %0 = \"runtime.add\"(%arg0, %arg0) : (tensor<2xf32>, tensor<2xf32>) -> tensor<?xf32>\n    \"func.return\"(%0) : (tensor<?xf32>)",
        );
        let (module, printed, _) = inline(&text);
        assert!(printed.contains("a call to @twice stays"), "{printed}");
        assert!(module.contains("func.func private @twice("), "{module}");
        assert_eq!(module.matches("callee = @twice").count(), 2, "{module}");
        assert!(!module.contains("callee = @model"), "{module}");
    }
}
