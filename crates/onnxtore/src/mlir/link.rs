//! Links modules into one, so that a function of one can call the models of
//! others, and what is done to the result can look into them all.
//!
//! The *main* module declares each model it calls as it would a host function,
//! `func.func private @talker(types) -> (types)`. Linking the module called
//! `talker` defines it: its public function becomes the private `@talker`, and
//! its private functions `@talker.<name>`. The models keep their weights in
//! files of their own, so each `runtime.weight` gets the attribute `file`, in
//! place of the module attribute `runtime.weights`. Declarations nothing is
//! linked for stay host functions.

use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result, ensure};

use crate::mlir::ast::{Attribute, Function, Module, Operation};

/// The module attribute naming the weights file.
const WEIGHTS: &str = "runtime.weights";

/// `main` with each of `models`, given with the name it is declared under, in
/// the order of the result.
pub fn link(mut main: Module, models: Vec<(String, Module)>) -> Result<Module> {
    place_weights(&mut main)?;
    // A function is written before those calling it, so the models come first.
    let mut functions = Vec::new();
    for (name, mut model) in models {
        let place = main
            .externals
            .iter()
            .position(|d| d.name == name)
            .with_context(|| format!("the module declares no @{name} to link"))?;
        let declared = main.externals.remove(place);
        let defined = &model.function;
        let takes: Vec<&String> = defined.arguments.iter().map(|a| &a.r#type).collect();
        let returns: Vec<&String> = defined.results.iter().map(|r| &r.r#type).collect();
        ensure!(
            takes.iter().copied().eq(&declared.arguments)
                && returns.iter().copied().eq(&declared.results),
            "the model @{name} takes or returns other types than it is declared with\n\
             it is     {}\n\
             declared  {}",
            signature(&takes, &returns),
            signature(
                &declared.arguments.iter().collect::<Vec<_>>(),
                &declared.results.iter().collect::<Vec<_>>()
            )
        );
        ensure!(
            model.externals.is_empty(),
            "the model @{name} declares functions, which a model being linked cannot"
        );
        place_weights(&mut model).with_context(|| format!("linking @{name}"))?;
        // Nothing else a module says of itself would survive.
        if let Some(attribute) = model.attributes.first() {
            anyhow::bail!(
                "the model @{name} has the attribute `{}`, which linking would lose",
                attribute.name
            );
        }
        rename(&mut model, &name);
        functions.extend(model.callees);
        functions.push(model.function);
    }
    functions.append(&mut main.callees);
    main.callees = functions;

    let declared = main.externals.iter().map(|d| &d.name);
    let defined = main.callees.iter().chain([&main.function]).map(|f| &f.name);
    let mut names = HashSet::new();
    for name in declared.chain(defined) {
        ensure!(names.insert(name), "two functions are called @{name}");
    }
    Ok(main)
}

/// `(types) -> (types)`
fn signature(takes: &[&String], returns: &[&String]) -> String {
    let list = |types: &[&String]| {
        let types: Vec<&str> = types.iter().map(|t| t.as_str()).collect();
        types.join(", ")
    };
    format!("({}) -> ({})", list(takes), list(returns))
}

/// Gives each `runtime.weight` without a file of its own that of the module,
/// which then no longer names one.
fn place_weights(module: &mut Module) -> Result<()> {
    let place = module.attributes.iter().position(|a| a.name == WEIGHTS);
    let file = place.and_then(|at| module.attributes.remove(at).value);
    let mut missing = false;
    for function in functions(module) {
        each_operation(&mut function.operations, &mut |op| {
            if op.name != "runtime.weight" || op.attributes.iter().any(|a| a.name == "file") {
                return;
            }
            match &file {
                Some(file) => op.attributes.push(Attribute {
                    name: "file".into(),
                    value: Some(file.clone()),
                }),
                None => missing = true,
            }
        });
    }
    ensure!(
        !missing,
        "the module fetches weights, but names no weights file"
    );
    Ok(())
}

/// Calls the public function of `model` `name`, and its private functions
/// `name.<theirs>`, in their definitions and in the calls to them.
fn rename(model: &mut Module, name: &str) {
    let renamed: HashMap<String, String> = model
        .callees
        .iter()
        .map(|f| (format!("@{}", f.name), format!("@{name}.{}", f.name)))
        .collect();
    for function in functions(model) {
        each_operation(&mut function.operations, &mut |op| {
            if op.name != "func.call" {
                return;
            }
            for attribute in op.attributes.iter_mut().filter(|a| a.name == "callee") {
                if let Some(new) = attribute.value.as_ref().and_then(|old| renamed.get(old)) {
                    attribute.value = Some(new.clone());
                }
            }
        });
    }
    for callee in &mut model.callees {
        callee.name = format!("{name}.{}", callee.name);
    }
    model.function.name = name.to_string();
}

/// The functions of a module, to change.
pub(super) fn functions(module: &mut Module) -> impl Iterator<Item = &mut Function> {
    module.callees.iter_mut().chain([&mut module.function])
}

/// Calls `change` on every operation, those in regions included.
pub(super) fn each_operation(
    operations: &mut [Operation],
    change: &mut impl FnMut(&mut Operation),
) {
    for operation in operations {
        change(operation);
        for region in &mut operation.regions {
            each_operation(&mut region.operations, change);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Calls two models, one in a loop, and the program.
    const MAIN: &str = r#"module attributes {runtime.weights = "main.safetensors"} {
  func.func private @pick(tensor<2xf32>) -> (tensor<2xf32>)
  func.func private @talker(tensor<2xf32>) -> (tensor<2xf32>)
  func.func private @coder(tensor<2xf32>) -> (tensor<2xf32>)
  func.func @main_graph(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
    %0 = "runtime.weight"() {name = "w"} : () -> tensor<2xf32>
    %1 = "test.loop"(%0) ({
    ^bb0(%a: tensor<2xf32>):
      %2 = "func.call"(%a) {callee = @talker} : (tensor<2xf32>) -> tensor<2xf32>
      "test.yield"(%2) : (tensor<2xf32>) -> ()
    }) : (tensor<2xf32>) -> tensor<2xf32>
    %3 = "func.call"(%1) {callee = @coder} : (tensor<2xf32>) -> tensor<2xf32>
    %4 = "func.call"(%3) {callee = @pick} : (tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%4) : (tensor<2xf32>) -> ()
  }
}
"#;

    /// A model with a private function and a weight.
    fn model(file: &str) -> String {
        format!(
            r#"module attributes {{runtime.weights = "{file}"}} {{
  func.func private @wgpu_0(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> (tensor<2xf32>) attributes {{runtime.target = "wgpu"}} {{
    %0 = "runtime.add"(%arg0, %arg1) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%0) : (tensor<2xf32>) -> ()
  }}
  func.func @main_graph(%arg0: tensor<2xf32> {{runtime.name = "x"}}) -> (tensor<2xf32>) {{
    %0 = "runtime.weight"() {{name = "w"}} : () -> tensor<2xf32>
    %1 = "func.call"(%arg0, %0) {{callee = @wgpu_0}} : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%1) : (tensor<2xf32>) -> ()
  }}
}}
"#
        )
    }

    const LINKED: &str = r#"module {
  func.func private @pick(tensor<2xf32>) -> (tensor<2xf32>)
  func.func private @talker.wgpu_0(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> (tensor<2xf32>) attributes {runtime.target = "wgpu"} {
    %0 = "runtime.add"(%arg0, %arg1) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%0) : (tensor<2xf32>) -> ()
  }
  func.func private @talker(%arg0: tensor<2xf32> {runtime.name = "x"}) -> (tensor<2xf32>) {
    %0 = "runtime.weight"() {name = "w", file = "t.safetensors"} : () -> tensor<2xf32>
    %1 = "func.call"(%arg0, %0) {callee = @talker.wgpu_0} : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%1) : (tensor<2xf32>) -> ()
  }
  func.func private @coder.wgpu_0(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> (tensor<2xf32>) attributes {runtime.target = "wgpu"} {
    %0 = "runtime.add"(%arg0, %arg1) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%0) : (tensor<2xf32>) -> ()
  }
  func.func private @coder(%arg0: tensor<2xf32> {runtime.name = "x"}) -> (tensor<2xf32>) {
    %0 = "runtime.weight"() {name = "w", file = "c.safetensors"} : () -> tensor<2xf32>
    %1 = "func.call"(%arg0, %0) {callee = @coder.wgpu_0} : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%1) : (tensor<2xf32>) -> ()
  }
  func.func @main_graph(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
    %0 = "runtime.weight"() {name = "w", file = "main.safetensors"} : () -> tensor<2xf32>
    %1 = "test.loop"(%0) ({
    ^bb0(%a: tensor<2xf32>):
      %2 = "func.call"(%a) {callee = @talker} : (tensor<2xf32>) -> tensor<2xf32>
      "test.yield"(%2) : (tensor<2xf32>) -> ()
    }) : (tensor<2xf32>) -> tensor<2xf32>
    %3 = "func.call"(%1) {callee = @coder} : (tensor<2xf32>) -> tensor<2xf32>
    %4 = "func.call"(%3) {callee = @pick} : (tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%4) : (tensor<2xf32>) -> ()
  }
}
"#;

    fn parse(text: &str) -> Module {
        Module::parse(text).unwrap()
    }

    fn linked(main: &str, models: &[(&str, &str)]) -> Result<Module> {
        let models = models
            .iter()
            .map(|(name, text)| (name.to_string(), parse(text)))
            .collect();
        link(parse(main), models)
    }

    #[test]
    fn defines_what_the_main_module_declares() {
        let (talker, coder) = (model("t.safetensors"), model("c.safetensors"));
        let result = linked(MAIN, &[("talker", &talker), ("coder", &coder)]).unwrap();
        assert_eq!(result.to_string(), LINKED);
        assert_eq!(parse(&result.to_string()), result);

        // Linking nothing only moves the weights file to the operations.
        let alone = linked(MAIN, &[]).unwrap();
        assert_eq!(alone.externals.len(), 3);
        assert!(alone.attributes.is_empty());
    }

    #[test]
    fn refuses_what_does_not_fit() {
        let talker = model("t.safetensors");
        let other_types = talker.replace("tensor<2xf32>", "tensor<3xf32>");
        let calling = talker.replacen(
            "  func.func private",
            "  func.func private @pick(tensor<2xf32>) -> (tensor<2xf32>)\n  func.func private",
            1,
        );
        let nameless = talker.replace(" attributes {runtime.weights = \"t.safetensors\"}", "");
        let more = talker.replace(
            "{runtime.weights",
            "{runtime.other = 1 : i64, runtime.weights",
        );
        for (name, text, reason) in [
            ("speaker", &talker, "declares no @speaker"),
            ("talker", &other_types, "other types"),
            ("talker", &calling, "declares functions"),
            ("talker", &nameless, "names no weights file"),
            ("talker", &more, "`runtime.other`"),
        ] {
            let error = format!("{:#}", linked(MAIN, &[(name, text)]).unwrap_err());
            assert!(error.contains(reason), "{reason}: {error}");
        }
        // Both ways the types are spelled are shown.
        let error = linked(MAIN, &[("talker", &other_types)]).unwrap_err();
        let error = error.to_string();
        for line in [
            "it is     (tensor<3xf32>) -> (tensor<3xf32>)",
            "declared  (tensor<2xf32>) -> (tensor<2xf32>)",
        ] {
            assert!(error.contains(line), "{error}");
        }
        // The same model twice, and a function already called as one of its.
        let twice = linked(MAIN, &[("talker", &talker), ("talker", &talker)]);
        assert!(twice.unwrap_err().to_string().contains("declares no"));
        let taken = MAIN.replace("@pick", "@talker.wgpu_0");
        let error = linked(&taken, &[("talker", &talker)]).unwrap_err();
        assert!(error.to_string().contains("two functions are called"));
    }
}
