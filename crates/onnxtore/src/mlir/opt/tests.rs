use anyhow::bail;

use super::*;

const MODULE: &str = r#"module {
  func.func @main_graph(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
    %0 = "runtime.neg"(%arg0) : (tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%0) : (tensor<2xf32>) -> ()
  }
}
"#;

/// Turns every `neg` into `relu`.
struct Relu;

impl Pass for Relu {
    fn name(&self) -> &'static str {
        "relu"
    }

    fn run(&self, module: &mut Module, _: &mut OptContext) -> Result<bool> {
        let mut modified = false;
        for operation in &mut module.function.operations {
            if operation.name == "runtime.neg" {
                operation.name = "runtime.relu".into();
                modified = true;
            }
        }
        Ok(modified)
    }
}

struct Broken;

impl Pass for Broken {
    fn name(&self) -> &'static str {
        "broken"
    }

    fn run(&self, _: &mut Module, _: &mut OptContext) -> Result<bool> {
        bail!("no")
    }
}

/// Changes the module and says it did not.
struct Silent;

impl Pass for Silent {
    fn name(&self) -> &'static str {
        "silent"
    }

    fn run(&self, module: &mut Module, context: &mut OptContext) -> Result<bool> {
        Relu.run(module, context)?;
        Ok(false)
    }
}

/// A fresh folder holding the module.
fn setup(test: &str) -> (PathBuf, PathBuf) {
    let root = std::env::temp_dir().join(format!("onnxtore-opt-{test}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    let input = root.join("m.v2.runtime.mlir");
    fs::write(&input, MODULE).unwrap();
    (root, input)
}

fn files(folder: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(folder)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

#[test]
fn the_default_pipeline_keeps_the_module() {
    let (root, input) = setup("default");
    let dump = root.join("opt");
    let output = OptManager::default().run(&input, &dump, &|_| ()).unwrap();
    assert_eq!(output, root.join("m.v2.runtime.opt.mlir"));
    assert_eq!(fs::read_to_string(output).unwrap(), MODULE);
    assert_eq!(
        files(&dump),
        [
            "00000.mlir",
            "00001.diff",
            "00002.diff",
            "00003.diff",
            "00004.diff",
            "00005.diff",
            "00006.diff",
            "00007.diff",
            "00008.diff",
            "00009.diff",
            "00010.diff",
            "00011.diff",
            "00012.diff",
            "00013.mlir"
        ]
    );
    // Nothing to change: one round, then the pass that runs once.
    for (file, name, number, round) in [
        ("00001.diff", "identity", 1, "1"),
        ("00002.diff", "inline", 2, "1"),
        ("00003.diff", "unroll", 3, "1"),
        ("00004.diff", "infer", 4, "1"),
        ("00005.diff", "simplify", 5, "1"),
        ("00006.diff", "narrow", 6, "1"),
        ("00007.diff", "reuse", 7, "1"),
        ("00008.diff", "hoist", 8, "once, after the others"),
        ("00009.diff", "demand", 9, "once, after the others"),
        ("00010.diff", "parallel", 10, "once, after the others"),
        ("00011.diff", "outline", 11, "once, after the others"),
        ("00012.diff", "split", 12, "once, after the others"),
    ] {
        let diff = fs::read_to_string(dump.join(file)).unwrap();
        for line in [
            &format!("# pass: {name}\n"),
            &format!("# number: {number}\n# round: {round}\n"),
            "# took: ",
            "# modified: false\n",
            "# lines: 6 -> 6 (+0 -0)\n",
            "# operations: 1 -> 1\n",
        ] {
            assert!(diff.contains(line), "missing {line:?} in:\n{diff}");
        }
        assert!(!diff.contains("@@"), "{diff}");
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn the_default_pipeline_keeps_every_call_to_the_host() {
    // `infer` knows more of `%0` than the declarations say, and nothing reads
    // what the first call returns.
    let text = r#"module {
  func.func private @pick(tensor<?xf32>) -> (tensor<?xi64>)
  func.func private @note(tensor<?xf32>) -> ()
  func.func @main_graph(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
    %0 = "runtime.neg"(%arg0) : (tensor<2xf32>) -> tensor<?xf32>
    %1 = "func.call"(%0) {callee = @pick} : (tensor<?xf32>) -> tensor<?xi64>
    "func.call"(%0) {callee = @note} : (tensor<?xf32>) -> ()
    "func.return"(%arg0) : (tensor<2xf32>) -> ()
  }
}
"#;
    let (root, input) = setup("host");
    fs::write(&input, text).unwrap();
    let output = OptManager::default()
        .run(&input, &root.join("opt"), &|_| ())
        .unwrap();
    assert_eq!(fs::read_to_string(&output).unwrap(), text);
    // The types still match the declarations, as the lowering requires.
    mlir::lowerings::runtime2llvm::lower(&output, false, &|_| ()).unwrap();
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn the_default_pipeline_looks_into_regions() {
    // Only the region reads `%0` and `%1`: a cast to rename away there, and a
    // product to move before the loop, with the call it becomes.
    let text = r#"module {
  func.func @main_graph(%arg0: tensor<2x2xf32>) -> (tensor<2x2xf32>) {
    %0 = "runtime.cast"(%arg0) {dtype = f32} : (tensor<2x2xf32>) -> tensor<2x2xf32>
    %1 = "runtime.matmul"(%arg0, %arg0) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %2 = "test.loop"(%arg0) ({
    ^bb0(%a: tensor<2x2xf32>):
      %3 = "runtime.add"(%a, %0) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
      "test.yield"(%3, %1) : (tensor<2x2xf32>, tensor<2x2xf32>) -> ()
    }) : (tensor<2x2xf32>) -> tensor<2x2xf32>
    "func.return"(%2) : (tensor<2x2xf32>) -> ()
  }
}
"#;
    let (root, input) = setup("regions");
    fs::write(&input, text).unwrap();
    let dump = root.join("opt");
    let output = OptManager::default().run(&input, &dump, &|_| ()).unwrap();
    let expected = r#"module {
  func.func private @wgpu_0(%arg0: tensor<2x2xf32>) -> (tensor<2x2xf32>) attributes {runtime.target = "wgpu"} {
    %0 = "runtime.matmul"(%arg0, %arg0) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    "func.return"(%0) : (tensor<2x2xf32>) -> ()
  }
  func.func @main_graph(%arg0: tensor<2x2xf32>) -> (tensor<2x2xf32>) {
    %1 = "func.call"(%arg0) {callee = @wgpu_0} : (tensor<2x2xf32>) -> tensor<2x2xf32>
    %2 = "test.loop"(%arg0) ({
    ^bb0(%a: tensor<2x2xf32>):
      %3 = "runtime.add"(%a, %arg0) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
      "test.yield"(%3, %1) : (tensor<2x2xf32>, tensor<2x2xf32>) -> ()
    }) : (tensor<2x2xf32>) -> tensor<2x2xf32>
    "func.return"(%2) : (tensor<2x2xf32>) -> ()
  }
}
"#;
    assert_eq!(fs::read_to_string(&output).unwrap(), expected);
    // Only a loop can be lowered.
    let error = mlir::lowerings::runtime2llvm::lower(&output, false, &|_| ()).unwrap_err();
    let error = format!("{error:#}");
    assert!(error.contains("only scf.for can be lowered"), "{error}");

    // The passes count on a name standing for one value.
    fs::write(&input, text.replace("%3", "%1")).unwrap();
    let error = OptManager::default()
        .run(&input, &dump, &|_| ())
        .unwrap_err();
    let error = format!("{error:#}");
    assert!(error.contains("%1 is defined twice"), "{error}");
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn each_pass_gets_the_result_of_the_one_before_and_a_diff() {
    let (root, input) = setup("chain");
    let dump = root.join("opt");
    // Left from before, and to be removed.
    fs::create_dir_all(&dump).unwrap();
    fs::write(dump.join("00009.diff"), "").unwrap();
    let manager = OptManager::new(vec![Box::new(Relu), Box::new(identity::Identity)]);
    let output = manager.run(&input, &dump, &|_| ()).unwrap();
    // A round that changes the module, and one that finds nothing left.
    assert_eq!(
        files(&dump),
        [
            "00000.mlir",
            "00001.diff",
            "00002.diff",
            "00003.diff",
            "00004.diff",
            "00005.mlir"
        ]
    );
    let read = |name: &str| fs::read_to_string(dump.join(name)).unwrap();
    assert_eq!(read("00000.mlir"), MODULE);
    let diff = read("00001.diff");
    for line in [
        "# modified: true\n",
        "# lines: 6 -> 6 (+1 -1)\n",
        "--- before relu\n+++ after relu\n",
        "\n-    %0 = \"runtime.neg\"",
        "\n+    %0 = \"runtime.relu\"",
    ] {
        assert!(diff.contains(line), "missing {line:?} in:\n{diff}");
    }
    assert!(!diff.contains("# warning"), "{diff}");
    assert!(read("00002.diff").contains("# modified: false\n"));
    let again = read("00003.diff");
    assert!(
        again.contains("# pass: relu\n# number: 3\n# round: 2\n# took: "),
        "{again}"
    );
    assert!(again.contains("# modified: false\n"), "{again}");
    let result = read("00005.mlir");
    assert!(result.contains("runtime.relu"));
    assert_eq!(fs::read_to_string(output).unwrap(), result);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_change_a_pass_does_not_admit_to_is_pointed_out() {
    let (root, input) = setup("silent");
    let dump = root.join("opt");
    let manager = OptManager::new(vec![Box::new(Silent)]);
    manager.run(&input, &dump, &|_| ()).unwrap();
    let diff = fs::read_to_string(dump.join("00001.diff")).unwrap();
    for line in [
        "# modified: false\n",
        "# warning: ",
        "\n+    %0 = \"runtime.relu\"",
    ] {
        assert!(diff.contains(line), "missing {line:?} in:\n{diff}");
    }
    fs::remove_dir_all(root).unwrap();
}

/// Turns every `neg` into `relu`, and every `relu` into `neg`.
struct Flip;

impl Pass for Flip {
    fn name(&self) -> &'static str {
        "flip"
    }

    fn run(&self, module: &mut Module, _: &mut OptContext) -> Result<bool> {
        for operation in &mut module.function.operations {
            match operation.name.as_str() {
                "runtime.neg" => operation.name = "runtime.relu".into(),
                "runtime.relu" => operation.name = "runtime.neg".into(),
                _ => {}
            }
        }
        Ok(true)
    }
}

#[test]
fn the_rounds_end_even_if_the_module_never_settles() {
    let (root, input) = setup("unsettled");
    let dump = root.join("opt");
    let manager = OptManager::new(vec![Box::new(Flip)]).then(Box::new(Relu));
    let done = std::cell::RefCell::new(Vec::new());
    manager
        .run(&input, &dump, &|fraction| done.borrow_mut().push(fraction))
        .unwrap();
    // All the rounds, the pass that follows them, and the module either side.
    assert_eq!(files(&dump).len(), ROUNDS + 3);
    let read = |name: &str| fs::read_to_string(dump.join(name)).unwrap();
    let warning = "# warning: 16 rounds did not settle the module\n";
    assert!(read("00016.diff").ends_with(warning));
    assert!(!read("00015.diff").contains(warning));
    assert!(read("00017.diff").contains("# round: once, after the others\n"));
    assert!(read("00018.mlir").contains("runtime.relu"));
    // Progress never goes back, however long it takes.
    let done = done.into_inner();
    assert!(done.is_sorted() && done.last() == Some(&1.0), "{done:?}");
    fs::remove_dir_all(root).unwrap();
}

/// What a pass makes of a module may give an earlier one more to do, which all
/// has to happen before operations move to the GPU.
#[test]
fn the_default_pipeline_repeats_until_the_module_settles() {
    // Two squared is not folded as a power, but is as the product `simplify`
    // makes of it, in the round after.
    let text = r#"module {
  func.func @main_graph(%arg0: tensor<2x2xf32>) -> (tensor<2x2xf32>) {
    %0 = "runtime.constant"() {value = dense<"0x00000040"> : tensor<f32>} : () -> tensor<f32>
    %1 = "runtime.constant"() {value = dense<"0x00004040"> : tensor<f32>} : () -> tensor<f32>
    %2 = "runtime.powf"(%1, %0) : (tensor<f32>, tensor<f32>) -> tensor<f32>
    %3 = "runtime.mul"(%arg0, %2) : (tensor<2x2xf32>, tensor<f32>) -> tensor<2x2xf32>
    %4 = "runtime.matmul"(%3, %arg0) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    "func.return"(%4) : (tensor<2x2xf32>) -> ()
  }
}
"#;
    let (root, input) = setup("rounds");
    fs::write(&input, text).unwrap();
    let dump = root.join("opt");
    let output = OptManager::default().run(&input, &dump, &|_| ()).unwrap();
    let result = fs::read_to_string(output).unwrap();
    // Nine, computed while compiling, goes to the GPU's function as a value:
    // the square is neither left to it nor done at all.
    assert!(!result.contains("runtime.powf"), "{result}");
    assert_eq!(result.matches("\"runtime.mul\"").count(), 1, "{result}");
    assert!(
        result.contains("dense<\"0x00001041\"> : tensor<f32>"),
        "{result}"
    );
    // Round one rewrites, round two folds, round three finds nothing left.
    let read = |name: &str| fs::read_to_string(dump.join(name)).unwrap();
    assert!(read("00005.diff").contains("1 squares rewritten"));
    assert!(read("00011.diff").contains("1 operations folded"));
    assert!(read("00022.diff").contains("# round: once, after the others\n"));
    assert!(dump.join("00027.mlir").exists());
    fs::remove_dir_all(root).unwrap();
}

/// What a function declares of its values stays with it, as a model it calls is
/// inlined into it.
#[test]
fn the_default_pipeline_keeps_what_a_function_assumes() {
    let text = r#"module {
  func.func private @model(%x: tensor<2x2xf32>) -> (tensor<2x2xf32>) {
    %0 = "runtime.matmul"(%x, %x) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    "func.return"(%0) : (tensor<2x2xf32>) -> ()
  }
  func.func @main_graph(%arg0: tensor<2x2xf32>) -> (tensor<2x2xf32>) attributes {runtime.assume_finite} {
    %0 = "func.call"(%arg0) {callee = @model} : (tensor<2x2xf32>) -> tensor<2x2xf32>
    "func.return"(%0) : (tensor<2x2xf32>) -> ()
  }
}
"#;
    let (root, input) = setup("finite");
    fs::write(&input, text).unwrap();
    let dump = root.join("opt");
    let output = OptManager::default().run(&input, &dump, &|_| ()).unwrap();
    let result = fs::read_to_string(output).unwrap();
    assert!(!result.contains("@model"), "{result}");
    let declared = "-> (tensor<2x2xf32>) attributes {runtime.assume_finite} {\n";
    assert!(result.contains(declared), "{result}");
    // The report of what is needed, run once after the rounds, says so.
    let said = "@main_graph: values assumed finite\n";
    let reports = files(&dump)
        .iter()
        .filter(|name| name.ends_with(".diff"))
        .map(|name| fs::read_to_string(dump.join(name)).unwrap())
        .filter(|diff| diff.contains(said))
        .count();
    assert_eq!(reports, 1);
    fs::remove_dir_all(root).unwrap();
}

/// Prints, then fails if told to.
struct Talks {
    fails: bool,
}

impl Pass for Talks {
    fn name(&self) -> &'static str {
        "talks"
    }

    fn run(&self, _: &mut Module, context: &mut OptContext) -> Result<bool> {
        context.write("one ");
        context.writeln(2);
        if context.debug() {
            context.write("details");
        }
        if self.fails {
            bail!("gave up")
        }
        Ok(false)
    }
}

#[test]
fn what_a_pass_prints_goes_into_its_diff() {
    let (root, input) = setup("talks");
    let dump = root.join("opt");
    let run = |debug, fails| {
        let manager = OptManager::new(vec![Box::new(Talks { fails })]).debug(debug);
        let result = manager.run(&input, &dump, &|_| ());
        assert_eq!(result.is_err(), fails);
        fs::read_to_string(dump.join("00001.diff")).unwrap()
    };
    assert!(run(false, false).ends_with("\ndebug ------\none 2\n"));
    assert!(run(true, false).ends_with("\ndebug ------\none 2\ndetails\n"));
    let failed = run(false, true);
    assert_eq!(
        failed,
        "# pass: talks\n# failed: gave up\ndebug ------\none 2\n"
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_failing_pass_is_named_and_writes_no_result() {
    let (root, input) = setup("broken");
    let dump = root.join("opt");
    let manager = OptManager::new(vec![Box::new(Relu), Box::new(Broken)]);
    let error = manager.run(&input, &dump, &|_| ()).unwrap_err();
    assert_eq!(format!("{error:#}"), "pass broken: no");
    assert_eq!(files(&dump), ["00000.mlir", "00001.diff"]);
    assert!(!output_path(&input).exists());
    fs::remove_dir_all(root).unwrap();
}
