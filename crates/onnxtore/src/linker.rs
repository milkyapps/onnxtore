//! Links LLVM IR (`.ll` files) with the runtime's bitcode into executables, using
//! the LLVM that is part of onnxtore. Every symbol is resolved between them:
//! nothing is added. The [system's linker](system) turns the resulting object file
//! into the program.

mod system;

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, anyhow, ensure};
use inkwell::OptimizationLevel;
use inkwell::context::Context;
use inkwell::memory_buffer::MemoryBuffer;
use inkwell::module::Module;
use inkwell::passes::PassBuilderOptions;
use inkwell::targets::{
    CodeModel, FileType, InitializationConfig, RelocMode, Target, TargetMachine, TargetTriple,
};

use system::{Linker, Platform};

/// How the file that starts a program ends.
const ENTRY: &str = ".main.ll";

/// Writes `program` from the runtime and the IR `files`, each optimized first.
/// The object file stays beside the first of `files`, among the other
/// intermediate files. `cc` names the system linker to use instead of searching
/// for one.
///
/// `report` is told each step as it starts, with the fraction done. Returns what
/// the system's linker said.
pub fn link(
    files: &[PathBuf],
    runtime: &Path,
    cc: Option<&str>,
    program: &Path,
    report: &dyn Fn(f64, &str),
) -> Result<String> {
    report(0.0, "Loading runtime");
    Target::initialize_native(&InitializationConfig::default()).map_err(|e| anyhow!(e))?;
    // A context per program, so one's types and names never affect the next.
    let context = Context::create();
    let merged = Module::parse_bitcode_from_path(runtime, &context)
        .map_err(|e| anyhow!("{}: {e}", runtime.display()))?;
    let triple = merged.get_triple();
    let machine = machine(&triple)?;
    // Optimizing takes its share of the work by size.
    let sizes: Vec<u64> = files
        .iter()
        .map(|f| fs::metadata(f).map_or(0, |m| m.len()))
        .collect();
    let total = sizes.iter().sum::<u64>().max(1);
    let mut optimized = 0;
    for (file, size) in files.iter().zip(&sizes) {
        report(0.05 + 0.45 * optimized as f64 / total as f64, "Optimizing");
        optimized += size;
        let describe = |e: String| anyhow!("{}: {e}", file.display());
        let buffer = MemoryBuffer::create_from_file(file).map_err(|e| describe(e.to_string()))?;
        let module = context
            .create_module_from_ir(buffer)
            .map_err(|e| describe(e.to_string()))?;
        // The generated IR names no target; it takes the runtime's.
        module.set_triple(&triple);
        module.set_data_layout(&merged.get_data_layout());
        // Each on its own: the runtime it joins is already optimized.
        optimize(&module, &machine).map_err(|e| describe(format!("{e:#}")))?;
        merged
            .link_in_module(module)
            .map_err(|e| describe(e.to_string()))?;
    }
    report(0.5, "Generating code");
    merged.verify().map_err(|e| anyhow!(e.to_string()))?;

    let platform = Platform::of(&triple.as_str().to_string_lossy());
    let linker = Linker::find(platform, cc)?;
    // Linkers recognize an object file by its extension.
    let mut object = program
        .file_name()
        .context("the program needs a name")?
        .to_os_string();
    object.push(".o");
    let directory = files.first().and_then(|f| f.parent());
    let object = directory.unwrap_or(Path::new(".")).join(object);
    machine
        .write_to_file(&merged, FileType::Object, &object)
        .map_err(|e| anyhow!(e.to_string()))?;

    if let Some(parent) = program.parent() {
        fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    report(0.95, "Linking");
    let said = run(&linker, platform, &object, program)?;
    report(1.0, "Linking");
    Ok(said)
}

/// Has `linker` make `program` of `object`. Returns what it said.
fn run(linker: &Linker, platform: Platform, object: &Path, program: &Path) -> Result<String> {
    let name = linker.program.display();
    // Captured, so as not to write over the progress.
    let output = linker
        .command(platform, object, program)
        .output()
        .with_context(|| format!("running {name}"))?;
    let said = [output.stdout, output.stderr].concat();
    let said = String::from_utf8_lossy(&said).trim_end().to_string();
    let status = output.status;
    ensure!(status.success(), "{name} failed ({status})\n{said}");
    Ok(said)
}

/// Links a program that does nothing, in `folder`, as [`link`] links a model's:
/// with the same linker and the same libraries. Returns the linker.
pub fn probe(folder: &Path) -> Result<PathBuf> {
    Target::initialize_native(&InitializationConfig::default()).map_err(|e| anyhow!(e))?;
    let triple = TargetMachine::get_default_triple();
    let platform = Platform::of(&triple.as_str().to_string_lossy());
    let linker = Linker::find(platform, None)?;
    let context = Context::create();
    let ir = "define i32 @main() {\n  ret i32 0\n}\n";
    let buffer = MemoryBuffer::create_from_memory_range_copy(ir.as_bytes(), "probe");
    let module = context
        .create_module_from_ir(buffer)
        .map_err(|e| anyhow!(e.to_string()))?;
    module.set_triple(&triple);
    let object = folder.join("probe.o");
    machine(&triple)?
        .write_to_file(&module, FileType::Object, &object)
        .map_err(|e| anyhow!(e.to_string()))?;
    let program = folder.join(format!("probe{}", std::env::consts::EXE_SUFFIX));
    run(&linker, platform, &object, &program)?;
    Ok(linker.program)
}

/// The code generator for `triple`, at LLVM's highest level.
fn machine(triple: &TargetTriple) -> Result<TargetMachine> {
    let target = Target::from_triple(triple).map_err(|e| anyhow!(e.to_string()))?;
    target
        .create_target_machine(
            triple,
            "generic",
            "",
            OptimizationLevel::Aggressive,
            RelocMode::PIC,
            CodeModel::Default,
        )
        .context("LLVM cannot generate code for this target")
}

/// Runs LLVM's whole `O3` pipeline over a module.
fn optimize(module: &Module, machine: &TargetMachine) -> Result<()> {
    module
        .run_passes("default<O3>", machine, PassBuilderOptions::create())
        .map_err(|e| anyhow!("optimizing: {e}"))
}

/// Collects `path` if it is a file, or every `.ll` file below it which has its
/// own `.main.ll` beside it, as each model compiled by itself does.
pub fn find_models(path: &Path, found: &mut Vec<PathBuf>) -> Result<()> {
    if path.is_file() {
        found.push(path.to_path_buf());
        return Ok(());
    }
    let entries = path
        .read_dir()
        .with_context(|| format!("reading {}", path.display()))?;
    for entry in entries {
        let entry = entry?;
        let child = entry.path();
        if entry.file_type()?.is_dir() {
            find_models(&child, found)?;
        } else if child.extension().is_some_and(|e| e == "ll")
            && !child.to_string_lossy().ends_with(ENTRY)
            && child.with_extension("main.ll").is_file()
        {
            found.push(child);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optimizes_a_module() {
        Target::initialize_native(&InitializationConfig::default()).unwrap();
        let machine = machine(&TargetMachine::get_default_triple()).unwrap();
        let context = Context::create();
        let ir = "define i32 @f() {\n  %slot = alloca i32\n  store i32 2, ptr %slot\n  \
                  %a = load i32, ptr %slot\n  %b = mul i32 %a, 21\n  ret i32 %b\n}\n";
        let buffer = MemoryBuffer::create_from_memory_range_copy(ir.as_bytes(), "t");
        let module = context.create_module_from_ir(buffer).unwrap();
        optimize(&module, &machine).unwrap();
        let text = module.print_to_string().to_string();
        assert!(text.contains("ret i32 42"), "{text}");
        assert!(!text.contains("alloca"), "{text}");
    }

    #[test]
    fn links_a_test_program() {
        let folder = std::env::temp_dir().join(format!("onnxtore-probe-{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        probe(&folder).unwrap();
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn finds_models_but_not_their_entry_files() {
        let root = std::env::temp_dir().join(format!("onnxtore-link-{}", std::process::id()));
        fs::create_dir_all(root.join("m")).unwrap();
        // `m.b` is linked into a program, not one of its own.
        for file in ["m.a.ll", "m.a.main.ll", "m.a.o", "m.b.ll"] {
            fs::write(root.join("m").join(file), "").unwrap();
        }
        let mut found = Vec::new();
        find_models(&root, &mut found).unwrap();
        assert_eq!(found, [root.join("m/m.a.ll")]);
        fs::remove_dir_all(root).unwrap();
    }
}
