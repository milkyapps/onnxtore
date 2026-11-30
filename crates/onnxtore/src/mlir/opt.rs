//! Optimization of the `runtime` dialect: passes that rewrite a module, run one
//! after another between the lowering to `runtime` and the one to LLVM IR.
//!
//! ```text
//! <name>.runtime.mlir ─► pass ─► pass ─► … ─► <name>.runtime.opt.mlir
//! ```
//!
//! [`OptManager`] runs them, and leaves in a folder how the module went through:
//!
//! ```text
//! 00000.mlir    the module as it came in
//! 00001.diff    what the first pass changed, how long it took, what it printed
//! 00002.diff    the same of the second
//! 00003.mlir    the module as it went out
//! ```
//!
//! To add a pass, implement [`Pass`] in a module of its own and list it in
//! [`OptManager::default`].

mod context;
mod identity;
mod infer;
mod inline;
mod outline;
mod simplify;

use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use similar::{ChangeTag, TextDiff};

use crate::mlir;
use crate::mlir::ast::Module;
pub use context::OptContext;

/// How long to look for the smallest diff before settling for a larger one.
const DIFF_TIME: Duration = Duration::from_secs(5);

/// A rewrite of a `runtime` module.
pub trait Pass {
    /// What the pass is called in diffs and errors.
    fn name(&self) -> &'static str;

    /// Rewrites the module in place. It must stay a valid module of the dialect,
    /// with the same inputs and outputs.
    ///
    /// Returns whether it modified the module. What it prints to `context` is
    /// kept in its `.diff` file.
    fn run(&self, module: &mut Module, context: &mut OptContext) -> Result<bool>;
}

/// The passes to run, in order.
pub struct OptManager {
    passes: Vec<Box<dyn Pass>>,
    /// Whether the passes should print debug information.
    debug: bool,
}

impl Default for OptManager {
    /// The pipeline every model goes through.
    fn default() -> Self {
        Self::new(vec![
            Box::new(identity::Identity),
            // First, so that the passes after it see across what were calls.
            Box::new(inline::Inline),
            Box::new(infer::Infer),
            // After `infer`, which makes the constants and types it looks at.
            Box::new(simplify::Simplify),
            // Last: it moves operations into functions, and `infer`, taking
            // each function by itself, would learn less afterwards.
            Box::new(outline::Outline),
        ])
    }
}

/// `<name>.runtime.opt.mlir`, given `<name>.runtime.mlir`.
pub fn output_path(input: &Path) -> PathBuf {
    input.with_extension("opt.mlir")
}

/// The file number `number` of a dump.
fn numbered(folder: &Path, number: usize, extension: &str) -> PathBuf {
    folder.join(format!("{number:05}.{extension}"))
}

fn save(path: &Path, text: &str) -> Result<()> {
    fs::write(path, text).with_context(|| format!("writing {}", path.display()))
}

impl OptManager {
    pub fn new(passes: Vec<Box<dyn Pass>>) -> Self {
        Self {
            passes,
            debug: false,
        }
    }

    /// Whether to ask the passes for debug information.
    pub fn debug(mut self, debug: bool) -> Self {
        self.debug = debug;
        self
    }

    /// Runs the passes on the module at `input`, writes the result next to it
    /// and returns where. `dump` is emptied, then given the module as it came in,
    /// a diff for each pass and the module as it went out. `report` is told the
    /// fraction done.
    ///
    /// A pass that fails leaves the dump as far as it got, with a `.diff` of its
    /// own if it printed anything.
    pub fn run(&self, input: &Path, dump: &Path, report: &dyn Fn(f64)) -> Result<PathBuf> {
        let mut text =
            fs::read_to_string(input).with_context(|| format!("reading {}", input.display()))?;
        match fs::remove_dir_all(dump) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => {
                return Err(error).with_context(|| format!("emptying {}", dump.display()));
            }
            _ => {}
        }
        fs::create_dir_all(dump).with_context(|| format!("creating {}", dump.display()))?;
        save(&numbered(dump, 0, "mlir"), &text)?;
        let mut module =
            Module::parse(&text).with_context(|| format!("parsing {}", input.display()))?;
        module
            .check_names()
            .with_context(|| format!("reading {}", input.display()))?;

        let count = self.passes.len();
        for (index, pass) in self.passes.iter().enumerate() {
            report(index as f64 / count as f64);
            let number = index + 1;
            let operations_before = operations(&module);
            let mut context = OptContext::new(self.debug);
            let started = Instant::now();
            let result = pass.run(&mut module, &mut context);
            let took = started.elapsed();
            let file = numbered(dump, number, "diff");
            let modified = match result {
                Ok(modified) => modified,
                Err(error) => {
                    // What it printed may say why.
                    if !context.output().is_empty() {
                        let mut failed = format!("# pass: {}\n# failed: {error:#}\n", pass.name());
                        debug_section(&mut failed, context.output());
                        save(&file, &failed)?;
                    }
                    return Err(error.context(format!("pass {}", pass.name())));
                }
            };
            let rewritten = module.to_string();
            let diff = describe(
                pass.name(),
                [number, count],
                took,
                modified,
                [operations_before, operations(&module)],
                context.output(),
                [&text, &rewritten],
            );
            save(&file, &diff)?;
            text = rewritten;
        }

        save(&numbered(dump, count + 1, "mlir"), &text)?;
        let output = output_path(input);
        mlir::generate(&output, |out| Ok(out.write_all(text.as_bytes())?))?;
        report(1.0);
        Ok(output)
    }
}

/// How many operations of the dialect a module has.
fn operations(module: &Module) -> usize {
    let operations = module.functions().flat_map(|f| &f.operations);
    operations
        .flat_map(|op| op.nested())
        .filter(|op| op.name.starts_with("runtime."))
        .count()
}

/// Adds what a pass printed, if anything, under a heading of its own.
fn debug_section(text: &mut String, printed: &str) {
    if printed.is_empty() {
        return;
    }
    text.push_str("debug ------\n");
    text.push_str(printed);
    if !printed.ends_with('\n') {
        text.push('\n');
    }
}

/// The `.diff` file of a pass: what it was and did, as comments, what it printed,
/// and a unified diff.
fn describe(
    name: &str,
    [number, count]: [usize; 2],
    took: Duration,
    modified: bool,
    [operations_before, operations_after]: [usize; 2],
    printed: &str,
    [before, after]: [&str; 2],
) -> String {
    let diff = TextDiff::configure()
        .timeout(DIFF_TIME)
        .diff_lines(before, after);
    let (mut added, mut removed) = (0, 0);
    // Comparing equal modules line by line would be wasted work.
    if before != after {
        for change in diff.iter_all_changes() {
            match change.tag() {
                ChangeTag::Insert => added += 1,
                ChangeTag::Delete => removed += 1,
                ChangeTag::Equal => {}
            }
        }
    }
    let mut text = String::new();
    // Writing to a string does not fail.
    let _ = write!(
        text,
        "# pass: {name}\n\
         # number: {number} of {count}\n\
         # took: {:.3} ms\n\
         # modified: {modified}\n\
         # lines: {} -> {} (+{added} -{removed})\n\
         # operations: {} -> {}\n\
         # bytes: {} -> {}\n",
        took.as_secs_f64() * 1000.0,
        before.lines().count(),
        after.lines().count(),
        operations_before,
        operations_after,
        before.len(),
        after.len(),
    );
    if !modified && before != after {
        text += "# warning: the pass says it modified nothing, but the module differs\n";
    }
    debug_section(&mut text, printed);
    if before != after {
        let _ = write!(
            text,
            "{}",
            diff.unified_diff()
                .context_radius(3)
                .header(&format!("before {name}"), &format!("after {name}"))
        );
    }
    text
}

#[cfg(test)]
mod tests;
