//! Optimization of the `runtime` dialect: passes that rewrite a module, between
//! the lowering to `runtime` and the one to LLVM IR.
//!
//! ```text
//!                      ┌──────── until nothing changes ────────┐
//! <name>.runtime.mlir ─┴► pass ─► pass ─► … ─────────────────────┴► pass ─► <name>.runtime.opt.mlir
//! ```
//!
//! Most passes repeat: what one of them does may give another more to do, so
//! they run in turn, round after round, until a whole round leaves the module as
//! it was, or for [`ROUNDS`] rounds. A pass that places what there is, rather
//! than making less of it, runs once, after them.
//!
//! [`OptManager`] runs them, and leaves in a folder how the module went through,
//! numbering what each run of a pass did in order:
//!
//! ```text
//! 00000.mlir    the module as it came in
//! 00001.diff    what the first pass changed, how long it took, what it printed
//! 00002.diff    the same of the second, and so on, over all the rounds
//! 00009.mlir    the module as it went out, numbered after the last diff
//! ```
//!
//! To add a pass, implement [`Pass`] in a module of its own and list it in
//! [`OptManager::default`].

mod context;
mod copies;
pub mod demand;
pub mod facts;
pub mod hoist;
mod identity;
pub mod infer;
mod inline;
pub mod narrow;
mod outline;
pub mod parallel;
pub mod reuse;
pub mod simplify;
mod unroll;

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

/// The most rounds of the passes that repeat.
const ROUNDS: usize = 16;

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
    /// Run in turn, round after round, until a round changes nothing.
    repeated: Vec<Box<dyn Pass>>,
    /// Run once, after the rounds.
    last: Vec<Box<dyn Pass>>,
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
            Box::new(unroll::Unroll),
            Box::new(infer::Infer),
            // After `infer`, which makes the constants and types it looks at.
            Box::new(simplify::Simplify),
            // After it too, which makes the constants naming what is read.
            Box::new(narrow::Narrow),
            // Of what is left, which `narrow` then computes no more than once.
            Box::new(reuse::Reuse),
        ])
        // Once the module has settled: they move operations into functions of
        // their own, and what the others could still have made of them there,
        // they no longer can. First what is computed once.
        .then(Box::new(hoist::Hoist))
        // Of the module as it is then, which it leaves as it is.
        .then(Box::new(demand::analysis::Report))
        .then(Box::new(parallel::Report))
        .then(Box::new(outline::Outline))
        // Last, so that it marks the operations moved there too, which run on
        // the CPU should the GPU decline them.
        .then(Box::new(parallel::Mark))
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
    /// Repeats `passes` until they change nothing.
    pub fn new(passes: Vec<Box<dyn Pass>>) -> Self {
        Self {
            repeated: passes,
            last: Vec::new(),
            debug: false,
        }
    }

    /// Leaves out the repeating pass called `name`, to test the others on what
    /// it would have taken apart.
    #[cfg(test)]
    pub fn without(mut self, name: &str) -> Self {
        self.repeated.retain(|pass| pass.name() != name);
        self
    }

    /// Runs `pass` once after the rounds, and after those given before.
    pub fn then(mut self, pass: Box<dyn Pass>) -> Self {
        self.last.push(pass);
        self
    }

    /// Whether to ask the passes for debug information.
    pub fn debug(mut self, debug: bool) -> Self {
        self.debug = debug;
        self
    }

    /// Runs the passes on the module at `input`, writes the result next to it
    /// and returns where. `dump` is emptied, then given the module as it came in,
    /// a diff for each run of a pass and the module as it went out. `report` is
    /// told the fraction done.
    ///
    /// A pass that fails leaves the dump as far as it got, with a `.diff` of its
    /// own if it printed anything.
    pub fn run(&self, input: &Path, dump: &Path, report: &dyn Fn(f64)) -> Result<PathBuf> {
        let text =
            fs::read_to_string(input).with_context(|| format!("reading {}", input.display()))?;
        match fs::remove_dir_all(dump) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => {
                return Err(error).with_context(|| format!("emptying {}", dump.display()));
            }
            _ => {}
        }
        fs::create_dir_all(dump).with_context(|| format!("creating {}", dump.display()))?;
        save(&numbered(dump, 0, "mlir"), &text)?;
        let module =
            Module::parse(&text).with_context(|| format!("parsing {}", input.display()))?;
        module
            .check_names()
            .with_context(|| format!("reading {}", input.display()))?;

        // Most modules settle in two rounds, which the progress counts on.
        let expected = (2 * self.repeated.len() + self.last.len()).max(1);
        let mut course = Course {
            module,
            text,
            dump,
            number: 0,
            diff: String::new(),
            debug: self.debug,
        };
        let progress = |done: usize| report(done.min(expected - 1) as f64 / expected as f64);

        let mut settled = self.repeated.is_empty();
        for round in 1..=ROUNDS {
            if settled {
                break;
            }
            // By what the module says, not what the passes say they did.
            let before = course.text.clone();
            for pass in &self.repeated {
                progress(course.number);
                course.apply(pass.as_ref(), &round.to_string())?;
            }
            settled = course.text == before;
        }
        if !settled {
            let warning = format!("# warning: {ROUNDS} rounds did not settle the module\n");
            let last = numbered(dump, course.number, "diff");
            save(&last, &(course.diff.clone() + &warning))?;
        }
        for pass in &self.last {
            progress(course.number);
            course.apply(pass.as_ref(), "once, after the others")?;
        }

        save(&numbered(dump, course.number + 1, "mlir"), &course.text)?;
        let output = output_path(input);
        mlir::generate(&output, |out| Ok(out.write_all(course.text.as_bytes())?))?;
        report(1.0);
        Ok(output)
    }
}

/// A module on its way through the passes.
struct Course<'a> {
    module: Module,
    /// The module as text, after the last pass.
    text: String,
    dump: &'a Path,
    /// How many runs of a pass there were.
    number: usize,
    /// The diff of the last one.
    diff: String,
    debug: bool,
}

impl Course<'_> {
    /// Runs `pass`, in `round`, and writes its diff.
    fn apply(&mut self, pass: &dyn Pass, round: &str) -> Result<()> {
        self.number += 1;
        let operations_before = operations(&self.module);
        let mut context = OptContext::new(self.debug);
        let started = Instant::now();
        let result = pass.run(&mut self.module, &mut context);
        let took = started.elapsed();
        let file = numbered(self.dump, self.number, "diff");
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
        let rewritten = self.module.to_string();
        self.diff = describe(
            pass.name(),
            self.number,
            round,
            took,
            modified,
            [operations_before, operations(&self.module)],
            context.output(),
            [&self.text, &rewritten],
        );
        save(&file, &self.diff)?;
        self.text = rewritten;
        Ok(())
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
#[allow(clippy::too_many_arguments)]
fn describe(
    name: &str,
    number: usize,
    round: &str,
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
         # number: {number}\n\
         # round: {round}\n\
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
