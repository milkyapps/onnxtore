mod catalog;
mod check;
mod download;
mod entry;
mod hub;
mod linker;
mod mlir;
mod onnx;
mod paths;
mod runtime;
mod ui;
mod weights;

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process;

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use glob::Pattern;
use indicatif::HumanBytes;

use catalog::{Extra, Model, Reference};
use download::{Activity, Outcome};
use hub::{Digest, Hub, RemoteFile};
use mlir::lowerings::{onnx2runtime, runtime2llvm};
use mlir::opt::OptManager;
use mlir::{ast, dialects};
use paths::Cache;
use ui::{Board, Line, Unit};

/// ONNX Compiler
#[derive(Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// List the recommended models and their slugs
    Ls,
    /// Download models into ~/.cache/onnxtore and build them
    #[command(after_help = "Examples:
  onnxtore pull qwen3-tts:0.6b:base:I4
  onnxtore pull qwen3-tts:0.6b:base:F32 --dry-run
  onnxtore pull onnx-community/Qwen3-TTS-12Hz-0.6B-Base --include 'cpu_int4/*'")]
    Pull(Pull),
    /// Run a model's program, built by `pull`; everything after MODEL goes to it
    #[command(
        disable_help_flag = true,
        after_help = "Examples:
  onnxtore run qwen3-tts:0.6b:base:I4 --help
  onnxtore run qwen3-tts:0.6b:base:I4 --ref-audio me.wav --ref-text \"What I say.\" \\
      --text \"Hello from ONNX.\" --out hello.wav
  onnxtore run qwen3-tts:0.6b:base:I4 --text \"Hello, in the default voice.\"
  onnxtore run --timings qwen3-tts:0.6b:base:I4 --text \"Where does the time go?\""
    )]
    Run(Run),
    /// Make a program of its own from each compiled model, to try it alone
    #[command(after_help = "Examples:
  onnxtore link
  onnxtore link ~/.cache/onnxtore/temp/<model>/<model>.<file>.ll")]
    Link(Link),
    /// Check that everything onnxtore needs is there, and say how to get what is not
    Check,
}

#[derive(clap::Args)]
struct Link {
    /// `.ll` files or folders to search [default: every model's temporary files]
    files: Vec<PathBuf>,

    /// The system linker or C compiler to use, by name or path [default: the
    /// first found in $PATH or the standard folders]
    #[arg(long)]
    cc: Option<String>,
}

#[derive(clap::Args)]
struct Run {
    /// Time every operation, and write an HTML report in the current folder
    #[arg(long)]
    timings: bool,

    /// Slug, repository id or unique name of a catalog model
    model: String,

    /// Passed to the model's program as they are
    #[arg(
        value_name = "ARGS",
        trailing_var_arg = true,
        allow_hyphen_values = true
    )]
    arguments: Vec<OsString>,
}

#[derive(clap::Args)]
struct Pull {
    /// Slug, repository id (owner/name) or unique name; with --list, search terms
    #[arg(value_name = "MODEL", required_unless_present = "list")]
    models: Vec<String>,

    /// List the catalog instead of downloading
    #[arg(short, long, conflicts_with_all = ["include", "dry_run", "debug_passes", "gpu"])]
    list: bool,

    /// Download files matching this glob instead of the catalog's list
    /// (repeatable; `*` also crosses `/`)
    #[arg(short, long, value_name = "GLOB")]
    include: Vec<Pattern>,

    /// Show the files and sizes without downloading
    #[arg(long)]
    dry_run: bool,

    /// Ask the optimization passes to print debug information into their diffs
    #[arg(long)]
    debug_passes: bool,

    /// Experimental: run on the GPU the matrix products and the element-wise
    /// operations around them
    #[arg(long)]
    gpu: bool,
}

fn main() -> Result<()> {
    let command = Cli::parse().command;
    if let Command::Check = command {
        return check::check();
    }
    let catalog = catalog::load()?;
    let args = match command {
        Command::Ls => return ignore_broken_pipe(ls(&catalog)),
        Command::Pull(args) => args,
        Command::Run(args) => return run(&catalog, &args),
        Command::Link(args) => return link_models(&args),
        Command::Check => unreachable!("handled above"),
    };
    if args.list {
        return ignore_broken_pipe(list(&catalog, &args.models));
    }
    // Reject typos before downloading anything.
    let chosen = args
        .models
        .iter()
        .map(|query| {
            let found = catalog::resolve(&catalog, query)?;
            // With --include any of the repository's files are chosen, so it
            // does not matter which of its models was meant.
            let model = match args.include.is_empty() || found.models.len() == 1 {
                true => found.model()?,
                false => None,
            };
            Ok((found, model))
        })
        .collect::<Result<Vec<_>>>()?;
    let hub = Hub::from_env();
    for (found, model) in chosen {
        let listed = !found.models.is_empty();
        pull(&hub, &found.repo, model, listed, &args)?;
    }
    Ok(())
}

/// Piping into `head` and the like is not an error.
fn ignore_broken_pipe(result: io::Result<()>) -> Result<()> {
    match result {
        Err(e) if e.kind() != io::ErrorKind::BrokenPipe => Err(e.into()),
        _ => Ok(()),
    }
}

fn list(catalog: &[Model], terms: &[String]) -> io::Result<()> {
    let mut out = io::stdout().lock();
    let found: Vec<&Model> = catalog.iter().filter(|m| m.matches(terms)).collect();
    let slug = |m: &Model| m.slug.clone().unwrap_or_default();
    let slug_width = found.iter().map(|m| slug(m).len()).max().unwrap_or(0);
    let repo_width = found.iter().map(|m| m.repo.len()).max().unwrap_or(0);
    for m in &found {
        writeln!(
            out,
            "{:slug_width$}  {:repo_width$}  {:10}  {:10}  {}",
            slug(m),
            m.repo,
            m.category,
            m.license.as_deref().unwrap_or("UNDECLARED"),
            m.description,
        )?;
    }
    writeln!(out, "{} model(s)", found.len())
}

/// Only the models that have a slug, grouped by category.
fn ls(catalog: &[Model]) -> io::Result<()> {
    let mut found: Vec<(&str, &Model)> = catalog
        .iter()
        .filter_map(|m| Some((m.slug.as_deref()?, m)))
        .collect();
    // Models of one category stay in the catalog's order.
    found.sort_by_key(|&(_, m)| &m.category);
    let slug_width = found.iter().map(|(s, _)| s.len()).max().unwrap_or(0);
    let repo_width = found.iter().map(|(_, m)| m.repo.len()).max().unwrap_or(0);
    let mut out = io::stdout().lock();
    for (slug, m) in found {
        writeln!(
            out,
            "{slug:slug_width$}  {:repo_width$}  {}  {}",
            m.repo,
            m.license.as_deref().unwrap_or("UNDECLARED"),
            m.description,
        )?;
    }
    Ok(())
}

fn print_files(files: &[&RemoteFile]) -> io::Result<()> {
    let mut out = io::stdout().lock();
    for f in files {
        let size = HumanBytes(f.size).to_string();
        writeln!(out, "  {size:>12}  {}", f.path)?;
    }
    Ok(())
}

/// Picks the files to download: the `wanted` list if there is one, otherwise
/// whatever matches `include`, otherwise all of them.
fn select<'a>(
    available: &'a [RemoteFile],
    wanted: Option<&[String]>,
    include: &[Pattern],
) -> Result<Vec<&'a RemoteFile>> {
    if let Some(wanted) = wanted {
        return wanted
            .iter()
            .map(|path| {
                available
                    .iter()
                    .find(|f| f.path == *path)
                    .with_context(|| format!("the repository no longer has {path}"))
            })
            .collect();
    }
    let files: Vec<&RemoteFile> = available
        .iter()
        .filter(|f| include.is_empty() || include.iter().any(|p| p.matches(&f.path)))
        .collect();
    ensure!(!files.is_empty(), "no files match --include");
    Ok(files)
}

fn pull(hub: &Hub, repo: &str, model: Option<&Model>, listed: bool, args: &Pull) -> Result<()> {
    match model {
        None if !listed => {
            eprintln!("note: {repo} is not in the catalog; check its license before use");
        }
        Some(m) if m.license.is_none() => eprintln!(
            "warning: {repo} declares no license, so you may not have the right to use it"
        ),
        Some(_) | None => {}
    }

    // `None` means no fixed list: filter by --include, or take everything.
    let wanted = match model {
        Some(m) if args.include.is_empty() => Some(m.files.as_slice()),
        _ => None,
    };

    let snapshot = hub.snapshot(repo)?;
    let files = select(&snapshot.files, wanted, &args.include)?;
    let total: u64 = files.iter().map(|f| f.size).sum();
    println!(
        "{repo}@{:.8}: {} file(s), {}",
        snapshot.commit,
        files.len(),
        HumanBytes(total)
    );

    if args.dry_run {
        return ignore_broken_pipe(print_files(&files));
    }

    let cache = Cache::find()?;
    let name = model.map_or_else(|| catalog::local_name(repo), Model::local_name);
    let root = cache.models(&name);
    // Only the catalog's own list brings the files that go with it, and is
    // complete enough to build the program.
    let complete = model.filter(|_| wanted.is_some());

    // Every line is there from the start.
    let layers = layers(&files);
    let extras = complete.map_or(&[][..], |m| &m.extra);
    let reference = complete.and_then(|m| m.reference.as_ref());
    let program = complete.and_then(|m| Some((m, m.driver.as_ref()?)));
    let names = layers
        .iter()
        .map(Layer::name)
        .chain(extras.iter().map(|e| e.repo.as_str()))
        .chain(reference.map(|_| VOICE))
        .chain(program.map(|_| name.as_str()));
    let board = Board::new(names);
    let lines: Vec<Line> = layers
        .iter()
        .map(|layer| board.line(layer.name(), layer.phases()))
        .collect();
    let extra_lines: Vec<Line> = extras.iter().map(|e| board.line(&e.repo, 1)).collect();
    let voice_line = reference.map(|_| board.line(VOICE, 1));
    let program_line = program.map(|_| board.line(&name, 1));

    for (layer, line) in layers.iter().zip(&lines) {
        download_all(line, &layer.files, |file, watch| {
            download::fetch(hub, repo, &snapshot.commit, file, &root, watch)
        })?;
    }
    for (extra, line) in extras.iter().zip(&extra_lines) {
        pull_extra(hub, &name, extra, &cache, line)?;
    }
    if let Some((reference, line)) = reference.zip(voice_line.as_ref()) {
        pull_reference(hub, &name, reference, &cache, line)?;
    }

    // The catalog's files for one model have distinct names; any other choice
    // may hold the same name in several folders.
    let folders = wanted.is_none() || !distinct(&name, &files);
    clean(&cache, &name)?;
    let options = Compile {
        debug_passes: args.debug_passes,
        gpu: args.gpu,
    };
    generate(&cache, &name, &layers, &lines, folders, options)?;
    let mut linked = None;
    if let Some(((_, driver), line)) = program.zip(program_line.as_ref()) {
        linked = Some(link(driver, &cache, &name, folders, options, line)?);
    }

    // What the linker said comes before the summary, not in the middle of it.
    if let Some((_, said)) = linked.as_ref().filter(|(_, said)| !said.is_empty()) {
        eprintln!("{said}");
    }
    println!("Models at {}", root.display());
    if layers.iter().any(|l| l.onnx.is_some()) {
        println!("Weights at {}", cache.out().display());
    }
    if let Some((program, _)) = linked {
        println!("Executable at {}", program.display());
        print_help(&program);
    }
    Ok(())
}

/// Has the program just built say how to use it. The pull has succeeded whether
/// or not it can, so failing to is only warned of.
fn print_help(program: &Path) {
    println!();
    match process::Command::new(program).arg("-h").status() {
        Ok(status) if status.success() => {}
        Ok(status) => eprintln!("warning: {} -h failed: {status}", program.display()),
        Err(error) => eprintln!("warning: cannot start {}: {error}", program.display()),
    }
}

/// What the line of the default voice is called.
const VOICE: &str = "default voice";

/// The files that make one line: a model with its external data, or any other
/// file by itself.
struct Layer<'a> {
    files: Vec<&'a RemoteFile>,
    /// The model to compile, if this is one.
    onnx: Option<&'a RemoteFile>,
}

impl<'a> Layer<'a> {
    fn name(&self) -> &'a str {
        &self.onnx.unwrap_or(self.files[0]).path
    }

    /// Downloading, and for a model compiling.
    fn phases(&self) -> u8 {
        if self.onnx.is_some() { 2 } else { 1 }
    }
}

/// Groups the files, in their order. External data is recognized by its name,
/// which begins with the model's: `m.onnx_data`, `m.onnx.data`.
fn layers<'a>(files: &[&'a RemoteFile]) -> Vec<Layer<'a>> {
    let models: Vec<&str> = files
        .iter()
        .map(|f| f.path.as_str())
        .filter(|path| path.ends_with(".onnx"))
        .collect();
    let owner = |path: &str| {
        models
            .iter()
            .copied()
            .filter(|model| path.starts_with(model))
            .max_by_key(|model| model.len())
    };
    let mut layers: Vec<Layer> = Vec::new();
    let mut of_model: HashMap<&str, usize> = HashMap::new();
    for &file in files {
        let model = owner(&file.path);
        let index = model.and_then(|m| of_model.get(m).copied());
        let index = index.unwrap_or_else(|| {
            if let Some(model) = model {
                of_model.insert(model, layers.len());
            }
            layers.push(Layer {
                files: Vec::new(),
                onnx: None,
            });
            layers.len() - 1
        });
        layers[index].files.push(file);
        if file.path.ends_with(".onnx") {
            layers[index].onnx = Some(file);
        }
    }
    layers
}

/// The download phase of a line: `files`, one after another, as one bar of their
/// bytes.
fn download_all(
    line: &Line,
    files: &[&RemoteFile],
    fetch: impl Fn(&RemoteFile, &dyn Fn(Activity)) -> Result<Outcome>,
) -> Result<()> {
    let total = files.iter().map(|f| f.size).sum();
    line.start(1, "Downloading", Unit::Bytes, total);
    let mut before = 0;
    let mut downloaded = false;
    for file in files {
        let watch = |activity| match activity {
            Activity::Downloading(position) => {
                line.status(1, "Downloading");
                line.set(before + position);
            }
            // Of a file already there, this is the progress; after receiving
            // one, the bar stays full.
            Activity::Verifying(position) => {
                line.status(1, "Verifying");
                line.reach(before + position);
            }
            Activity::Retrying(wait) => {
                line.status(1, &format!("Retrying in {}s", wait.as_secs()));
            }
        };
        match fetch(file, &watch) {
            Ok(outcome) => downloaded |= outcome == Outcome::Downloaded,
            Err(error) => {
                line.fail(1);
                return Err(error);
            }
        }
        before += file.size;
    }
    let status = if downloaded {
        "Download complete"
    } else {
        "Already downloaded"
    };
    line.complete(1, status);
    Ok(())
}

/// Throws away what was compiled for `model` before: only downloads are kept
/// between runs. The program goes too, so that a failed run leaves no old one.
fn clean(cache: &Cache, model: &str) -> Result<()> {
    let temp = cache.temp(model);
    let program = cache.program(model);
    for (path, removed) in [
        (&temp, fs::remove_dir_all(&temp)),
        (&program, fs::remove_file(&program)),
    ] {
        match removed {
            Err(e) if e.kind() != io::ErrorKind::NotFound => {
                return Err(e).with_context(|| format!("removing {}", path.display()));
            }
            _ => {}
        }
    }
    Ok(())
}

/// Whether the files' compiled names differ without their folders.
fn distinct(model: &str, files: &[&RemoteFile]) -> bool {
    let mut seen = HashSet::new();
    files
        .iter()
        .filter(|f| f.path.ends_with(".onnx"))
        .all(|f| seen.insert(paths::compiled_name(model, &f.path, false)))
}

/// Links a catalog model's program from the IR generated for it, compiling the
/// driver's own modules first. Returns the program and what the system's linker
/// said.
fn link(
    driver: &catalog::Driver,
    cache: &Cache,
    name: &str,
    folders: bool,
    options: Compile,
    line: &Line,
) -> Result<(PathBuf, String)> {
    line.start(1, "Compiling program", Unit::Time, 0);
    let linked = (|| {
        let downloading = Cell::new(false);
        let runtime = runtime::find(&runtime::of_driver(&driver.name), &|done, total| {
            if !downloading.replace(true) {
                line.start(1, "Downloading runtime", Unit::Bytes, total);
            }
            line.set(done);
        })?;
        if downloading.get() {
            line.start(1, "Compiling program", Unit::Time, 0);
        }
        let temp = cache.temp(name);
        compile_modules(driver, &temp, name, folders, options)?;
        let models: Vec<String> = driver
            .models
            .iter()
            .map(|model| paths::compiled_name(name, &format!("{model}.onnx"), folders))
            .collect();
        let main = entry::path(&temp, name);
        entry::write(&main, &entry::driver(&driver.name), &models)?;
        let mut files: Vec<PathBuf> = models
            .iter()
            .map(|model| temp.join(format!("{model}.ll")))
            .collect();
        files.push(main);
        let program = cache.program(name);
        let report = |done, step: &str| {
            line.status(1, step);
            line.fraction(done);
        };
        let said = linker::link(&files, &runtime, None, &program, &report)?;
        Ok((program, said))
    })();
    match &linked {
        Ok(_) => line.complete(1, "Program complete"),
        Err(_) => line.fail(1),
    }
    linked
}

/// Compiles each module of the driver's own into `<model>.<name>.ll`, linked
/// with the models it runs, as their `.runtime.mlir` files in `temp` have them:
/// the passes see the whole.
fn compile_modules(
    driver: &catalog::Driver,
    temp: &Path,
    name: &str,
    folders: bool,
    options: Compile,
) -> Result<()> {
    for (module, models) in &driver.link {
        let source = catalog::module(&driver.name, module)?;
        let main = ast::Module::parse(source).with_context(|| format!("{module}.mlir"))?;
        let models = models
            .iter()
            .map(|model| {
                let compiled = paths::compiled_name(name, &format!("{model}.onnx"), folders);
                let path = lowered_path(temp, &compiled);
                let text = fs::read_to_string(&path)
                    .with_context(|| format!("reading {}", path.display()))?;
                let parsed = ast::Module::parse(&text)
                    .with_context(|| format!("parsing {}", path.display()))?;
                Ok((model.clone(), parsed))
            })
            .collect::<Result<Vec<_>>>()?;
        let linked =
            mlir::link::link(main, models).with_context(|| format!("linking {module}.mlir"))?;
        let compiled = paths::compiled_name(name, &format!("{module}.mlir"), folders);
        let lowered = lowered_path(temp, &compiled);
        mlir::generate(&lowered, |out| Ok(write!(out, "{linked}")?))?;
        build(temp, &compiled, &lowered, options, &|_| (), &|_| ())
            .with_context(|| format!("compiling {module}.mlir"))?;
    }
    Ok(())
}

/// `<name>.runtime.mlir` in `temp`.
fn lowered_path(temp: &Path, name: &str) -> PathBuf {
    dialects::runtime::output_path(&dialects::onnx::output_path(
        &temp.join(format!("{name}.onnx")),
    ))
}

/// Optimizes the `runtime` module at `lowered` and writes its LLVM IR,
/// `<name>.ll`.
fn build(
    temp: &Path,
    name: &str,
    lowered: &Path,
    options: Compile,
    optimize: &dyn Fn(f64),
    emit: &dyn Fn(f64),
) -> Result<()> {
    // How each module went through the passes is kept apart.
    let dump = temp.join("opt").join(name);
    let passes = OptManager::default().debug(options.debug_passes);
    let optimized = passes.run(lowered, &dump, optimize)?;
    runtime2llvm::lower(&optimized, options.gpu, emit)
}

/// Links each model with the runtime and the `.main.ll` beside it, into a program
/// named after it in the cache's out folder.
fn link_models(args: &Link) -> Result<()> {
    let cache = Cache::find()?;
    let downloading = Cell::new(false);
    let runtime = runtime::find(runtime::GENERIC, &|_, _| {
        if !downloading.replace(true) {
            println!("downloading the runtime...");
        }
    })?;
    let temp = [cache.root().join("temp")];
    let paths = if args.files.is_empty() {
        &temp[..]
    } else {
        &args.files
    };
    let mut models = Vec::new();
    for path in paths {
        linker::find_models(path, &mut models)?;
    }
    models.sort();
    ensure!(
        !models.is_empty(),
        "no .ll files found; run `onnxtore pull` first"
    );
    let mut failed = 0;
    for (index, model) in models.iter().enumerate() {
        print!("[{}/{}] ", index + 1, models.len());
        let name = model.file_stem().unwrap_or_default().to_string_lossy();
        let program = cache.program(&name);
        let files = [model.clone(), model.with_extension("main.ll")];
        match linker::link(&files, &runtime, args.cc.as_deref(), &program, &|_, _| ()) {
            Ok(said) => {
                if !said.is_empty() {
                    eprintln!("{said}");
                }
                println!("linked: {}", program.display());
            }
            Err(error) => {
                println!("failed: {}: {error:#}", model.display());
                failed += 1;
            }
        }
    }
    ensure!(failed == 0, "could not link {failed} model(s)");
    Ok(())
}

/// Starts a model's program with the given arguments and exits as it does.
fn run(catalog: &[Model], args: &Run) -> Result<()> {
    let found = catalog::resolve(catalog, &args.model)?;
    let repo = &found.repo;
    let model = found
        .model()?
        .with_context(|| format!("{repo} is not in the catalog; only catalog models run"))?;
    ensure!(model.driver.is_some(), "{repo} has no program to run");
    let program = Cache::find()?.program(&model.local_name());
    ensure!(
        program.is_file(),
        "{} is not built yet; run `onnxtore pull {}`",
        program.display(),
        args.model
    );
    // The program does the timing; the flag may also be among its own arguments.
    let timings = args.timings.then_some("--timings");
    let status = process::Command::new(&program)
        .args(&args.arguments)
        .args(timings)
        .status()
        .with_context(|| format!("starting {}", program.display()))?;
    // A program killed by a signal has no code.
    process::exit(status.code().unwrap_or(1));
}

/// Downloads the model's files from another repository, and copies each beside
/// the programs as `<model>.<file>`.
fn pull_extra(hub: &Hub, name: &str, extra: &Extra, cache: &Cache, line: &Line) -> Result<()> {
    let snapshot = hub.snapshot(&extra.repo)?;
    let wanted = select(&snapshot.files, Some(&extra.files), &[])?;
    let root = cache
        .models(name)
        .join("extra")
        .join(catalog::local_name(&extra.repo));
    download_all(line, &wanted, |file, watch| {
        download::fetch(hub, &extra.repo, &snapshot.commit, file, &root, watch)
    })?;
    fs::create_dir_all(cache.out())?;
    for file in wanted {
        let to = cache.out().join(format!("{name}.{}", file.path));
        fs::copy(root.join(&file.path), &to)
            .with_context(|| format!("copying {} to {}", file.path, to.display()))?;
    }
    Ok(())
}

/// Downloads the model's default voice and puts it beside the programs, as
/// `<model>.reference.wav` and `<model>.reference.txt`.
fn pull_reference(
    hub: &Hub,
    name: &str,
    reference: &Reference,
    cache: &Cache,
    line: &Line,
) -> Result<()> {
    let file = RemoteFile {
        path: "reference.wav".into(),
        size: reference.size,
        digest: Digest::Sha256(reference.sha256.clone()),
    };
    let root = cache.models(name);
    download_all(line, &[&file], |file, watch| {
        download::fetch_url(hub, &reference.url, file, &root, watch)
    })?;
    let beside = |file: &str| cache.out().join(format!("{name}.{file}"));
    fs::create_dir_all(cache.out())?;
    fs::copy(root.join(&file.path), beside("reference.wav"))
        .context("copying the default voice")?;
    fs::write(beside("reference.txt"), format!("{}\n", reference.text))
        .context("writing the default transcript")?;
    Ok(())
}

/// Compiles every downloaded `.onnx` file of `model`, each on its own line. Its
/// weights go beside the programs, as `<name>.safetensors`; the rest goes to the
/// model's temporary folder: an `<name>.onnx.mlir` file, the `.runtime.mlir`
/// lowered from it, the `.runtime.opt.mlir` the optimization passes make of
/// that (and in `opt/<name>/` what each changed), LLVM IR in a `.ll` file, and
/// the `.main.ll` that makes it a program of its own.
fn generate(
    cache: &Cache,
    model: &str,
    layers: &[Layer],
    lines: &[Line],
    folders: bool,
    options: Compile,
) -> Result<()> {
    let mut failures = Vec::new();
    for (layer, line) in layers.iter().zip(lines) {
        let Some(file) = layer.onnx else {
            continue;
        };
        line.start(2, "Compiling", Unit::Time, 0);
        let report = |done| line.fraction(done);
        match compile(cache, model, file, folders, options, &report) {
            Ok(()) => line.complete(2, "Compile complete"),
            Err(error) => {
                line.fail(2);
                failures.push(format!("{}: {error:#}", file.path));
            }
        }
    }
    // One unsupported model does not stop the others.
    for failure in &failures {
        eprintln!("failed: {failure}");
    }
    ensure!(
        failures.is_empty(),
        "could not compile {} model(s)",
        failures.len()
    );
    Ok(())
}

/// How to compile.
#[derive(Clone, Copy)]
struct Compile {
    /// Whether the optimization passes print debug information.
    debug_passes: bool,
    /// Whether to run on the GPU what can.
    gpu: bool,
}

/// Compiles one `.onnx` file, telling `report` the fraction done.
fn compile(
    cache: &Cache,
    model: &str,
    file: &RemoteFile,
    folders: bool,
    options: Compile,
    report: &dyn Fn(f64),
) -> Result<()> {
    // The share of the work of each step.
    let import = |done: f64| report(0.5 * done);
    let lower = |done: f64| report(0.5 + 0.15 * done);
    let optimize = |done: f64| report(0.65 + 0.05 * done);
    let emit = |done: f64| report(0.7 + 0.3 * done);

    let temp = cache.temp(model);
    let name = paths::compiled_name(model, &file.path, folders);
    let onnx = dialects::onnx::output_path(&temp.join(format!("{name}.onnx")));
    let lowered = dialects::runtime::output_path(&onnx);
    let source = cache.models(model).join(&file.path);
    let pack = cache.out().join(format!("{name}.safetensors"));
    dialects::onnx::convert(&source, &onnx, &pack, &import)?;
    onnx2runtime::lower(&onnx, &lower)?;
    build(&temp, &name, &lowered, options, &optimize, &emit)?;
    let main = entry::path(&temp, &name);
    entry::write(&main, entry::SINGLE, std::slice::from_ref(&name))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;
    use std::env;

    #[test]
    fn cleaning_keeps_only_downloads() {
        let root = env::temp_dir().join(format!("onnxtore-clean-{}", process::id()));
        let cache = Cache::at(root.clone());
        let kept = cache.models("m").join("a.onnx");
        let stale = [cache.temp("m").join("m.a.ll"), cache.program("m")];
        for file in stale.iter().chain([&kept]) {
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(file, "").unwrap();
        }
        clean(&cache, "m").unwrap();
        assert!(kept.is_file() && !cache.temp("m").exists() && !stale[1].exists());
        // Nothing to remove is fine.
        clean(&cache, "m").unwrap();
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn groups_a_model_with_its_external_data() {
        let file = |path: &str| RemoteFile {
            path: path.into(),
            size: 1,
            digest: Digest::Sha256(String::new()),
        };
        let files = [
            file("a/m.onnx_data"),
            file("a/m.onnx"),
            file("a/config.json"),
            file("a/n.onnx"),
            file("a/m.onnx.data"),
        ];
        let files: Vec<&RemoteFile> = files.iter().collect();
        let found: Vec<(&str, usize, u8)> = layers(&files)
            .iter()
            .map(|l| (l.name(), l.files.len(), l.phases()))
            .collect();
        assert_eq!(
            found,
            [
                ("a/m.onnx", 3, 2),
                ("a/config.json", 1, 1),
                ("a/n.onnx", 1, 2)
            ]
        );
    }

    #[test]
    fn wanted_files_must_all_exist() {
        let available = [RemoteFile {
            path: "a.onnx".into(),
            size: 1,
            digest: Digest::Sha256(String::new()),
        }];
        let wanted = ["a.onnx".to_string()];
        assert_eq!(select(&available, Some(&wanted), &[]).unwrap().len(), 1);
        let wanted = ["a.onnx".to_string(), "b.onnx".to_string()];
        assert!(select(&available, Some(&wanted), &[]).is_err());
    }

    #[test]
    fn run_passes_everything_after_the_model_on() {
        let words = ["onnxtore", "run", "m", "-h", "--platform", "x", "--"];
        let Command::Run(run) = Cli::parse_from(words).command else {
            panic!("not run");
        };
        assert_eq!(run.model, "m");
        assert_eq!(run.arguments, ["-h", "--platform", "x", "--"]);
        assert!(!run.timings);
        let words = ["onnxtore", "run", "--timings", "m", "-h"];
        let Command::Run(run) = Cli::parse_from(words).command else {
            panic!("not run");
        };
        assert!(run.timings && run.arguments == ["-h"]);
    }

    #[test]
    fn cli_definition_is_valid() {
        Cli::command().debug_assert();
    }
}
