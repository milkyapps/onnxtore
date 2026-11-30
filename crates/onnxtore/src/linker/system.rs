//! Finds the system's linker and says how to call it, on macOS, Linux and Windows.
//!
//! Only the folders of `$PATH` and the places toolchains are normally installed
//! are looked in. C compiler drivers are preferred to bare linkers, which would
//! need to be told about the C runtime; the exception is MSVC's `link`, whose
//! interface the Windows toolchains share.

use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail};

/// The kind of machine a program is linked for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Platform {
    MacOs,
    /// Linux, and any other Unix.
    Unix,
    WindowsMsvc,
    WindowsGnu,
}

impl Platform {
    pub fn of(triple: &str) -> Self {
        if triple.contains("apple") {
            Self::MacOs
        } else if !triple.contains("windows") {
            Self::Unix
        } else if triple.contains("gnu") {
            Self::WindowsGnu
        } else {
            Self::WindowsMsvc
        }
    }

    fn is_windows(self) -> bool {
        matches!(self, Self::WindowsMsvc | Self::WindowsGnu)
    }

    /// The programs that can link for this platform, best first. A trailing `-*`
    /// stands for any version number.
    fn names(self, arch: &str) -> Vec<String> {
        let names: &[&str] = match self {
            Self::MacOs => &["cc", "clang", "gcc", "clang-*", "gcc-*", "zig"],
            Self::Unix => &[
                "cc", "gcc", "clang", "gcc-*", "clang-*", "icx", "icc", "nvc", "zig",
            ],
            Self::WindowsMsvc => &["link", "lld-link", "clang", "clang-*", "clang-cl", "cl"],
            Self::WindowsGnu => &["gcc", "clang", "cc", "gcc-*", "clang-*", "zig"],
        };
        let mut names: Vec<String> = names.iter().map(|n| n.to_string()).collect();
        // Toolchains that carry the target in their name.
        let prefixed = match self {
            Self::Unix => vec![format!("{arch}-linux-gnu-gcc")],
            Self::WindowsGnu => vec![
                format!("{arch}-w64-mingw32-gcc"),
                format!("{arch}-w64-mingw32-clang"),
            ],
            Self::MacOs | Self::WindowsMsvc => Vec::new(),
        };
        names.extend(prefixed);
        names
    }
}

/// How a program is told what to link.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Flavor {
    /// A C compiler driver taking `gcc`'s options.
    Cc,
    /// `zig cc`
    Zig,
    /// MSVC's `link` and LLVM's `lld-link`.
    Link,
    /// MSVC's `cl` and LLVM's `clang-cl`.
    Cl,
}

impl Flavor {
    fn of(program: &Path) -> Self {
        let name = program.file_name().unwrap_or_default().to_string_lossy();
        let name = name.to_ascii_lowercase();
        match name.strip_suffix(".exe").unwrap_or(&name) {
            "link" | "lld-link" => Self::Link,
            "cl" | "clang-cl" => Self::Cl,
            "zig" => Self::Zig,
            _ => Self::Cc,
        }
    }
}

/// A linker that was found.
#[derive(Debug)]
pub struct Linker {
    pub program: PathBuf,
    pub flavor: Flavor,
}

impl Linker {
    /// The first linker for `platform` that starts: those of `$PATH` before those
    /// of the standard folders. `chosen`, a name or a path, replaces the search.
    pub fn find(platform: Platform, chosen: Option<&str>) -> Result<Self> {
        let mut folders = path_folders(env::var_os("PATH").as_deref());
        folders.extend(standard_folders(platform, |name| env::var_os(name)));
        if let Some(chosen) = chosen {
            let path = Path::new(chosen);
            let program = if path.components().count() > 1 {
                path.to_path_buf()
            } else {
                candidates(platform, &[chosen.to_string()], &folders)
                    .into_iter()
                    .next()
                    .with_context(|| format!("{chosen} is not in $PATH or a standard folder"))?
            };
            let flavor = Flavor::of(&program);
            return Ok(Self { program, flavor });
        }
        let names = platform.names(env::consts::ARCH);
        // All of `$PATH` is searched before any standard folder.
        for program in candidates(platform, &names, &folders) {
            let flavor = Flavor::of(&program);
            if starts(&program, flavor) {
                return Ok(Self { program, flavor });
            }
        }
        bail!(
            "no linker found in $PATH or the standard folders; looked for {}. Install a C \
             toolchain ({}) or name one with `onnxtore link --cc`",
            names.join(", "),
            match platform {
                Platform::MacOs => "`xcode-select --install`",
                Platform::Unix => "such as GCC or Clang",
                Platform::WindowsMsvc => "the Visual Studio C++ build tools, or LLVM",
                Platform::WindowsGnu => "such as MinGW-w64",
            }
        )
    }

    /// The command that links `object` into `output`.
    pub fn command(&self, platform: Platform, object: &Path, output: &Path) -> Command {
        let mut command = Command::new(&self.program);
        command.args(arguments(self.flavor, platform, object, output));
        if platform == Platform::MacOs
            && env::var_os("SDKROOT").is_none()
            && let Some(sdk) = apple_sdk(&self.program)
        {
            command.arg("-isysroot").arg(sdk);
        }
        // Outside a developer prompt, MSVC's tools do not know where the
        // libraries are. Clang finds them itself.
        if platform == Platform::WindowsMsvc
            && matches!(self.flavor, Flavor::Link | Flavor::Cl)
            && env::var_os("LIB").is_none()
        {
            // `cl` passes these on: they follow its `/link`.
            for folder in msvc_libraries(env::consts::ARCH, |name| env::var_os(name)) {
                command.arg(option("/LIBPATH:", &folder));
            }
        }
        command
    }
}

/// What Rust's standard library needs from the system.
const WINDOWS_LIBRARIES: [&str; 9] = [
    "kernel32", "ntdll", "userenv", "ws2_32", "dbghelp", "advapi32", "bcrypt", "shell32", "ole32",
];
/// MSVC's C runtime, as a DLL, which is what Rust compiles for.
const MSVC_RUNTIME: [&str; 3] = ["msvcrt", "vcruntime", "ucrt"];
const UNIX_LIBRARIES: [&str; 5] = ["pthread", "dl", "m", "rt", "util"];
/// What the runtimes' Metal backend (`wgpu`) needs from macOS, besides
/// [`MACOS_LIBRARIES`].
const MACOS_FRAMEWORKS: [&str; 5] = [
    "CoreFoundation",
    "CoreGraphics",
    "Foundation",
    "Metal",
    "QuartzCore",
];
/// The Objective-C runtime, which the same backend calls.
const MACOS_LIBRARIES: [&str; 1] = ["objc"];

fn option(name: &str, value: &Path) -> OsString {
    let mut option = OsString::from(name);
    option.push(value);
    option
}

fn arguments(flavor: Flavor, platform: Platform, object: &Path, output: &Path) -> Vec<OsString> {
    let msvc_libraries = WINDOWS_LIBRARIES.iter().chain(&MSVC_RUNTIME);
    match flavor {
        Flavor::Cc | Flavor::Zig => {
            let mut all: Vec<OsString> = Vec::new();
            if flavor == Flavor::Zig {
                all.push("cc".into());
            }
            all.extend([object.into(), "-o".into(), output.into()]);
            let library = |name: &&str| OsString::from(format!("-l{name}"));
            // Zig brings its own unwinder instead of GCC's.
            let unwinder = if flavor == Flavor::Zig {
                "unwind"
            } else {
                "gcc_s"
            };
            match platform {
                Platform::MacOs => {
                    for framework in MACOS_FRAMEWORKS {
                        all.extend(["-framework".into(), framework.into()]);
                    }
                    all.extend(MACOS_LIBRARIES.iter().map(library));
                }
                Platform::Unix => {
                    all.extend(UNIX_LIBRARIES.iter().chain([&unwinder]).map(library));
                }
                Platform::WindowsGnu => {
                    all.extend(WINDOWS_LIBRARIES.iter().map(library));
                    if flavor == Flavor::Zig {
                        all.push(library(&unwinder));
                    }
                }
                Platform::WindowsMsvc => {
                    all.push("-Wl,/NODEFAULTLIB:libcmt".into());
                    all.extend(msvc_libraries.map(library));
                }
            }
            all
        }
        Flavor::Link | Flavor::Cl => {
            let mut all: Vec<OsString> = if flavor == Flavor::Link {
                vec!["/NOLOGO".into(), option("/OUT:", output), object.into()]
            } else {
                vec![
                    "/nologo".into(),
                    object.into(),
                    option("/Fe:", output),
                    "/link".into(),
                ]
            };
            all.extend(["/SUBSYSTEM:CONSOLE".into(), "/NODEFAULTLIB:libcmt".into()]);
            all.extend(msvc_libraries.map(|name| OsString::from(format!("{name}.lib"))));
            all
        }
    }
}

/// The folders of `$PATH`. Relative ones, and the empty one meaning the current
/// folder, are skipped: a linker is never run from wherever one happens to be.
fn path_folders(path: Option<&OsStr>) -> Vec<PathBuf> {
    path.map(|p| env::split_paths(p).filter(|f| f.is_absolute()).collect())
        .unwrap_or_default()
}

/// Where toolchains are normally installed.
fn standard_folders(
    platform: Platform,
    variable: impl Fn(&str) -> Option<OsString>,
) -> Vec<PathBuf> {
    let fixed = |folders: &[&str]| folders.iter().map(PathBuf::from).collect::<Vec<_>>();
    match platform {
        Platform::MacOs => fixed(&[
            "/usr/bin",
            "/usr/local/bin",
            "/opt/homebrew/bin",
            "/opt/homebrew/opt/llvm/bin",
            "/usr/local/opt/llvm/bin",
            "/opt/local/bin",
            "/Library/Developer/CommandLineTools/usr/bin",
            "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin",
        ]),
        Platform::Unix => {
            let mut folders = fixed(&["/usr/bin", "/bin", "/usr/local/bin"]);
            for llvm in versioned(Path::new("/usr/lib"), "llvm-") {
                folders.push(llvm.join("bin"));
            }
            for toolset in versioned(Path::new("/opt/rh"), "gcc-toolset-") {
                folders.push(toolset.join("root/usr/bin"));
            }
            folders.extend(fixed(&[
                "/usr/local/llvm/bin",
                "/opt/llvm/bin",
                "/opt/intel/oneapi/compiler/latest/bin",
                "/home/linuxbrew/.linuxbrew/bin",
                "/snap/bin",
            ]));
            folders
        }
        Platform::WindowsMsvc => {
            let mut folders = Vec::new();
            let (host, target) = msvc_arch(env::consts::ARCH);
            for studio in visual_studios(&variable) {
                for tools in versioned(&studio.join("VC/Tools/MSVC"), "") {
                    folders.push(tools.join("bin").join(host).join(target));
                }
                folders.push(studio.join("VC/Tools/Llvm").join(target).join("bin"));
                folders.push(studio.join("VC/Tools/Llvm/bin"));
            }
            for programs in program_files(&variable) {
                folders.push(programs.join("LLVM/bin"));
            }
            folders
        }
        Platform::WindowsGnu => {
            let mut folders = fixed(&[
                "C:/msys64/ucrt64/bin",
                "C:/msys64/mingw64/bin",
                "C:/msys64/clang64/bin",
                "C:/msys64/clangarm64/bin",
                "C:/mingw64/bin",
                "C:/MinGW/bin",
                "C:/TDM-GCC-64/bin",
            ]);
            for programs in program_files(&variable) {
                folders.push(programs.join("LLVM/bin"));
            }
            folders
        }
    }
}

fn program_files(variable: &impl Fn(&str) -> Option<OsString>) -> Vec<PathBuf> {
    ["ProgramFiles", "ProgramFiles(x86)"]
        .iter()
        .filter_map(|name| variable(name))
        .map(PathBuf::from)
        .collect()
}

/// The installations of Visual Studio and its build tools, newest first.
fn visual_studios(variable: &impl Fn(&str) -> Option<OsString>) -> Vec<PathBuf> {
    let roots: Vec<PathBuf> = program_files(variable)
        .iter()
        .map(|p| p.join("Microsoft Visual Studio"))
        .collect();
    // `<root>/<year or version>/<edition>`
    let mut releases: Vec<PathBuf> = roots.iter().flat_map(|r| versioned(r, "")).collect();
    releases.sort_by_key(|r| std::cmp::Reverse(version(r, "")));
    releases
        .iter()
        .flat_map(|release| {
            ["Enterprise", "Professional", "Community", "BuildTools"].map(|e| release.join(e))
        })
        .filter(|edition| edition.is_dir())
        .collect()
}

/// MSVC's names for the machine running the tools and the one linked for.
fn msvc_arch(arch: &str) -> (&'static str, &'static str) {
    match arch {
        "aarch64" => ("Hostarm64", "arm64"),
        "x86" => ("Hostx86", "x86"),
        _ => ("Hostx64", "x64"),
    }
}

/// The folders of the newest MSVC and Windows SDK libraries.
fn msvc_libraries(arch: &str, variable: impl Fn(&str) -> Option<OsString>) -> Vec<PathBuf> {
    let (_, target) = msvc_arch(arch);
    let mut folders = Vec::new();
    let msvc = visual_studios(&variable)
        .iter()
        .flat_map(|s| versioned(&s.join("VC/Tools/MSVC"), ""))
        .map(|tools| tools.join("lib").join(target))
        .find(|f| f.is_dir());
    folders.extend(msvc);
    let sdk = program_files(&variable)
        .iter()
        .flat_map(|p| versioned(&p.join("Windows Kits/10/Lib"), ""))
        .find(|v| v.join("um").join(target).is_dir());
    if let Some(sdk) = sdk {
        folders.extend(["um", "ucrt"].map(|part| sdk.join(part).join(target)));
    }
    folders
}

/// The numbers after `prefix` in the name of `path`, if it is made of those.
fn version(path: &Path, prefix: &str) -> Option<Vec<u64>> {
    let name = path.file_name()?.to_str()?;
    let name = name.strip_suffix(".exe").unwrap_or(name);
    name.strip_prefix(prefix)?
        .split('.')
        .map(|part| part.parse().ok())
        .collect()
}

/// The entries of `folder` named `prefix` and a version number, newest first.
fn versioned(folder: &Path, prefix: &str) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(folder) else {
        return Vec::new();
    };
    let mut found: Vec<(Vec<u64>, PathBuf)> = entries
        .filter_map(|e| {
            let path = e.ok()?.path();
            Some((version(&path, prefix)?, path))
        })
        .collect();
    found.sort_by(|a, b| b.cmp(a));
    found.into_iter().map(|(_, path)| path).collect()
}

/// The files called one of `names` in `folders`: by folder, then by name.
/// `folders` come in order of preference, so an earlier folder wins.
fn candidates(platform: Platform, names: &[String], folders: &[PathBuf]) -> Vec<PathBuf> {
    let suffix = if platform.is_windows() { ".exe" } else { "" };
    let mut found: Vec<PathBuf> = Vec::new();
    for folder in folders {
        for name in names {
            let matching = match name.strip_suffix('*') {
                Some(prefix) => versioned(folder, prefix),
                None => vec![folder.join(format!("{name}{suffix}"))],
            };
            for path in matching {
                if is_program(&path) && !found.contains(&path) {
                    found.push(path);
                }
            }
        }
    }
    found
}

fn is_program(path: &Path) -> bool {
    let Ok(metadata) = path.metadata() else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        metadata.is_file() && metadata.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    metadata.is_file()
}

/// Whether `program` runs and is what its name says. This passes over macOS's
/// stand-ins without developer tools, and the Unix `link` that comes with Git for
/// Windows.
fn starts(program: &Path, flavor: Flavor) -> bool {
    let name = program.file_stem().unwrap_or_default();
    // MSVC's tools have no version option, but introduce themselves.
    let microsoft = name.eq_ignore_ascii_case("link") || name.eq_ignore_ascii_case("cl");
    let mut command = Command::new(program);
    if flavor == Flavor::Zig {
        command.arg("version");
    } else if !microsoft {
        command.arg("--version");
    }
    command.stdin(Stdio::null()).output().is_ok_and(|output| {
        if microsoft {
            let text = [output.stdout, output.stderr].concat();
            String::from_utf8_lossy(&text).contains("Microsoft")
        } else {
            output.status.success()
        }
    })
}

/// The SDK of a compiler that lies inside Apple's developer tools. Only the
/// stand-in in `/usr/bin` finds it by itself.
fn apple_sdk(program: &Path) -> Option<PathBuf> {
    let developer = if program.starts_with("/Library/Developer/CommandLineTools") {
        "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"
    } else if program.starts_with("/Applications/Xcode.app") {
        "/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk"
    } else {
        return None;
    };
    Some(PathBuf::from(developer)).filter(|sdk| sdk.is_dir())
}

#[cfg(test)]
mod tests;
