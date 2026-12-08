//! `onnxtore check`: whether this machine has what onnxtore needs, and how to
//! get what it lacks.

use std::env;
use std::fs;
use std::path::Path;
use std::process;

use anyhow::{Context, Result};

use crate::linker;
use crate::paths::Cache;
use crate::runtime;

/// How to get something a machine lacks.
#[derive(Debug, PartialEq)]
struct Remedy {
    install: &'static str,
    more: &'static str,
}

const fn remedy(install: &'static str, more: &'static str) -> Remedy {
    Remedy { install, more }
}

/// The system, as far as installing things on it goes.
#[derive(Clone, Copy, Debug, PartialEq)]
enum System {
    MacOs,
    Windows,
    Debian,
    Ubuntu,
    Fedora,
    Arch,
    Suse,
    Alpine,
    OtherLinux,
}

impl System {
    fn current() -> Self {
        match env::consts::OS {
            "macos" => Self::MacOs,
            "windows" => Self::Windows,
            _ => Self::of_release(&fs::read_to_string("/etc/os-release").unwrap_or_default()),
        }
    }

    /// The distribution an `os-release` file describes: itself, or else the first
    /// it says it is like.
    fn of_release(text: &str) -> Self {
        let value = |key: &str| {
            text.lines()
                .find_map(|line| line.strip_prefix(key)?.strip_prefix('='))
                .map_or("", |value| value.trim().trim_matches(['"', '\'']))
        };
        let names = [value("ID"), value("ID_LIKE")];
        names
            .iter()
            .flat_map(|names| names.split_whitespace())
            .find_map(|name| match name {
                "ubuntu" => Some(Self::Ubuntu),
                "debian" => Some(Self::Debian),
                "fedora" | "rhel" | "centos" => Some(Self::Fedora),
                "arch" => Some(Self::Arch),
                "suse" | "opensuse" | "opensuse-leap" | "opensuse-tumbleweed" => Some(Self::Suse),
                "alpine" => Some(Self::Alpine),
                _ => None,
            })
            .unwrap_or(Self::OtherLinux)
    }

    /// The C toolchain that links the programs.
    fn toolchain(self) -> Remedy {
        match self {
            Self::MacOs => remedy(
                "xcode-select --install",
                "https://developer.apple.com/documentation/xcode/installing-the-command-line-tools",
            ),
            Self::Windows => remedy(
                "install the Visual Studio C++ build tools, or MinGW-w64 through MSYS2",
                "https://visualstudio.microsoft.com/visual-cpp-build-tools/",
            ),
            Self::Debian => remedy(
                "sudo apt-get update && sudo apt-get install build-essential",
                "https://packages.debian.org/stable/build-essential",
            ),
            Self::Ubuntu => remedy(
                "sudo apt-get update && sudo apt-get install build-essential",
                "https://packages.ubuntu.com/search?keywords=build-essential",
            ),
            Self::Fedora => remedy(
                "sudo dnf install gcc glibc-devel",
                "https://developer.fedoraproject.org/tech/languages/c/c_installation.html",
            ),
            Self::Arch => remedy(
                "sudo pacman -S --needed base-devel",
                "https://wiki.archlinux.org/title/GNU_Compiler_Collection",
            ),
            Self::Suse => remedy(
                "sudo zypper install gcc glibc-devel",
                "https://en.opensuse.org/SDB:Compiling_software",
            ),
            Self::Alpine => remedy(
                "sudo apk add build-base",
                "https://wiki.alpinelinux.org/wiki/GCC",
            ),
            Self::OtherLinux => remedy(
                "install GCC or Clang, and the C library's development files",
                "https://gcc.gnu.org/install/binaries.html",
            ),
        }
    }

    /// The Vulkan loader and drivers, which `--gpu` uses on Linux.
    fn vulkan(self) -> Remedy {
        let more = "https://wiki.archlinux.org/title/Vulkan";
        match self {
            Self::Debian | Self::Ubuntu => {
                remedy("sudo apt-get install libvulkan1 mesa-vulkan-drivers", more)
            }
            Self::Fedora => remedy("sudo dnf install vulkan-loader mesa-vulkan-drivers", more),
            Self::Arch => remedy(
                "sudo pacman -S vulkan-icd-loader, and your GPU's Vulkan driver",
                more,
            ),
            Self::Suse => remedy(
                "sudo zypper install libvulkan1, and your GPU's driver",
                more,
            ),
            Self::Alpine => remedy("sudo apk add vulkan-loader, and your GPU's driver", more),
            Self::MacOs | Self::Windows | Self::OtherLinux => {
                remedy("install the Vulkan loader and your GPU's driver", more)
            }
        }
    }
}

enum State {
    Ok(String),
    /// What is wrong, how to fix it, and whether onnxtore works without.
    NotOk(String, Remedy, Need),
}

#[derive(PartialEq)]
enum Need {
    Required,
    Optional,
}

/// Prints what was checked, and fails the process if something required is not
/// there.
pub fn check() -> Result<()> {
    let system = System::current();
    let cache = Cache::find()?;
    println!(
        "onnxtore {} on {} {}",
        env!("CARGO_PKG_VERSION"),
        env::consts::OS,
        env::consts::ARCH
    );
    println!();
    let results = [
        ("C toolchain", toolchain(system)),
        ("cache folder", writable(cache.root())),
        ("generic runtime", generic_runtime(cache.root())),
        ("GPU, for --gpu", gpu(system)),
    ];
    let mut failed = false;
    for (name, state) in results {
        match state {
            State::Ok(detail) => println!("ok   {name:<16} {detail}"),
            State::NotOk(problem, remedy, need) => {
                let optional = need == Need::Optional;
                failed |= !optional;
                let note = if optional { " (optional)" } else { "" };
                // A linker's complaint may take several lines.
                let problem = problem.replace('\n', "\n                      ");
                println!("nok  {name:<16} {problem}{note}");
                println!("     install: {}", remedy.install);
                println!("     more:    {}", remedy.more);
            }
        }
    }
    println!();
    if failed {
        println!("Fix what is nok above, then run `onnxtore check` again.");
        process::exit(1);
    }
    println!("onnxtore has what it needs.");
    Ok(())
}

/// Whether a program can be linked, which is tried.
fn toolchain(system: System) -> State {
    let folder = env::temp_dir().join(format!("onnxtore-check-{}", process::id()));
    let linked = fs::create_dir_all(&folder)
        .with_context(|| format!("creating {}", folder.display()))
        .and_then(|()| linker::probe(&folder));
    // Only scratch files: leaving them behind is no failure.
    let _ = fs::remove_dir_all(&folder);
    match linked {
        Ok(linker) => State::Ok(format!("{} links a test program", linker.display())),
        Err(error) => State::NotOk(format!("{error:#}"), system.toolchain(), Need::Required),
    }
}

/// Whether files can be made in the cache folder.
fn writable(cache: &Path) -> State {
    let probe = cache.join(format!(".check-{}", process::id()));
    let written = fs::create_dir_all(cache).and_then(|()| fs::write(&probe, ""));
    match written.and_then(|()| fs::remove_file(&probe)) {
        Ok(()) => State::Ok(format!("{} is writable", cache.display())),
        Err(error) => State::NotOk(
            format!("cannot write to {}: {error}", cache.display()),
            remedy(
                "give your user the folder: sudo chown -R \"$(id -un)\" ~/.cache/onnxtore",
                "https://github.com/milkyapps/onnxtore#readme",
            ),
            Need::Required,
        ),
    }
}

/// A missing runtime is downloaded when needed, so it is never a problem here.
fn generic_runtime(cache: &Path) -> State {
    let bitcode = runtime::in_directory(cache, runtime::GENERIC);
    State::Ok(if bitcode.is_file() {
        bitcode.display().to_string()
    } else {
        "not downloaded yet; it is when needed".to_string()
    })
}

/// What the GPU needs of the system. Whether there is a GPU is not tried.
fn gpu(system: System) -> State {
    match system {
        System::MacOs => State::Ok("Metal, part of macOS".to_string()),
        System::Windows => State::Ok("Direct3D 12, part of Windows".to_string()),
        _ => {
            if has_vulkan() {
                State::Ok("the Vulkan loader is installed".to_string())
            } else {
                State::NotOk(
                    "no Vulkan loader (libvulkan.so.1)".to_string(),
                    system.vulkan(),
                    Need::Optional,
                )
            }
        }
    }
}

fn has_vulkan() -> bool {
    let multiarch = format!("/usr/lib/{}-linux-gnu", env::consts::ARCH);
    [&multiarch, "/usr/lib64", "/usr/lib", "/usr/local/lib"]
        .iter()
        .any(|folder| Path::new(folder).join("libvulkan.so.1").exists())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tells_distributions_apart() {
        for (text, system) in [
            ("ID=ubuntu\nID_LIKE=debian\n", System::Ubuntu),
            ("ID=debian\n", System::Debian),
            (
                "ID=\"rocky\"\nID_LIKE=\"rhel centos fedora\"\n",
                System::Fedora,
            ),
            ("ID=manjaro\nID_LIKE=arch\n", System::Arch),
            ("ID=\"opensuse-leap\"\n", System::Suse),
            ("ID=alpine\n", System::Alpine),
            ("VERSION_ID=1\nID=nixos\n", System::OtherLinux),
            ("", System::OtherLinux),
        ] {
            assert_eq!(System::of_release(text), system, "{text:?}");
        }
    }
}
