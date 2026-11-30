use super::*;

/// A folder holding the given files, all executable, removed when dropped.
struct Tree(PathBuf);

impl Tree {
    fn new(name: &str, files: &[&str]) -> Self {
        let root = env::temp_dir().join(format!("onnxtore-{name}-{}", std::process::id()));
        for file in files {
            let path = root.join(file);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, "").unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
            }
        }
        Self(root)
    }
}

impl Drop for Tree {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn text(arguments: &[OsString]) -> Vec<String> {
    arguments
        .iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect()
}

#[test]
fn reads_the_platform_from_the_triple() {
    for (triple, platform) in [
        ("arm64-apple-macosx11.0.0", Platform::MacOs),
        ("x86_64-unknown-linux-gnu", Platform::Unix),
        ("aarch64-unknown-linux-musl", Platform::Unix),
        ("x86_64-unknown-freebsd", Platform::Unix),
        ("x86_64-pc-windows-msvc", Platform::WindowsMsvc),
        ("x86_64-pc-windows-gnu", Platform::WindowsGnu),
    ] {
        assert_eq!(Platform::of(triple), platform, "{triple}");
    }
}

#[test]
fn knows_how_to_call_each_program() {
    for (program, flavor) in [
        ("/usr/bin/cc", Flavor::Cc),
        ("clang-18", Flavor::Cc),
        ("x86_64-w64-mingw32-gcc.exe", Flavor::Cc),
        ("zig", Flavor::Zig),
        ("LINK.EXE", Flavor::Link),
        ("lld-link.exe", Flavor::Link),
        ("cl.exe", Flavor::Cl),
        ("clang-cl", Flavor::Cl),
    ] {
        assert_eq!(Flavor::of(Path::new(program)), flavor, "{program}");
    }
}

#[test]
fn prefers_earlier_folders_then_names_then_newer_versions() {
    let tree = Tree::new(
        "search",
        &["a/clang-9", "a/clang-18", "a/clang-format", "b/cc", "b/gcc"],
    );
    let folders = [tree.0.join("a"), tree.0.join("b")];
    let names = Platform::Unix.names("x86_64");
    let found = candidates(Platform::Unix, &names, &folders);
    let expected = ["a/clang-18", "a/clang-9", "b/cc", "b/gcc"];
    assert_eq!(found, expected.map(|f| tree.0.join(f)));
}

#[test]
fn windows_programs_end_in_exe() {
    let tree = Tree::new("exe", &["link.exe", "lld-link"]);
    let names = Platform::WindowsMsvc.names("x86_64");
    let found = candidates(Platform::WindowsMsvc, &names, std::slice::from_ref(&tree.0));
    assert_eq!(found, [tree.0.join("link.exe")]);
}

#[cfg(unix)]
#[test]
fn passes_over_what_cannot_run() {
    use std::os::unix::fs::PermissionsExt;
    let tree = Tree::new("mode", &["cc", "link"]);
    let (cc, link) = (tree.0.join("cc"), tree.0.join("link"));
    // Like a stand-in for developer tools that are not installed.
    fs::write(&cc, "#!/bin/sh\nexit 1\n").unwrap();
    assert!(!starts(&cc, Flavor::Cc));
    fs::write(&cc, "#!/bin/sh\nexit 0\n").unwrap();
    assert!(starts(&cc, Flavor::Cc));
    // A `link` that is not Microsoft's.
    fs::write(&link, "#!/bin/sh\necho 'link (GNU coreutils)'\n").unwrap();
    assert!(!starts(&link, Flavor::Link));
    fs::set_permissions(&cc, fs::Permissions::from_mode(0o644)).unwrap();
    assert!(!is_program(&cc));
}

#[test]
fn never_searches_relative_folders() {
    let absolute = env::temp_dir();
    let path = env::join_paths([Path::new(""), Path::new("bin"), &absolute]).unwrap();
    assert_eq!(path_folders(Some(&path)), [absolute]);
}

#[test]
fn finds_the_newest_visual_studio_and_sdk() {
    let studio = "Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC";
    let tree = Tree::new(
        "msvc",
        &[
            &format!("{studio}/14.9.1/lib/x64/msvcrt.lib"),
            &format!("{studio}/14.40.2/lib/x64/msvcrt.lib"),
            "Windows Kits/10/Lib/10.0.19041.0/um/x64/kernel32.lib",
            "Windows Kits/10/Lib/10.0.22621.0/um/x64/kernel32.lib",
        ],
    );
    let variable = |name: &str| (name == "ProgramFiles").then(|| tree.0.clone().into());
    let sdk = "Windows Kits/10/Lib/10.0.22621.0";
    assert_eq!(
        msvc_libraries("x86_64", variable),
        [
            format!("{studio}/14.40.2/lib/x64"),
            format!("{sdk}/um/x64"),
            format!("{sdk}/ucrt/x64"),
        ]
        .map(|f| tree.0.join(f))
    );
    let folders = standard_folders(Platform::WindowsMsvc, variable);
    assert!(folders[0].starts_with(tree.0.join(studio).join("14.40.2")));
}

#[test]
fn builds_the_arguments_of_each_flavor() {
    let build = |flavor, platform| {
        text(&arguments(
            flavor,
            platform,
            Path::new("m.o"),
            Path::new("m"),
        ))
    };
    let macos = build(Flavor::Cc, Platform::MacOs);
    assert_eq!(macos[..3], ["m.o", "-o", "m"]);
    assert!(
        macos.windows(2).any(|w| w == ["-framework", "Metal"]),
        "{macos:?}"
    );
    assert_eq!(macos.last().unwrap(), "-lobjc");
    let linux = build(Flavor::Cc, Platform::Unix);
    assert!(
        linux.ends_with(&["-lutil".into(), "-lgcc_s".into()]),
        "{linux:?}"
    );
    let zig = build(Flavor::Zig, Platform::Unix);
    assert_eq!(zig[..2], ["cc", "m.o"]);
    assert!(zig.contains(&"-lunwind".into()) && !zig.contains(&"-lgcc_s".into()));
    assert!(build(Flavor::Cc, Platform::WindowsGnu).contains(&"-lws2_32".into()));
    let link = build(Flavor::Link, Platform::WindowsMsvc);
    assert_eq!(link[..3], ["/NOLOGO", "/OUT:m", "m.o"]);
    assert!(link.contains(&"msvcrt.lib".into()));
    let cl = build(Flavor::Cl, Platform::WindowsMsvc);
    assert_eq!(cl[..4], ["/nologo", "m.o", "/Fe:m", "/link"]);
}

/// The machine running the tests has a toolchain.
#[test]
fn finds_this_machines_linker() {
    let platform = Platform::of(env!("ONNXTORE_TARGET"));
    let linker = Linker::find(platform, None).unwrap();
    assert!(linker.program.is_absolute(), "{linker:?}");
}
