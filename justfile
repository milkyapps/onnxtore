# Cargo's directory for the bitcode builds.
runtime_dir := "target/runtime"

# The nightly that compiles the runtimes. Its LLVM must be 22, like onnxtore's:
# older LLVMs cannot read newer bitcode. Move both together.
nightly := "nightly-2026-07-03"

# Where the precompiled runtimes go, with the machine's triple in their names.
# `onnxtore pull` takes them from here, and keeps everything else here too.
cache := env("HOME") / ".cache/onnxtore"

# Lets the executable keep references that only the compiled models define.
link_flags := if os() == "macos" { "-C link-arg=-undefined -C link-arg=dynamic_lookup -C link-arg=-flat_namespace" } else { "-C link-arg=-Wl,--unresolved-symbols=ignore-all" }

default:
    @just --list

# Print the folder of LLVM 22: LLVM_SYS_221_PREFIX first, then the standard places.
[unix]
llvm:
    #!/usr/bin/env bash
    if [ "{{ os() }}" = macos ]; then
        standard=(
            /opt/homebrew/opt/llvm@22 /opt/homebrew/opt/llvm
            /usr/local/opt/llvm@22 /usr/local/opt/llvm
            /opt/local/libexec/llvm-22
        )
    else
        standard=(
            /usr/lib/llvm-22 /usr/lib64/llvm22 /usr/lib/llvm22 /usr/lib/llvm/22
            /usr/local/llvm-22 /usr/local/llvm /opt/llvm-22 /opt/llvm
            /home/linuxbrew/.linuxbrew/opt/llvm@22 /home/linuxbrew/.linuxbrew/opt/llvm
            /usr/local /usr
        )
    fi
    for folder in "${LLVM_SYS_221_PREFIX:-}" "${standard[@]}"; do
        [ -n "$folder" ] || continue
        case "$("$folder/bin/llvm-config" --version 2>/dev/null)" in
            22.*) echo "$folder"; exit 0 ;;
        esac
        if [ "$folder" = "${LLVM_SYS_221_PREFIX:-}" ]; then
            echo "warning: LLVM_SYS_221_PREFIX=$folder has no LLVM 22" >&2
        fi
    done
    echo "error: LLVM 22 not found; install it or set LLVM_SYS_221_PREFIX" >&2
    exit 1

# Print the folder of LLVM 22: LLVM_SYS_221_PREFIX first, then the standard places.
[windows]
[extension(".ps1")]
[script("powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File")]
llvm:
    $chosen = $env:LLVM_SYS_221_PREFIX
    $standard = @()
    foreach ($programs in $env:ProgramFiles, ${env:ProgramFiles(x86)}) {
        if ($programs) { $standard += "$programs\LLVM" }
    }
    $standard += "C:\LLVM", "C:\llvm-22"
    foreach ($system in "ucrt64", "mingw64", "clang64", "clangarm64") {
        $standard += "C:\msys64\$system"
    }
    foreach ($folder in @($chosen) + $standard) {
        if (-not $folder) { continue }
        $config = Join-Path $folder "bin\llvm-config.exe"
        if ((Test-Path $config) -and ((& $config --version) -like "22.*")) {
            Write-Output $folder
            exit 0
        }
        if ($folder -eq $chosen) {
            [Console]::Error.WriteLine("warning: LLVM_SYS_221_PREFIX=$folder has no LLVM 22")
        }
    }
    [Console]::Error.WriteLine("error: LLVM 22 not found; install it or set LLVM_SYS_221_PREFIX")
    exit 1

# Compile every runtime, crates/runtime and crates/runtime-*, into the cache.
runtime:
    #!/usr/bin/env bash
    set -euo pipefail
    rustup toolchain install {{ nightly }} --profile minimal --component rust-src
    # The toolchain's own `cargo` and `rustc`, whatever comes first in the PATH:
    # a `cargo` that is not rustup's, such as Homebrew's, does not understand
    # `+toolchain`, and one that is the toolchain's would still find another `rustc`.
    cargo="$(rustup which --toolchain {{ nightly }} cargo)"
    rustc="$(rustup which --toolchain {{ nightly }} rustc)"
    host="$("$rustc" -vV | sed -n 's/^host: //p')"
    mkdir -p "{{ cache }}"
    for folder in crates/runtime/ crates/runtime-*/; do
        # The crate and its binary: the folder's name, which Cargo wants without dots.
        name="$(basename "$folder")"
        crate="${name//./-}"
        CARGO_PROFILE_RELEASE_LTO=fat RUSTC="$rustc" \
        RUSTFLAGS="-C panic=abort -C codegen-units=1 {{ link_flags }}" \
        "$cargo" rustc -p "$crate" --bin "$crate" --features bitcode --release \
            -Z build-std=std,panic_abort,alloc,core \
            -Z build-std-features= \
            --target-dir {{ runtime_dir }} \
            -- --emit=llvm-bc
        new="$(ls -t {{ runtime_dir }}/release/deps/"${crate//-/_}"-*.bc | head -n 1)"
        to="{{ cache }}/$name-$host.bc"
        cp "$new" "$to.new" && mv "$to.new" "$to"
    done

# Build onnxtore into target/release, with the LLVM `just llvm` finds.
build:
    #!/usr/bin/env bash
    set -euo pipefail
    LLVM_SYS_221_PREFIX="$("{{ just_executable() }}" --justfile "{{ justfile() }}" llvm)"
    export LLVM_SYS_221_PREFIX
    cargo build --release

# Install onnxtore into ~/.cargo/bin, with the LLVM `just llvm` finds.
install:
    #!/usr/bin/env bash
    set -euo pipefail
    LLVM_SYS_221_PREFIX="$("{{ just_executable() }}" --justfile "{{ justfile() }}" llvm)"
    export LLVM_SYS_221_PREFIX
    cargo install --path crates/onnxtore --locked

# Benchmark the runtime's operations against other libraries; FILTER selects by name.
bench *filter:
    cargo bench --manifest-path benchmarks/Cargo.toml --bench ops -- {{ filter }}

# Test and lint every crate.
check:
    #!/usr/bin/env bash
    set -euo pipefail
    LLVM_SYS_221_PREFIX="$("{{ just_executable() }}" --justfile "{{ justfile() }}" llvm)"
    export LLVM_SYS_221_PREFIX
    cargo fmt --all --check
    cargo clippy --workspace --all-targets --all-features -- -D warnings
    cargo test --workspace

# Release HEAD on GitHub: needs a clean tree and one tag on HEAD, builds, uploads onnxtore and its runtimes.
publish-github:
    #!/usr/bin/env bash
    set -euo pipefail
    fail() { echo "error: $*" >&2; exit 1; }
    changes="$(git status --porcelain)"
    [ -z "$changes" ] || fail "the working tree is not clean:"$'\n'"$changes"
    tag="$(git tag --points-at HEAD)"
    [ -n "$tag" ] || fail "HEAD has no tag; make one with: git tag v0.1.0"
    [ "$(wc -l <<< "$tag")" -eq 1 ] || fail "HEAD has more than one tag:"$'\n'"$tag"
    head="$(git rev-parse HEAD)"
    # The tag on origin, if there already: its last line is the commit it names.
    remote="$(git ls-remote origin "refs/tags/$tag" "refs/tags/$tag^{}")"
    remote="$(tail -n 1 <<< "$remote" | cut -f 1)"
    [ -z "$remote" ] || [ "$remote" = "$head" ] || fail "origin's tag $tag is another commit"
    if gh release view "$tag" > /dev/null 2>&1; then
        fail "the release $tag already exists"
    fi
    LLVM_SYS_221_PREFIX="$("{{ just_executable() }}" --justfile "{{ justfile() }}" llvm)"
    export LLVM_SYS_221_PREFIX
    cargo build --release --locked -p onnxtore
    host="$(rustc -vV | sed -n 's/^host: //p')"
    dist="$(mktemp -d)"
    trap 'rm -rf "$dist"' EXIT
    cp "${CARGO_TARGET_DIR:-target}/release/onnxtore" "$dist/onnxtore-$tag-$host"
    # The runtimes of this very commit, not whatever is in the cache.
    "{{ just_executable() }}" --justfile "{{ justfile() }}" --set cache "$dist" runtime
    notes="onnxtore needs the runtimes: put the .bc files in ~/.cache/onnxtore, keeping their names."
    git push origin "refs/tags/$tag"
    gh release create "$tag" "$dist/onnxtore-$tag-$host" "$dist"/*.bc \
        --verify-tag --title "$tag" --notes "$notes" --generate-notes
