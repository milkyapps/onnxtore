#!/bin/sh
# Installs onnxtore and its generic runtime from the latest GitHub release, or
# removes them; `onnxtore pull` downloads the runtimes of models. It says what it is going to do and asks before doing any of it.
#
#   sh install.sh                install
#   sh install.sh --uninstall    remove everything
#
# ONNXTORE_BIN_DIR chooses where the program goes (default: /usr/local/bin); give
# the same value to --uninstall.
set -eu

REPO="milkyapps/onnxtore"
API="https://api.github.com/repos/$REPO/releases/latest"
DOWNLOADS="https://github.com/$REPO/releases/download/"
BIN_DIR="${ONNXTORE_BIN_DIR:-/usr/local/bin}"
TMP=""

say() { printf '%s\n' "$*"; }
fail() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

cleanup() {
    if [ -n "$TMP" ]; then rm -rf "$TMP"; fi
}

usage() {
    say "usage: sh install.sh [--uninstall]"
    say "  ONNXTORE_BIN_DIR  where the program goes (default: /usr/local/bin)"
}

# Asks on the terminal, so that it works when the script is piped into `sh`.
confirm() {
    if ! (: < /dev/tty) 2> /dev/null; then
        fail "there is no terminal to confirm on; nothing was changed"
    fi
    printf '%s [y/N] ' "$1" > /dev/tty
    answer=""
    read -r answer < /dev/tty || true
    case "$answer" in
        y | Y | yes | YES) ;;
        *)
            say "Aborted; nothing was changed."
            exit 1
            ;;
    esac
}

# Whether changing what is in folder $1, or creating it, takes more rights.
needs_sudo() {
    folder="$1"
    while [ ! -e "$folder" ]; do
        folder="$(dirname "$folder")"
    done
    [ ! -w "$folder" ]
}

sudo_notice() {
    command -v sudo > /dev/null 2>&1 || fail "$1 is not writable and there is no sudo"
    say ""
    say "NOTE: $1 is not writable by you, so sudo is needed for it."
    say "      You may be asked for your password."
}

human() {
    awk -v n="$1" 'BEGIN {
        if (n >= 1048576) printf "%.1f MB", n / 1048576
        else if (n >= 1024) printf "%.1f KB", n / 1024
        else printf "%d B", n
    }'
}

# The target triple the release's files are named with.
target() {
    case "$(uname -s)/$(uname -m)" in
        Darwin/arm64) say aarch64-apple-darwin ;;
        Darwin/x86_64) say x86_64-apple-darwin ;;
        Linux/x86_64) say x86_64-unknown-linux-gnu ;;
        Linux/aarch64 | Linux/arm64) say aarch64-unknown-linux-gnu ;;
        *) fail "unsupported system: $(uname -s) $(uname -m)" ;;
    esac
}

# One line per file of the release's JSON in $1: name, size, URL, digest.
assets() {
    tr '{},' '\n\n\n' < "$1" | awk '
        function value(line) {
            sub(/^[^:]*:[ \t]*/, "", line)
            sub(/[ \t\r\]]*$/, "", line)
            gsub(/^"|"$/, "", line)
            return line
        }
        /^[ \t]*"name"[ \t]*:/ { name = value($0) }
        /^[ \t]*"size"[ \t]*:/ { size = value($0) }
        /^[ \t]*"digest"[ \t]*:/ { digest = value($0) }
        /^[ \t]*"browser_download_url"[ \t]*:/ {
            print name "\t" size "\t" value($0) "\t" (digest == "" ? "null" : digest)
            digest = ""
        }'
}

# Fails if file $1 is not what the digest $2, `sha256:<hex>`, says.
verify() {
    case "$2" in
        sha256:*) ;;
        *) return 0 ;;
    esac
    if command -v sha256sum > /dev/null 2>&1; then
        sum="$(sha256sum "$1" | cut -d ' ' -f 1)"
    elif command -v shasum > /dev/null 2>&1; then
        sum="$(shasum -a 256 "$1" | cut -d ' ' -f 1)"
    else
        say "warning: no sha256sum or shasum; $(basename "$1") is not verified"
        return 0
    fi
    [ "sha256:$sum" = "$2" ] || fail "$(basename "$1") does not match its checksum"
}

install_onnxtore() {
    command -v curl > /dev/null 2>&1 || fail "curl is needed"
    triple="$(target)"
    TMP="$(mktemp -d)"

    say "Looking for the latest release of $REPO..."
    curl -fsSL -H 'Accept: application/vnd.github+json' -o "$TMP/release.json" "$API" ||
        fail "no release could be read from $API"
    tag="$(tr '{},' '\n\n\n' < "$TMP/release.json" |
        sed -n 's/^[[:space:]]*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' |
        head -n 1)"
    [ -n "$tag" ] || fail "the release has no tag"

    # The program and the generic runtime for this machine, with where each goes.
    program="onnxtore-$tag-$triple"
    : > "$TMP/plan"
    tab="$(printf '\t')"
    assets "$TMP/release.json" > "$TMP/assets"
    while IFS="$tab" read -r name size url digest; do
        case "$name" in
            "$program") to="$BIN_DIR/onnxtore" ;;
            "runtime-$triple.bc") to="$CACHE/$name" ;;
            *) continue ;;
        esac
        # These come from the network and name files: take only what is expected.
        case "$name" in
            *[!A-Za-z0-9._+-]*) fail "unexpected file name in the release: $name" ;;
        esac
        case "$url" in
            "$DOWNLOADS"*) ;;
            *) fail "unexpected download URL in the release: $url" ;;
        esac
        case "$size" in
            '' | *[!0-9]*) fail "unexpected size of $name in the release" ;;
        esac
        printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$size" "$url" "$digest" "$to" >> "$TMP/plan"
    done < "$TMP/assets"

    grep -q "^onnxtore-" "$TMP/plan" || fail "release $tag has no program for $triple"
    grep -q "^runtime" "$TMP/plan" || fail "release $tag has no runtime for $triple"

    say ""
    say "onnxtore $tag for $triple. These files will be downloaded:"
    total=0
    while IFS="$tab" read -r name size url digest to; do
        say ""
        say "  from  $url"
        say "  to    $to"
        say "  size  $(human "$size")"
        if [ -e "$to" ]; then say "        (replaces the file already there)"; fi
        total=$((total + size))
    done < "$TMP/plan"
    say ""
    say "Total download: $(human "$total")"

    sudo_bin=""
    if needs_sudo "$BIN_DIR"; then
        sudo_notice "$BIN_DIR"
        sudo_bin="sudo"
    fi
    sudo_cache=""
    if needs_sudo "$CACHE"; then
        sudo_notice "$CACHE"
        sudo_cache="sudo"
    fi
    say ""
    confirm "Download and install?"

    # Everything is downloaded and checked before anything is installed.
    while IFS="$tab" read -r name size url digest to; do
        say "Downloading $name ($(human "$size"))"
        curl -fL --progress-bar -o "$TMP/$name" "$url" || fail "could not download $url"
        verify "$TMP/$name" "$digest"
    done < "$TMP/plan"

    # The plan is read from another descriptor, which leaves sudo its input.
    while IFS="$tab" read -r name size url digest to <&3; do
        case "$to" in
            "$BIN_DIR/onnxtore") sudo="$sudo_bin" mode=755 ;;
            *) sudo="$sudo_cache" mode=644 ;;
        esac
        # $sudo is `sudo` or nothing, so it is left unquoted.
        $sudo mkdir -p "$(dirname "$to")"
        $sudo cp "$TMP/$name" "$to.new"
        $sudo chmod "$mode" "$to.new"
        $sudo mv -f "$to.new" "$to"
        say "Installed $to"
    done 3< "$TMP/plan"

    say ""
    say "Installed. Checking what onnxtore needs..."
    say ""
    run_check "$BIN_DIR/onnxtore"
    case ":$PATH:" in
        *":$BIN_DIR:"*) ;;
        *) say "$BIN_DIR is not on your PATH; add it to run \`onnxtore\`." ;;
    esac
}

# Has the installed program check this machine. The files are installed whatever
# it finds, so nothing here fails the installation.
run_check() {
    if ! "$1" --version > /dev/null 2>&1 < /dev/null; then
        say "warning: $1 does not start on this system:"
        "$1" --version < /dev/null 2>&1 | sed 's/^/  /' || true
        say "See https://github.com/$REPO#requirements"
    elif "$1" check --help > /dev/null 2>&1 < /dev/null; then
        "$1" check < /dev/null || true
    else
        say "This release cannot check it. onnxtore needs a C toolchain to link models:"
        say "https://github.com/$REPO#requirements"
    fi
}

uninstall_onnxtore() {
    program="$BIN_DIR/onnxtore"
    found_program=""
    found_cache=""
    if [ -e "$program" ] || [ -L "$program" ]; then found_program=yes; fi
    if [ -e "$CACHE" ] || [ -L "$CACHE" ]; then found_cache=yes; fi
    if [ -z "$found_program$found_cache" ]; then
        say "Nothing to remove: neither $program nor $CACHE exists."
        return 0
    fi

    sudo_bin=""
    sudo_cache=""
    if [ -n "$found_program" ] && needs_sudo "$BIN_DIR"; then sudo_bin="sudo "; fi
    # Removing the folder takes rights on it and on the one holding it.
    if [ -n "$found_cache" ] && { needs_sudo "$CACHE" || needs_sudo "$(dirname "$CACHE")"; }; then
        sudo_cache="sudo "
    fi

    say "These commands will be run:"
    say ""
    if [ -n "$found_program" ]; then say "  ${sudo_bin}rm -f \"$program\""; fi
    if [ -n "$found_cache" ]; then
        say "  ${sudo_cache}rm -rf \"$CACHE\""
        say ""
        size="$(du -sh "$CACHE" 2> /dev/null | cut -f 1)"
        say "$CACHE (${size:-unknown size}) holds EVERYTHING onnxtore made or"
        say "downloaded, including models and compiled programs. It contains:"
        ls -A "$CACHE" 2> /dev/null | sed 's/^/  /'
    fi
    if [ -n "$sudo_bin" ]; then sudo_notice "$BIN_DIR"; fi
    if [ -n "$sudo_cache" ]; then sudo_notice "$CACHE"; fi
    say ""
    confirm "Remove them? This cannot be undone."

    if [ -n "$found_program" ]; then ${sudo_bin} rm -f "$program"; fi
    if [ -n "$found_cache" ]; then ${sudo_cache} rm -rf "$CACHE"; fi
    say "onnxtore was removed."
}

main() {
    action=install
    for argument in "$@"; do
        case "$argument" in
            --uninstall) action=uninstall ;;
            -h | --help)
                usage
                return 0
                ;;
            *)
                usage >&2
                fail "unknown option: $argument"
                ;;
        esac
    done

    # Under sudo, HOME may be root's, or the cache would end up owned by root.
    if [ "$(id -u)" = 0 ] && [ -n "${SUDO_USER:-}" ]; then
        fail "run this without sudo; it asks for it where it is needed"
    fi
    case "${HOME:-}" in
        /?*) ;;
        *) fail "HOME is not set to a folder" ;;
    esac
    case "$BIN_DIR" in
        /*) ;;
        *) fail "ONNXTORE_BIN_DIR must be an absolute path" ;;
    esac
    # Where onnxtore itself looks for everything.
    CACHE="$HOME/.cache/onnxtore"

    trap cleanup EXIT
    trap 'exit 130' INT TERM
    "${action}_onnxtore"
}

# All of it is read before any of it runs, in case a download of it is cut short.
main "$@"
