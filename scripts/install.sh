#!/usr/bin/env bash
# Installs Sledge with one command, on Android (Termux, no computer needed), Linux and macOS:
#
#   curl -fsSL https://raw.githubusercontent.com/yassinsolim/sledge/main/scripts/install.sh | bash
#
# It downloads the prebuilt binary for this machine from the latest GitHub release (sledge-android-arm64,
# sledge-linux-arm64, sledge-linux-x86_64 or sledge-darwin-arm64), or builds Sledge from source when the release has
# none for it or it does not run here. The binary goes to $PREFIX/bin in Termux and to ~/.local/bin elsewhere. In a
# terminal the first install then runs `sledge setup` and drops straight into the chat.
#
# Options (after `bash -s --` when piped):
#   --dir DIR       install into DIR (or set SLEDGE_INSTALL_DIR)
#   --from-source   build from source instead of downloading a prebuilt binary
#   --no-setup      install only: do not run `sledge setup` and the chat afterwards
#   -h, --help      show this help
set -euo pipefail

REPO_URL="https://github.com/yassinsolim/sledge.git"
RELEASE_URL="https://github.com/yassinsolim/sledge/releases/latest/download"
WORK=""  # a scratch directory for the download or the build, removed on the way out

say() { printf '%s\n' "$*"; }
warn() { printf 'warning: %s\n' "$*" >&2; }
die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}
have() { command -v "$1" >/dev/null 2>&1; }
cleanup() {
  if [ -n "$WORK" ]; then rm -rf "$WORK"; fi
}

usage() {
  cat <<'EOF'
Usage: install.sh [options]

  --dir DIR       install into DIR (default: $PREFIX/bin in Termux, ~/.local/bin elsewhere;
                  SLEDGE_INSTALL_DIR works too)
  --from-source   build from source instead of downloading a prebuilt binary
  --no-setup      install only: do not run `sledge setup` and the chat afterwards
  -h, --help      show this help

  curl -fsSL https://raw.githubusercontent.com/yassinsolim/sledge/main/scripts/install.sh | bash
  curl -fsSL https://raw.githubusercontent.com/yassinsolim/sledge/main/scripts/install.sh | bash -s -- --no-setup
EOF
}

is_termux() {
  case "${PREFIX:-}" in
    /data/data/*/files/usr) return 0 ;;
  esac
  [ -n "${TERMUX_VERSION:-}" ] && [ -n "${PREFIX:-}" ]
}

# "<os>-<arch>" as the release names its files: android-arm64 (Termux), linux-arm64, linux-x86_64, darwin-arm64.
# Empty when this is a system with no prebuilt binary.
detect_target() {
  local os arch kernel
  kernel="$(uname -s 2>/dev/null || true)"
  arch="$(uname -m 2>/dev/null || true)"
  case "$arch" in
    aarch64 | arm64) arch=arm64 ;;
    x86_64 | amd64) arch=x86_64 ;;
    *) return 0 ;;
  esac
  if is_termux || [ "$(uname -o 2>/dev/null || true)" = "Android" ]; then
    os=android
  else
    case "$kernel" in
      Linux) os=linux ;;
      Darwin) os=darwin ;;
      *) return 0 ;;
    esac
  fi
  printf '%s-%s' "$os" "$arch"
}

default_dir() {
  if is_termux && [ -n "${PREFIX:-}" ]; then
    printf '%s/bin' "$PREFIX"
  else
    printf '%s/.local/bin' "$HOME"
  fi
}

# Whether this shell can talk to a terminal even though its own input is the script being piped in.
have_tty() { (exec 3</dev/tty) 2>/dev/null; }

# True when Sledge has been set up on this machine already: a config file or a saved login exists.
is_configured() {
  local base="${XDG_CONFIG_HOME:-$HOME/.config}"
  [ -e "${SLEDGE_CONFIG:-$base/sledge/config.json}" ] || [ -e "${SLEDGE_AUTH:-$base/sledge/auth.json}" ]
}

# Prints what `$1 --version` says when it is a Sledge that runs on this machine.
sledge_runs() {
  local said
  said="$("$1" --version 2>&1)" || return 1
  case "$said" in
    sledge\ *) printf '%s' "$said" ;;
    *) return 1 ;;
  esac
}

download_prebuilt() {
  local target="$1" out="$2" url progress
  url="$RELEASE_URL/sledge-$target"
  say "Downloading $url"
  if [ -t 2 ]; then progress="--progress-bar"; else progress="-sS"; fi
  curl -fL "$progress" --retry 2 --connect-timeout 20 -o "$out" "$url"
}

# Compiler, cmake 3.22+ and git are what building needs. Termux installs them; elsewhere the missing ones are named.
check_build_tools() {
  if is_termux && have pkg; then
    say "Installing build tools with pkg (git cmake ninja clang)"
    pkg install -y git cmake ninja clang
  fi
  local missing="" cmake_version
  have git || missing="$missing git"
  have cmake || missing="$missing cmake"
  if ! have c++ && ! have clang++ && ! have g++; then missing="$missing a-C++-compiler"; fi
  if [ -n "$missing" ]; then
    printf 'error: building from source needs:%s\n' "$missing" >&2
    if [ "$(uname -s 2>/dev/null || true)" = "Darwin" ]; then
      say "       install them with: xcode-select --install  and  brew install cmake" >&2
    elif have apt-get; then
      say "       install them with: sudo apt-get install git cmake g++ ninja-build" >&2
    elif have dnf; then
      say "       install them with: sudo dnf install git cmake gcc-c++ ninja-build" >&2
    elif have pacman; then
      say "       install them with: sudo pacman -S git cmake gcc ninja" >&2
    fi
    exit 1
  fi
  cmake_version="$(cmake --version 2>/dev/null | awk 'NR == 1 { print $3 }')"
  if ! printf '%s\n' "$cmake_version" | awk -F. '{ exit !(($1 > 3) || ($1 == 3 && $2 >= 22)) }'; then
    die "cmake $cmake_version is too old: Sledge needs 3.22 or newer (pip install cmake, or your package manager's newer one)"
  fi
}

# Clones and builds Sledge; the binary ends up in $WORK/sledge.
build_from_source() {
  local jobs generator="" static_stl=""
  check_build_tools
  say "Building Sledge from source (this takes a few minutes)"
  git clone --depth 1 "$REPO_URL" "$WORK/src" || die "could not clone $REPO_URL"
  if have ninja; then generator="-GNinja"; fi
  # Termux ships libc++ as a shared library; link against it instead of a static copy.
  if is_termux; then static_stl="-DSLEDGE_STATIC_STL=OFF"; fi
  # shellcheck disable=SC2086
  cmake -S "$WORK/src" -B "$WORK/build" $generator -DCMAKE_BUILD_TYPE=Release -DSLEDGE_BUILD_TESTS=OFF $static_stl ||
    die "cmake could not configure the build"
  jobs="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 2)"
  # Half the cores keeps a fanless phone from heat-soaking during the build.
  if is_termux; then jobs=$(((jobs + 1) / 2)); fi
  cmake --build "$WORK/build" -j "$jobs" || die "the build failed"
  [ -x "$WORK/build/sledge" ] || die "the build did not produce a sledge binary"
  cp "$WORK/build/sledge" "$WORK/sledge"
}

main() {
  local dir="${SLEDGE_INSTALL_DIR:-}" from_source=0 no_setup=0
  while [ $# -gt 0 ]; do
    case "$1" in
      --dir)
        [ $# -ge 2 ] || die "--dir needs a directory"
        dir="$2"
        shift 2
        ;;
      --dir=*)
        dir="${1#*=}"
        shift
        ;;
      --from-source)
        from_source=1
        shift
        ;;
      --no-setup)
        no_setup=1
        shift
        ;;
      -h | --help)
        usage
        exit 0
        ;;
      *)
        usage >&2
        die "unknown option: $1"
        ;;
    esac
  done
  have curl || die "curl is needed (in Termux: pkg install curl)"
  [ -n "$dir" ] || dir="$(default_dir)"
  dir="${dir%/}"

  local target said="" installed=0
  WORK="$(mktemp -d "${TMPDIR:-/tmp}/sledge-install.XXXXXX")" || die "cannot create a temporary directory"
  trap cleanup EXIT

  target="$(detect_target)"
  if [ -n "$target" ]; then say "Sledge for $target"; else say "No prebuilt Sledge for $(uname -s)/$(uname -m)"; fi

  if [ "$from_source" = 0 ] && [ -n "$target" ]; then
    if download_prebuilt "$target" "$WORK/sledge"; then
      chmod 755 "$WORK/sledge"
      if said="$(sledge_runs "$WORK/sledge")"; then
        installed=1
      else
        warn "the downloaded binary does not run here; building from source instead"
      fi
    else
      warn "no prebuilt binary for $target in the latest release; building from source instead"
    fi
  fi
  if [ "$installed" = 0 ]; then
    build_from_source
    said="$(sledge_runs "$WORK/sledge")" || die "the sledge binary that was built does not run"
  fi

  mkdir -p "$dir" || die "cannot create $dir"
  cp "$WORK/sledge" "$dir/sledge.new.$$" || die "cannot write to $dir"
  chmod 755 "$dir/sledge.new.$$"
  mv -f "$dir/sledge.new.$$" "$dir/sledge"
  say ""
  say "Installed $said"
  say "  $dir/sledge"
  case ":$PATH:" in
    *":$dir:"*) ;;
    *) say "  $dir is not on your PATH: add  export PATH=\"$dir:\$PATH\"  to your shell profile" ;;
  esac
  cleanup
  trap - EXIT

  local bin="$dir/sledge"
  if [ "$no_setup" = 1 ] || ! have_tty; then
    say ""
    say "Next: run  sledge  (it starts with a guided setup, then the chat)"
    return 0
  fi
  if is_configured; then
    say ""
    say "Sledge is already set up here: run  sledge  to chat, or  sledge setup  to change the settings."
    return 0
  fi
  say ""
  if "$bin" setup </dev/tty; then
    exec "$bin" </dev/tty
  fi
  say ""
  say "Setup did not finish. Run  sledge setup  to try again, or  sledge  to start chatting."
}

# Everything is read before anything runs: a download that is cut off halfway cannot run half a script.
main "$@"
