#!/usr/bin/env bash
# Installs Sledge inside Termux, on the device itself: builds it from source
# with Termux's clang, or installs a prebuilt arm64 binary. Optionally sets up
# Shizuku's `rish` so device tools get shell-level (uid 2000) access without root.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash scripts/install-termux.sh [options]

  --binary PATH   install a prebuilt binary instead of building (for example one
                  pushed with `scripts/deploy-adb.sh --sdcard` to /sdcard/Download/sledge)
  --src DIR       source checkout to build (default: the checkout this script is in,
                  otherwise a fresh clone in ~/sledge)
  --rish DIR      install Shizuku's exported `rish` and `rish_shizuku.dex` from DIR
                  (Shizuku > "Use Shizuku in terminal apps" > "Export files")
  --skip-tests    do not run the unit tests after building
  --no-deps       do not run `pkg install`
  -h, --help      show this help
EOF
}

case "${PREFIX:-}" in
  /data/data/*/files/usr) ;;
  *)
    echo "error: run this inside Termux (PREFIX is '${PREFIX:-unset}')" >&2
    exit 1
    ;;
esac

TERMUX_PKG="$(printf '%s' "$PREFIX" | sed -n 's#^/data/data/\([^/]*\)/files/usr$#\1#p')"
TERMUX_PKG="${TERMUX_PKG:-com.termux}"

SCRIPT_PATH="${BASH_SOURCE[0]:-$0}"
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" 2>/dev/null && pwd)" || SCRIPT_DIR="$PWD"
REPO_URL="https://github.com/yassinsolim/sledge.git"
BINARY=""
SRC=""
RISH_DIR=""
TESTS=1
DEPS=1

need_value() {
  if [ "$2" -lt 2 ]; then
    echo "error: $1 needs a value" >&2
    exit 2
  fi
}

while [ $# -gt 0 ]; do
  case "$1" in
    --binary) need_value "$1" $#; BINARY="$2"; shift 2 ;;
    --binary=*) BINARY="${1#*=}"; shift ;;
    --src) need_value "$1" $#; SRC="$2"; shift 2 ;;
    --src=*) SRC="${1#*=}"; shift ;;
    --rish) need_value "$1" $#; RISH_DIR="$2"; shift 2 ;;
    --rish=*) RISH_DIR="${1#*=}"; shift ;;
    --skip-tests) TESTS=0; shift ;;
    --no-deps) DEPS=0; shift ;;
    -h | --help) usage; exit 0 ;;
    *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

storage_hint() {
  echo "       if this is shared storage, run termux-setup-storage and allow file access first" >&2
}

if [ "$DEPS" = 1 ]; then
  # curl carries HTTPS requests to frontier model APIs.
  packages=(curl)
  if [ -z "$BINARY" ]; then
    packages+=(clang cmake ninja git)
  fi
  pkg install -y "${packages[@]}"
fi

mkdir -p "$PREFIX/bin"

if [ -n "$BINARY" ]; then
  if [ ! -r "$BINARY" ]; then
    echo "error: cannot read $BINARY" >&2
    storage_hint
    exit 1
  fi
  cp "$BINARY" "$PREFIX/bin/sledge.new"
  chmod 755 "$PREFIX/bin/sledge.new"
  mv -f "$PREFIX/bin/sledge.new" "$PREFIX/bin/sledge"
else
  if [ -z "$SRC" ]; then
    if [ -f "$SCRIPT_DIR/../CMakeLists.txt" ] && grep -q "project(sledge" "$SCRIPT_DIR/../CMakeLists.txt"; then
      SRC="$(cd "$SCRIPT_DIR/.." && pwd)"
    else
      SRC="$HOME/sledge"
      if [ ! -d "$SRC/.git" ]; then
        git clone --depth 1 "$REPO_URL" "$SRC"
      fi
    fi
  fi
  if [ ! -f "$SRC/CMakeLists.txt" ]; then
    echo "error: $SRC is not a Sledge source checkout" >&2
    exit 1
  fi
  build_dir="$SRC/build-termux"
  if [ "$TESTS" = 1 ]; then build_tests=ON; else build_tests=OFF; fi
  # Termux ships libc++ as a shared library; link against it instead of a static copy.
  cmake -S "$SRC" -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DSLEDGE_STATIC_STL=OFF \
    -DSLEDGE_BUILD_TESTS="$build_tests"
  # Half the cores keeps a fanless phone from heat-soaking during the build.
  jobs="$(nproc 2>/dev/null || echo 4)"
  jobs=$(((jobs + 1) / 2))
  cmake --build "$build_dir" -j "$jobs"
  if [ "$TESTS" = 1 ]; then
    ctest --test-dir "$build_dir" --output-on-failure
  fi
  cp "$build_dir/sledge" "$PREFIX/bin/sledge.new"
  chmod 755 "$PREFIX/bin/sledge.new"
  mv -f "$PREFIX/bin/sledge.new" "$PREFIX/bin/sledge"
fi

echo
"$PREFIX/bin/sledge" version

if [ -n "$RISH_DIR" ]; then
  RISH_DIR="${RISH_DIR%/}"
  for f in rish rish_shizuku.dex; do
    if [ ! -r "$RISH_DIR/$f" ]; then
      echo "error: $RISH_DIR/$f not found (export both files from the Shizuku app)" >&2
      storage_hint
      exit 1
    fi
  done
  # Both files must sit in the same private directory: rish loads the dex from
  # its own folder, and Android 14+ refuses to load a writable dex.
  rm -f "$PREFIX/bin/rish_shizuku.dex"
  cp "$RISH_DIR/rish_shizuku.dex" "$PREFIX/bin/rish_shizuku.dex"
  chmod 400 "$PREFIX/bin/rish_shizuku.dex"
  sed "s/RISH_APPLICATION_ID=\"PKG\"/RISH_APPLICATION_ID=\"$TERMUX_PKG\"/" "$RISH_DIR/rish" >"$PREFIX/bin/rish"
  chmod 700 "$PREFIX/bin/rish"
  echo "installed rish for $TERMUX_PKG in $PREFIX/bin"
fi

config_path="${SLEDGE_CONFIG:-${XDG_CONFIG_HOME:-$HOME/.config}/sledge/config.json}"
if [ ! -f "$config_path" ]; then
  "$PREFIX/bin/sledge" config init
fi

echo
if command -v rish >/dev/null 2>&1; then
  echo "checking Shizuku (approve the Termux request in Shizuku if it appears)..."
  if id_out="$(rish -c id 2>&1)" && printf '%s' "$id_out" | grep -q "uid=2000"; then
    echo "rish works: device tools run with shell (uid 2000) access"
  else
    echo "rish is installed but not working yet: ${id_out:-no output}"
    echo "start Shizuku and allow Termux, then run: rish -c id"
  fi
else
  echo "Shizuku's rish is not installed: device tools run with Termux's app permissions,"
  echo "which hides most of /sys, dumpsys and perfetto. See docs/shizuku-setup.md."
fi

cat <<EOF

Sledge is installed. Try:
  sledge probe
  sledge thermals --duration 20
  sledge chat
Model settings: $config_path
EOF
