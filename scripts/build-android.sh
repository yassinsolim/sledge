#!/usr/bin/env bash
# Cross-compiles Sledge for Android arm64-v8a (NDK r27+, API 33) with the
# `android-arm64` CMake preset. Output: build-android/sledge
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/build-android.sh [options]

  --ndk PATH     Android NDK to use (default: $ANDROID_NDK_HOME, or the newest
                 NDK found in the Android SDK / Homebrew / Android Studio)
  --clean        delete build-android/ before configuring
  --no-tests     do not build the on-device test binaries
  -h, --help     show this help

Produces build-android/sledge: stripped, libc++ linked statically, no vendor
libraries needed at build time (OpenCL and Vulkan are loaded with dlopen).
Deploy it with scripts/deploy-adb.sh.
EOF
}

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$ROOT/build-android"
NDK=""
CLEAN=0
TESTS=ON

while [ $# -gt 0 ]; do
  case "$1" in
    --ndk)
      [ $# -ge 2 ] || { echo "error: --ndk needs a path" >&2; exit 2; }
      NDK="$2"
      shift 2
      ;;
    --ndk=*) NDK="${1#*=}"; shift ;;
    --clean) CLEAN=1; shift ;;
    --no-tests) TESTS=OFF; shift ;;
    -h | --help) usage; exit 0 ;;
    *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

for tool in cmake ninja; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "error: $tool not found in PATH" >&2
    exit 1
  fi
done

if [ -n "$NDK" ]; then
  NDK="${NDK%/}"
  if [ ! -f "$NDK/build/cmake/android.toolchain.cmake" ]; then
    echo "error: $NDK does not look like an Android NDK (no build/cmake/android.toolchain.cmake)" >&2
    exit 1
  fi
  # The compiler path is cached on first configure; switching NDKs needs a
  # fresh build directory.
  if [ -f "$BUILD_DIR/CMakeCache.txt" ]; then
    cached="$(sed -n 's/^SLEDGE_ANDROID_NDK:PATH=//p' "$BUILD_DIR/CMakeCache.txt")"
    if [ -n "$cached" ] && [ "$cached" != "$NDK" ]; then
      echo "NDK changed ($cached -> $NDK); reconfiguring from scratch"
      CLEAN=1
    fi
  fi
fi

if [ "$CLEAN" = 1 ]; then
  rm -rf "$BUILD_DIR"
fi

configure_args=(--preset android-arm64 "-DSLEDGE_BUILD_TESTS=$TESTS")
if [ -n "$NDK" ]; then
  configure_args+=("-DSLEDGE_ANDROID_NDK=$NDK")
fi

cd "$ROOT"
cmake "${configure_args[@]}"
cmake --build --preset android-arm64

bin="$BUILD_DIR/sledge"
if [ ! -x "$bin" ]; then
  echo "error: $bin was not produced" >&2
  exit 1
fi

size="$(wc -c <"$bin" | tr -d ' ')"
echo
echo "built $bin ($size bytes)"
if command -v file >/dev/null 2>&1; then
  file "$bin"
fi
echo "next: scripts/deploy-adb.sh   (or copy it into Termux, see README)"
