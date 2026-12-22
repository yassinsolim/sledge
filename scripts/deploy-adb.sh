#!/usr/bin/env bash
# Pushes the Android build to a device over adb and checks that it runs.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/deploy-adb.sh [options]

  -s, --serial SERIAL   device to use when several are attached (default: $ANDROID_SERIAL)
  --build               run scripts/build-android.sh first
  --dest DIR            install directory on the device (default: /data/local/tmp)
  --tests               also push the unit test binaries and run them on the device
  --sdcard              also copy the binary to /sdcard/Download/sledge so Termux can
                        install it: bash scripts/install-termux.sh --binary /sdcard/Download/sledge
  --forward [PORT]      forward 127.0.0.1:PORT on this computer to the device (default 8787),
                        for opening `sledge serve` from a desktop browser
  -h, --help            show this help

After deploying:
  adb shell /data/local/tmp/sledge probe
  adb shell -t /data/local/tmp/sledge chat
EOF
}

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$ROOT/build-android"
SERIAL="${ANDROID_SERIAL:-}"
DEST="/data/local/tmp"
BUILD=0
TESTS=0
SDCARD=0
FORWARD=""

need_value() {
  if [ "$2" -lt 2 ]; then
    echo "error: $1 needs a value" >&2
    exit 2
  fi
}

while [ $# -gt 0 ]; do
  case "$1" in
    -s | --serial) need_value "$1" $#; SERIAL="$2"; shift 2 ;;
    --serial=*) SERIAL="${1#*=}"; shift ;;
    --dest) need_value "$1" $#; DEST="${2%/}"; shift 2 ;;
    --dest=*) DEST="${1#*=}"; DEST="${DEST%/}"; shift ;;
    --build) BUILD=1; shift ;;
    --tests) TESTS=1; shift ;;
    --sdcard) SDCARD=1; shift ;;
    --forward)
      if [ $# -ge 2 ] && [[ "$2" =~ ^[0-9]+$ ]]; then
        FORWARD="$2"
        shift 2
      else
        FORWARD=8787
        shift
      fi
      ;;
    --forward=*) FORWARD="${1#*=}"; shift ;;
    -h | --help) usage; exit 0 ;;
    *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ -n "$FORWARD" ] && ! [[ "$FORWARD" =~ ^[0-9]+$ ]]; then
  echo "error: --forward expects a port number" >&2
  exit 2
fi

if ! command -v adb >/dev/null 2>&1; then
  echo "error: adb not found in PATH (Android SDK platform-tools)" >&2
  exit 1
fi

ADB=(adb)
if [ -n "$SERIAL" ]; then
  ADB+=(-s "$SERIAL")
fi

if [ "$BUILD" = 1 ]; then
  if [ "$TESTS" = 1 ]; then
    "$ROOT/scripts/build-android.sh"
  else
    "$ROOT/scripts/build-android.sh" --no-tests
  fi
fi

BIN="$BUILD_DIR/sledge"
if [ ! -x "$BIN" ]; then
  echo "error: $BIN not found; run scripts/build-android.sh or pass --build" >&2
  exit 1
fi

state="$("${ADB[@]}" get-state 2>&1 || true)"
if [ "$state" != "device" ]; then
  echo "error: no device ready: $state" >&2
  echo "       check \`adb devices\`; pass --serial when several devices are attached" >&2
  exit 1
fi

abi="$("${ADB[@]}" shell getprop ro.product.cpu.abi | tr -d '\r')"
if [ "$abi" != "arm64-v8a" ]; then
  echo "warning: device ABI is '$abi'; this build targets arm64-v8a" >&2
fi
model="$("${ADB[@]}" shell getprop ro.product.model | tr -d '\r')"
sdk="$("${ADB[@]}" shell getprop ro.build.version.sdk | tr -d '\r')"
echo "device: $model (API $sdk, $abi)"

"${ADB[@]}" shell mkdir -p "$DEST"
"${ADB[@]}" push "$BIN" "$DEST/sledge"
"${ADB[@]}" shell chmod 755 "$DEST/sledge"
"${ADB[@]}" shell "$DEST/sledge" version

if [ "$TESTS" = 1 ]; then
  tests=(test_json test_parsers test_net test_omp_features)
  for t in "${tests[@]}"; do
    if [ ! -x "$BUILD_DIR/$t" ]; then
      echo "error: $BUILD_DIR/$t not found; rebuild without --no-tests" >&2
      exit 1
    fi
  done
  remote_tests="$DEST/sledge-tests"
  "${ADB[@]}" shell mkdir -p "$remote_tests"
  for t in "${tests[@]}"; do
    "${ADB[@]}" push "$BUILD_DIR/$t" "$remote_tests/$t" >/dev/null
  done
  echo "running unit tests on the device..."
  "${ADB[@]}" shell "cd $remote_tests && chmod 755 test_* && ./test_json && ./test_parsers && ./test_net && ./test_omp_features"
fi

if [ "$SDCARD" = 1 ]; then
  "${ADB[@]}" push "$BIN" /sdcard/Download/sledge
  echo "in Termux: bash scripts/install-termux.sh --binary /sdcard/Download/sledge"
fi

if [ -n "$FORWARD" ]; then
  "${ADB[@]}" forward "tcp:$FORWARD" "tcp:$FORWARD"
  echo "forwarding 127.0.0.1:$FORWARD -> device:$FORWARD"
  echo "start the dashboard with: adb shell $DEST/sledge serve --port $FORWARD"
  echo "then open the printed http://127.0.0.1:$FORWARD/#token=... URL on this computer"
fi

echo
echo "installed $DEST/sledge"
echo "  adb shell $DEST/sledge probe"
echo "  adb shell -t $DEST/sledge chat"
