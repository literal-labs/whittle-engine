#!/bin/bash
# One-time setup on the Mac a tester's iPhone plugs into, for ios/iphone_bench.py (a few minutes):
#   - checks for Xcode (the full app, not just the command-line tools) and an Apple developer
#     account signed in to it (a free personal team works), and finds that team's id
#   - installs xcodegen with Homebrew
#   - with --with-llama-cpp, builds whittle-llama.cpp's llama-bench for iOS (Metal), so the phone also runs
#     the same model as a GGUF on llama.cpp, from the same app
#
#   ios/iphone_setup.sh                              # into ~/whittle-bench (shared with tools/device_bench)
#   ios/iphone_setup.sh --with-llama-cpp             # clones whittle-llama.cpp into ~/whittle-bench
#   ios/iphone_setup.sh --with-llama-cpp=DIR         # or builds the git checkout in DIR (any llama.cpp tree with
#                                                    # llama-bench, e.g. another fork to bench its own files)
#
# Licences: xcodegen MIT, llama.cpp MIT.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
ROOT=${WHITTLE_BENCH_DIR:-$HOME/whittle-bench}
LLAMA_REPO=${WHITTLE_LLAMA_REPO:-https://github.com/literal-labs/whittle-llama.cpp.git}
LLAMA=""
LLAMA_GIVEN=0
for arg in "$@"; do case $arg in
  --with-llama-cpp) LLAMA="$ROOT/whittle-llama.cpp" ;;
  --with-llama-cpp=*) LLAMA="${arg#*=}"; LLAMA="${LLAMA/#\~/$HOME}"; LLAMA_GIVEN=1 ;;
  *) echo "unknown argument $arg"; exit 2 ;;
esac; done
mkdir -p "$ROOT/models"

[ "$(uname -m)" = arm64 ] || { echo "needs an Apple-silicon Mac"; exit 1; }
xcodebuild -version >/dev/null 2>&1 || {
  echo "needs the full Xcode app (from the App Store), not just the command-line tools."
  echo "After installing it: sudo xcode-select -s /Applications/Xcode.app && open Xcode once to finish setup."
  exit 1; }
command -v brew >/dev/null || { echo "needs Homebrew (https://brew.sh)"; exit 1; }
command -v xcodegen >/dev/null || brew install xcodegen
command -v cmake >/dev/null || brew install cmake  # the image decoders (tools/build_image_libs.sh), and llama.cpp

echo "== Apple developer team"
TEAM=${WHITTLE_DEVELOPMENT_TEAM:-}
if [ -z "$TEAM" ]; then
  # The team id is the OU of the "Apple Development" signing certificate Xcode makes when an
  # account is signed in (Xcode > Settings > Accounts). A free personal team works.
  TEAM=$(security find-certificate -a -c "Apple Development" -p 2>/dev/null |
         openssl x509 -noout -subject 2>/dev/null | sed -n 's/.*OU *= *\([A-Z0-9]\{10\}\).*/\1/p' | head -1 || true)
fi
if [ -z "$TEAM" ]; then
  echo "No Apple Development certificate found. In Xcode: Settings > Accounts > add your Apple ID,"
  echo "then select the team and press 'Manage Certificates... > + > Apple Development'. Then run this again."
  exit 1
fi
echo "team $TEAM"

if [ -n "$LLAMA" ]; then
  echo "== llama-bench from $LLAMA, built for iOS (Metal), in $LLAMA/build-ios-metal"
  if [ ! -d "$LLAMA/.git" ]; then
    if [ "$LLAMA_GIVEN" = 1 ]; then  # never clone something else into a directory the tester named
      echo "$LLAMA is not a git checkout of llama.cpp: clone the tree you want there first (or give its full path)"
      exit 1
    fi
    git clone --branch whittle "$LLAMA_REPO" "$LLAMA"
  fi
  echo "   $(git -C "$LLAMA" remote get-url origin 2>/dev/null || echo '?') at $(git -C "$LLAMA" describe --tags --always 2>/dev/null)"
  LOG="$LLAMA/build-ios-metal.log"
  { cmake -S "$LLAMA" -B "$LLAMA/build-ios-metal" -G "Unix Makefiles" -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_ARCHITECTURES=arm64 \
      -DCMAKE_OSX_DEPLOYMENT_TARGET=17.0 -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_METAL=ON \
      -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_NATIVE=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_BLAS=OFF &&
    cmake --build "$LLAMA/build-ios-metal" -j --target llama-bench-impl; } > "$LOG" 2>&1 ||
    { tail -30 "$LOG"; echo "the iOS build of $LLAMA failed; the whole log is $LOG"; exit 1; }
  ls "$LLAMA/build-ios-metal/tools/llama-bench/libllama-bench-impl.a"
  ls "$ROOT"/models/*.gguf >/dev/null 2>&1 || echo "Put the model as a GGUF (whittle-9b-WTG2_0.gguf, from https://drive.google.com/drive/folders/17Owy1jgfvVtwyjFA9EaP9sbIVvAhDzlO) in $ROOT/models."
fi

# the WTG2_0 file (whittle-9b.whittlebin in downloads from before the formats were named), not WTG1_0 or vision
W=$(ls "$ROOT"/models/whittle-9b-WTG2_0.whittlebin 2>/dev/null || ls "$ROOT"/models/whittle-9b.whittlebin 2>/dev/null ||
    ls "$ROOT"/models/*.whittlebin 2>/dev/null | grep -v -i -e -dense -e wtg1_0 -e vision | head -1 || true)
echo
[ -n "$W" ] || { echo "Now put the Whittle model (whittle-9b-WTG2_0.whittlebin, from https://drive.google.com/drive/folders/17Owy1jgfvVtwyjFA9EaP9sbIVvAhDzlO) in $ROOT/models."; W="$ROOT/models/whittle-9b-WTG2_0.whittlebin"; }
echo "Next, with the iPhone plugged in by cable, unlocked, and prepared as in the README:"
echo "  python3 $HERE/iphone_bench.py --model $W"
