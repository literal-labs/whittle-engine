#!/bin/sh
# Set up this Mac for tools/mlx_bench/mlx_bench.py: a virtual environment with the pinned mlx and mlx-lm,
# and macmon (power and GPU temperature, from Homebrew). Safe to run again.
#   tools/mlx_bench/setup.sh [--swift] [--vision] [VENV]      (default $WHITTLE_HOME/venv-mlx, ~/.whittle/venv-mlx)
# --swift also builds MLX Swift's bench binary (mlx_swift/, for mlx_bench.py --runtime swift): needs Xcode.
# --vision also installs mlx-vlm, for images on an MLX folder with its vision tower (tools/vision_bench.py ... mlx).
set -e
cd "$(dirname "$0")/../.."
. tools/whittle_paths.sh
SWIFT=""; VISION=""
while :; do
  case "$1" in
    --swift) SWIFT=1; shift ;;
    --vision) VISION=1; shift ;;
    *) break ;;
  esac
done
VENV="${1:-$WHITTLE_HOME/venv-mlx}"

[ "$(uname -s)/$(uname -m)" = "Darwin/arm64" ] || { echo "needs an Apple-silicon Mac"; exit 1; }
# mlx-lm 0.32 needs python 3.11 or newer; the Xcode command-line tools' python3 is older
PY=""
for p in python3.14 python3.13 python3.12 python3.11 $(ls /opt/homebrew/bin/python3.* /usr/local/bin/python3.* 2>/dev/null | grep -E '/python3\.[0-9]+$' | sort -rV) python3; do
  if command -v "$p" >/dev/null && "$p" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then PY="$p"; break; fi
done
[ -n "$PY" ] || { echo "needs python 3.11 or newer: brew install python@3.12, then run this again"; exit 1; }
# macmon: the pinned copy tools/mac_energy/setup.sh fetches, else Homebrew's
if [ -x "$WHITTLE_HOME/bin/macmon" ]; then :
elif command -v brew >/dev/null; then command -v macmon >/dev/null || brew install macmon
else echo "no Homebrew: the bench runs without energy and cool-down (https://brew.sh, then brew install macmon)"; fi

[ -x "$VENV/bin/python" ] || "$PY" -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q -r tools/mlx_bench/requirements.txt
[ -n "$VISION" ] && "$VENV/bin/pip" install -q -r tools/mlx_bench/requirements-vision.txt
mkdir -p "$WHITTLE_MODELS"
if [ -n "$SWIFT" ]; then
  xcodebuild -version >/dev/null 2>&1 || { echo "--swift needs Xcode (the App Store's, not only the command-line tools): install it, open it once, then run this again"; exit 1; }
  echo "building mlx_swift/ (MLX Swift and its Metal kernels: a few minutes; log in mlx_swift/build.log) ..."
  (cd mlx_swift && xcodebuild -scheme whittle-mlx-bench -destination 'platform=macOS,arch=arm64' -configuration Release \
      -derivedDataPath .build -skipMacroValidation -skipPackagePluginValidation build > build.log 2>&1) \
    || { tail -30 mlx_swift/build.log; echo "the MLX Swift build failed: see mlx_swift/build.log"; exit 1; }
  echo "built mlx_swift/.build/Build/Products/Release/whittle-mlx-bench"
fi
echo
echo "Ready. Whittle 9B is gated: open https://huggingface.co/literal-labs/whittle-9b-mlx, accept the licence,"
echo "log in once with hf auth login, then download the MLX folder:"
echo "  hf download literal-labs/whittle-9b-mlx --local-dir $WHITTLE_MODELS/whittle-9b-mlx"
echo "then:"
echo "  $VENV/bin/python tools/mlx_bench/mlx_bench.py --model $WHITTLE_MODELS/whittle-9b-mlx --smoke    # minutes"
echo "  $VENV/bin/python tools/mlx_bench/mlx_bench.py --model $WHITTLE_MODELS/whittle-9b-mlx            # on mains, 5-10 min on an M5"
[ -n "$SWIFT" ] && echo "  $VENV/bin/python tools/mlx_bench/mlx_bench.py --model $WHITTLE_MODELS/whittle-9b-mlx --runtime swift   # MLX Swift"
[ -n "$VISION" ] && echo "  $VENV/bin/python tools/vision_bench.py --name whittle_mlx mlx $WHITTLE_MODELS/whittle-9b-mlx   # images, mlx-vlm"
true
