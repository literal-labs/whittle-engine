#!/bin/sh
# Set up this Mac for tools/mlx_bench/mlx_bench.py: a virtual environment with the pinned mlx and mlx-lm,
# and macmon (power and GPU temperature, from Homebrew). Safe to run again.
#   tools/mlx_bench/setup.sh [VENV]      (default ~/whittle-bench/venv-mlx)
set -e
cd "$(dirname "$0")/../.."
VENV="${1:-$HOME/whittle-bench/venv-mlx}"

[ "$(uname -s)/$(uname -m)" = "Darwin/arm64" ] || { echo "needs an Apple-silicon Mac"; exit 1; }
# mlx-lm 0.32 needs python 3.11 or newer; the Xcode command-line tools' python3 is older
PY=""
for p in python3.14 python3.13 python3.12 python3.11 $(ls /opt/homebrew/bin/python3.* /usr/local/bin/python3.* 2>/dev/null | grep -E '/python3\.[0-9]+$' | sort -rV) python3; do
  if command -v "$p" >/dev/null && "$p" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then PY="$p"; break; fi
done
[ -n "$PY" ] || { echo "needs python 3.11 or newer: brew install python@3.12, then run this again"; exit 1; }
if command -v brew >/dev/null; then command -v macmon >/dev/null || brew install macmon
else echo "no Homebrew: the bench runs without energy and cool-down (https://brew.sh, then brew install macmon)"; fi

[ -x "$VENV/bin/python" ] || "$PY" -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q -r tools/mlx_bench/requirements.txt
mkdir -p "$HOME/whittle-bench/models"
echo
echo "Ready. Put the whittle-9b-mlx folder (from https://drive.google.com/drive/folders/17Owy1jgfvVtwyjFA9EaP9sbIVvAhDzlO)"
echo "in ~/whittle-bench/models/ and check it (cd ~/whittle-bench/models/whittle-9b-mlx && shasum -a 256 -c SHA256SUMS), then:"
echo "  $VENV/bin/python tools/mlx_bench/mlx_bench.py --model ~/whittle-bench/models/whittle-9b-mlx --smoke    # minutes"
echo "  $VENV/bin/python tools/mlx_bench/mlx_bench.py --model ~/whittle-bench/models/whittle-9b-mlx            # on mains, 5-10 min on an M5"
