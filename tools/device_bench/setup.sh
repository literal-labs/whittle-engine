#!/bin/sh
# Set up this Mac for tools/device_bench/tg_device_bench.py: the Xcode command-line tools, macmon (power and
# GPU temperature, from Homebrew), and tg_cli / tg_server. Safe to run again.
set -e
cd "$(dirname "$0")/../.."

[ "$(uname -s)/$(uname -m)" = "Darwin/arm64" ] || { echo "needs an Apple-silicon Mac"; exit 1; }
xcode-select -p >/dev/null 2>&1 || { echo "needs the Xcode command-line tools: xcode-select --install, then run this again"; exit 1; }
command -v brew >/dev/null || { echo "needs Homebrew (https://brew.sh)"; exit 1; }
command -v macmon >/dev/null || brew install macmon
command -v python3 >/dev/null || { echo "needs python3 (it comes with the command-line tools)"; exit 1; }

make -j"$(sysctl -n hw.ncpu)" tg_cli tg_server
mkdir -p "$HOME/whittle-bench/models"
echo
echo "Ready. Put the model (whittle-9b-WTG2_0.whittlebin, from https://drive.google.com/drive/folders/17Owy1jgfvVtwyjFA9EaP9sbIVvAhDzlO) in ~/whittle-bench/models/, then:"
echo "  python3 tools/device_bench/tg_device_bench.py --model ~/whittle-bench/models/whittle-9b-WTG2_0.whittlebin --only parity   # check: two minutes, no numbers"
echo "  python3 tools/device_bench/tg_device_bench.py --model ~/whittle-bench/models/whittle-9b-WTG2_0.whittlebin --lookup 8      # measure: on mains, 25-35 min on an M5"
