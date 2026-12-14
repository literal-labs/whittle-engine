#!/bin/sh
# Set up this Mac for tools/device_bench/tg_device_bench.py: the Xcode command-line tools, macmon (power and
# GPU temperature, from Homebrew), and tg_cli / tg_server. Safe to run again.
set -e
cd "$(dirname "$0")/../.."
. tools/whittle_paths.sh

[ "$(uname -s)/$(uname -m)" = "Darwin/arm64" ] || { echo "needs an Apple-silicon Mac"; exit 1; }
xcode-select -p >/dev/null 2>&1 || { echo "needs the Xcode command-line tools: xcode-select --install, then run this again"; exit 1; }
command -v brew >/dev/null || { echo "needs Homebrew (https://brew.sh)"; exit 1; }
command -v macmon >/dev/null || brew install macmon
command -v python3 >/dev/null || { echo "needs python3 (it comes with the command-line tools)"; exit 1; }

make -j"$(sysctl -n hw.ncpu)" tg_cli tg_server
mkdir -p "$WHITTLE_MODELS"
echo
echo "Ready. Whittle 9B is gated: open https://huggingface.co/literal-labs/whittle-9b, accept the licence and"
echo "log in once with hf auth login. Then download the model into $WHITTLE_MODELS:"
echo "  hf download literal-labs/whittle-9b config.json whittle-9b-WTG2_0.whittlebin SHA256SUMS --local-dir $WHITTLE_MODELS"
echo "then:"
echo "  python3 tools/device_bench/tg_device_bench.py --model $WHITTLE_MODELS/whittle-9b-WTG2_0.whittlebin --only parity   # check: two minutes, no numbers"
echo "  python3 tools/device_bench/tg_device_bench.py --model $WHITTLE_MODELS/whittle-9b-WTG2_0.whittlebin --lookup 8      # measure: on mains, 25-35 min on an M5"
