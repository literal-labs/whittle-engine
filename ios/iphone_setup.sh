#!/bin/bash
# One-time setup on the Mac a tester's iPhone plugs into, for ios/iphone_bench.py (a few minutes):
#   - checks for Xcode (the full app, not just the command-line tools) and an Apple developer
#     account signed in to it (a free personal team works), and finds that team's id
#   - installs xcodegen with Homebrew
#
#   ios/iphone_setup.sh                  # into ~/whittle-bench (shared with tools/device_bench)
#
# Licences: xcodegen MIT.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
ROOT=${WHITTLE_BENCH_DIR:-$HOME/whittle-bench}
for arg in "$@"; do echo "unknown argument $arg"; exit 2; done
mkdir -p "$ROOT/models"

[ "$(uname -m)" = arm64 ] || { echo "needs an Apple-silicon Mac"; exit 1; }
xcodebuild -version >/dev/null 2>&1 || {
  echo "needs the full Xcode app (from the App Store), not just the command-line tools."
  echo "After installing it: sudo xcode-select -s /Applications/Xcode.app && open Xcode once to finish setup."
  exit 1; }
command -v brew >/dev/null || { echo "needs Homebrew (https://brew.sh)"; exit 1; }
command -v xcodegen >/dev/null || brew install xcodegen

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


W=$(ls "$ROOT"/models/*.whittlebin 2>/dev/null | head -1 || true)
echo
[ -n "$W" ] || { echo "Now put the Whittle model (whittle-9b.whittlebin, from the team) in $ROOT/models."; W="$ROOT/models/whittle-9b.whittlebin"; }
echo "Next, with the iPhone plugged in by cable, unlocked, and prepared as in the README:"
echo "  python3 $HERE/iphone_bench.py --model $W"
