#!/bin/bash
# Set up this Mac for the energy runs: tools/mac_energy/decode_energy.py (engine against engine, 1,024-token decode)
# and tools/device_bench/tg_device_bench.py. Safe to run again: each part is skipped when it is already in place.
#
#   tools/mac_energy/setup.sh [--no-models] [--qwen-mtp]
#
# Work files go under $WHITTLE_HOME (default ~/.whittle) and models under $WHITTLE_MODELS (default
# ~/models/whittle); the tools read both. Nothing is installed system-wide:
#   bin/macmon               macmon 0.12.1 from its GitHub release, sha256-checked (MIT); the tools find it there
#   src/prism-llama.cpp      PrismML's llama.cpp at a15369706, built for Metal: llama-bench, llama-server (MIT)
#   venv-mlx                 Python with mlx and mlx-lm as pinned in tools/mlx_bench/requirements.txt
#   $WHITTLE_MODELS/         the reference models of models.txt, from Hugging Face at pinned revisions
# and this checkout's tg_cli and tg_server (make). Every model file is checked against models.sha256. The Whittle
# files (whittle-9b-WTG2_0.whittlebin, whittle-9b-WTG1_0.whittlebin) come from https://huggingface.co/literal-labs/whittle-9b:
# put them in $WHITTLE_MODELS before or after, and this checks them too.
# --no-models skips the downloads (about 85 GB); --qwen-mtp also fetches Qwen/Qwen3.5-9B (18 GB) and converts it to
# a BF16 GGUF with its MTP head (Qwen3.5-9B-BF16-MTP.gguf) with PrismML's converter in its own venv (about 10 min).
# Ends with one OK or FAIL line per part; exits 1 if any failed.
set -u
cd "$(dirname "$0")/../.." || exit 1
REPO=$(pwd)
. tools/whittle_paths.sh
WH=$WHITTLE_HOME; MD=$WHITTLE_MODELS
MACMON_VERSION=0.12.1
MACMON_SHA256=93e37628f57023aaf51147d32aeead6fa7ba092bf85bda86581a78e826e0d6fb  # macmon-v0.12.1-aarch64-apple-darwin.tar.gz
PRISM_COMMIT=a15369706017f177cae8aa40b6b8592259a48806
PRISM_TARBALL=https://github.com/PrismML-Eng/llama.cpp/archive/refs/tags/prism-b10828-a153697.tar.gz
MODELS=1; QWEN_MTP=""
for a in "$@"; do
  case "$a" in
    --no-models) MODELS="" ;;
    --qwen-mtp) QWEN_MTP=1 ;;
    *) echo "usage: $0 [--no-models] [--qwen-mtp]"; exit 2 ;;
  esac
done
LOG=$WH/setup-logs; mkdir -p "$WH/bin" "$WH/src" "$MD" "$LOG"
FAILS=0
ok(){ echo "OK   $*"; }
fail(){ echo "FAIL $*"; FAILS=$((FAILS+1)); }

[ "$(uname -s)/$(uname -m)" = "Darwin/arm64" ] || { echo "needs an Apple-silicon Mac"; exit 1; }
xcode-select -p >/dev/null 2>&1 && command -v git >/dev/null && command -v make >/dev/null \
  || { echo "needs the Xcode command-line tools: xcode-select --install, then run this again"; exit 1; }

# ---------------------------------------------------------------- macmon, pinned
M=$WH/bin/macmon
if [ -x "$M" ] && [ "$("$M" --version 2>/dev/null)" = "macmon $MACMON_VERSION" ]; then
  ok "macmon $MACMON_VERSION already in $M"
else
  T=$(mktemp -d); F=macmon-v$MACMON_VERSION-aarch64-apple-darwin.tar.gz
  if curl -fsSL -o "$T/$F" "https://github.com/vladkens/macmon/releases/download/v$MACMON_VERSION/$F" \
     && [ "$(shasum -a 256 "$T/$F" | cut -d' ' -f1)" = "$MACMON_SHA256" ] \
     && tar -xzf "$T/$F" -C "$T" && install -m 755 "$(find "$T" -type f -name macmon -perm -u+x | head -1)" "$M"; then
    xattr -d com.apple.quarantine "$M" 2>/dev/null
    ok "macmon: $("$M" --version) in $M"
  else
    fail "macmon $MACMON_VERSION: download or sha256 check failed"
  fi
  rm -rf "$T"
fi

# ---------------------------------------------------------------- whittle-engine
if make -j"$(sysctl -n hw.ncpu)" tg_cli tg_server > "$LOG/whittle_build.log" 2>&1; then
  ok "whittle-engine $(git rev-parse --short HEAD): tg_cli, tg_server"
else
  fail "whittle-engine build (see $LOG/whittle_build.log)"
fi

# ---------------------------------------------------------------- Python: mlx, mlx-lm (and cmake for llama.cpp)
VENV=$WH/venv-mlx
if tools/mlx_bench/setup.sh "$VENV" > "$LOG/venv.log" 2>&1 && "$VENV/bin/pip" install -q cmake >> "$LOG/venv.log" 2>&1; then
  ok "venv: $("$VENV/bin/python" -c 'import sys, mlx.core as mx, mlx_lm; print("Python", sys.version.split()[0], "mlx", mx.__version__, "mlx-lm", mlx_lm.__version__)') in $VENV"
else
  fail "venv (see $LOG/venv.log)"
fi
CMAKE=$(command -v cmake || echo "$VENV/bin/cmake")

# ---------------------------------------------------------------- PrismML llama.cpp, pinned
PLS=$WH/src/prism-llama.cpp; PL=$PLS/build/bin
if [ "$(git -C "$PLS" rev-parse HEAD 2>/dev/null)" != "$PRISM_COMMIT" ] && [ ! -f "$PLS/.from-tarball" ]; then
  rm -rf "$PLS"
  { git clone -q --filter=blob:none https://github.com/PrismML-Eng/llama.cpp "$PLS" && git -C "$PLS" checkout -q "$PRISM_COMMIT"; } \
    > "$LOG/prism_git.log" 2>&1 || {
    echo "git clone failed; the release tag's source archive instead" >> "$LOG/prism_git.log"; rm -rf "$PLS"; mkdir -p "$PLS"
    curl -fsSL "$PRISM_TARBALL" | tar -xz -C "$PLS" --strip-components=1 && touch "$PLS/.from-tarball"; } >> "$LOG/prism_git.log" 2>&1
fi
if [ -x "$PL/llama-bench" ] && [ -x "$PL/llama-server" ] \
   || (cd "$PLS" && "$CMAKE" -B build -DGGML_METAL=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release \
       && "$CMAKE" --build build -j "$(sysctl -n hw.ncpu)" --target llama-bench llama-server) > "$LOG/prism_build.log" 2>&1 \
      && [ -x "$PL/llama-bench" ]; then
  ok "PrismML llama.cpp ${PRISM_COMMIT:0:9}: $PL/llama-bench, $PL/llama-server"
else
  fail "PrismML llama.cpp build (see $LOG/prism_build.log)"
fi

# ---------------------------------------------------------------- models
if [ -n "$MODELS" ]; then
  grep -v '^#' tools/mac_energy/models.txt | while read -r dir repo rev files; do
    [ -n "$dir" ] || continue
    [ "$dir" = Qwen3.5-9B-hf ] && [ -z "$QWEN_MTP" ] && continue
    # shellcheck disable=SC2086
    if "$VENV/bin/python" -I -c '
import sys
from huggingface_hub import snapshot_download
repo, rev, out, files = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:] or None
snapshot_download(repo, revision=rev, local_dir=out, allow_patterns=files, token=False, max_workers=8)
' "$repo" "$rev" "$MD/$dir" $files > "$LOG/download_$dir.log" 2>&1; then
      ok "download $repo@${rev:0:8} -> $MD/$dir"
    else
      echo "FAIL download $repo (see $LOG/download_$dir.log)"
    fi
  done
fi
QM=$MD/qwen-gguf/Qwen3.5-9B-BF16-MTP.gguf
if [ -n "$QWEN_MTP" ] && [ ! -s "$QM" ]; then
  CV=$WH/venv-convert
  if { [ -x "$CV/bin/python" ] || "$VENV/bin/python" -m venv "$CV"; } > "$LOG/convert.log" 2>&1 \
     && "$CV/bin/pip" install -q -r "$PLS/requirements/requirements-convert_hf_to_gguf.txt" >> "$LOG/convert.log" 2>&1 \
     && "$CV/bin/python" "$PLS/convert_hf_to_gguf.py" "$MD/Qwen3.5-9B-hf" --outtype bf16 --outfile "$QM.part" >> "$LOG/convert.log" 2>&1 \
     && mv "$QM.part" "$QM"; then
    ok "Qwen3.5-9B-BF16-MTP.gguf: $(stat -f %z "$QM") bytes, sha256 $(shasum -a 256 "$QM" | cut -d' ' -f1)"
  else
    rm -f "$QM.part"; fail "Qwen BF16-MTP conversion (see $LOG/convert.log)"
  fi
fi

# ---------------------------------------------------------------- hashes: every file of models.sha256 that is here
while read -r h f; do
  p=$MD/$f
  if [ ! -e "$p" ]; then
    case "$f" in whittle-*) echo "NOTE $f is not in $MD yet (https://huggingface.co/literal-labs/whittle-9b)";; Qwen3.5-9B-hf/*) ;; *) [ -n "$MODELS" ] && fail "missing $f";; esac
    continue
  fi
  got=$(shasum -a 256 "$p" | cut -d' ' -f1)
  [ "$got" = "$h" ] && ok "sha256 $f" || fail "sha256 $f: $got, expected $h"
done < tools/mac_energy/models.sha256

echo
echo "fails: $FAILS. macmon: $M; llama-bench: $PL/llama-bench; Python: $VENV/bin/python; models: $MD"
echo "then, on mains with the Mac left alone: tools/mac_energy/run_suite.sh   (--smoke first: a few minutes)"
[ "$FAILS" = 0 ]
