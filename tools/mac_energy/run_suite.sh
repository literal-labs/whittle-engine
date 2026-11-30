#!/bin/bash
# The Mac energy suite, one command after tools/mac_energy/setup.sh: memory-inclusive energy of Whittle and the
# references on this Mac, most important first, every result under one folder with a SUMMARY.md. The default run
# is the energy protocol; the wider versions stay behind flags.
#
#   tools/mac_energy/run_suite.sh [--out DIR] [--only A,B1,...] [--full-sets] [--all-drafting] [--smoke]
#
#   A   the headline: a 1,024-token decode from a new chat, every engine back to back, 2 rounds in alternating
#       order, every energy basis (decode_energy.py): WTG2_0 and WTG1_0 (tg_cli), Ternary Bonsai 2 PQ2_0,
#       Qwen3.5-9B Q4_K_M and BF16 (llama-bench), Bonsai 2 MLX 2-bit on mlx-lm and on MLX Swift, Qwen MLX 4-bit
#       and bf16 (mlx-lm). A model that doesn't fit the GPU's memory budget is skipped, and summary.md says so.
#                                                                                about 15 min (M5 Max)
#   B   the everyday-use claims: the prompt sets' subset, 4 copy-heavy, 8 everyday (one per category) and 4
#       coding-agent prompts, thinking off, greedy, 256 tokens a prompt, prompts included
#       (tools/device_bench/tg_device_bench.py --only workloads); each model on its fastest backend:
#   B1  Whittle WTG2_0, tg_server: plain, MTP 1 draft, MTP 2 drafts + prompt lookup 8
#   B2  Whittle WTG1_0 (dense), tg_server: plain
#   B3  Ternary Bonsai 2 PQ2_0-MTP-Q8_0 on PrismML's llama-server: plain, mtp3, mtp3 + lookup (mtp3_lookup)
#   B4  Ternary Bonsai 2 MLX 2-bit on MLX Swift (needs tools/mlx_bench/setup.sh --swift): plain
#   B7  Qwen MLX 4-bit and bf16 on mlx-lm: plain
#                                                     B1-B7 together: about 45 min on a base M5
#   Not in the default run (name them with --only, or the flags below):
#   B5  Qwen3.5-9B BF16 with its MTP head on PrismML's llama-server: plain, MTP 1, 2, 3 (setup.sh --qwen-mtp;
#       --all-drafting adds it)
#   B6  Qwen3.5-9B Q4_K_M on PrismML's llama-server: plain
#   B8  Ternary Bonsai 2 MLX 2-bit on mlx-lm: plain
#
# --full-sets: every prompt of the sets (12 copy-heavy, 64 everyday, 22 coding-agent; about 4x step B's time).
# --all-drafting: every drafting arm: B1 and B2 with plain, MTP 1 and 2, each with lookup 8 too; B3 with plain,
#   MTP 1-3, mtp2_lookup, mtp3_lookup and ngram; and B5.
# There is no image step yet: image time to first token and energy is tools/vision_bench.py, run by hand.
#
# Each step is skipped, with a line saying so, when its build or model is missing. The suite refuses to start,
# and stops between steps, on battery or in Low Power Mode. Energy is macmon's parts, summed (never all_power), on
# every basis: CPU + GPU, + ANE, + DRAM, + DCS, the Mac's system power and the power supply's input. The headline
# bases are CPU + GPU and CPU + GPU + ANE + DRAM; system power and the supply's input are supporting data only,
# counted with the battery not charging and over windows of 3 s or more (neither is wall power). Connect the
# charger straight to the Mac, no USB-C hub or dock between them: through a hub one Mac's dc_in_power read bogus.
# Leave the Mac alone, on mains, while it runs.
# --smoke: every step briefly (short decodes, one prompt per set), to check the setup; its numbers are not results.
set -u
cd "$(dirname "$0")/../.." || exit 1
REPO=$(pwd)
. tools/whittle_paths.sh
WH=$WHITTLE_HOME; M=$WHITTLE_MODELS; PL=$WH/src/prism-llama.cpp/build/bin; PY=$WH/venv-mlx/bin/python
OUT=""; ONLY=""; SMOKE=""; FULL=""; ALLD=""
DEFAULT=",A,B1,B2,B3,B4,B7,"
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT=$2; shift 2 ;;
    --only) ONLY=",$2,"; shift 2 ;;
    --smoke) SMOKE=--smoke; shift ;;
    --full-sets) FULL=--full-sets; shift ;;
    --all-drafting) ALLD=--all-drafting; DEFAULT="$DEFAULT""B5,"; shift ;;
    *) echo "usage: $0 [--out DIR] [--only A,B1,B2,B3,B4,B5,B6,B7,B8] [--full-sets] [--all-drafting] [--smoke]"; exit 2 ;;
  esac
done
SB="$REPO/mlx_swift/.build/Build/Products/Release/whittle-mlx-bench"  # tools/mlx_bench/setup.sh --swift
O=${OUT:-$WH/results/mac_energy_$(sysctl -n hw.model)_$(date +%F)${SMOKE:+_smoke}}
mkdir -p "$O"
T0=$(date +%s)
[ -x "$PY" ] || { echo "no $PY: run tools/mac_energy/setup.sh first"; exit 1; }

power_src(){ pmset -g batt | head -1 | cut -d"'" -f2; }
lpm(){ pmset -g | awk '$1=="lowpowermode"{l=$2} $1=="powermode"{p=$2} END{print (l=="1"||p=="1")?"on":"off"}'; }
stamp(){ echo "$(date "+%F %T") [+$(( ($(date +%s) - T0) / 60 )) min]"; }
want(){ [[ ${ONLY:-$DEFAULT} == *",$1,"* ]]; }
have(){ [ -s "$1" ]; }
STEPS=()
log_step(){ STEPS+=("| $1 | $2 | $3 |"); }
step(){  # step ID TEXT: the mains and Low Power Mode check before each step
  if [ -z "$SMOKE" ] && { [ "$(power_src)" != "AC Power" ] || [ "$(lpm)" = on ]; }; then
    echo "=== $(stamp) STOP before $1: power source $(power_src), Low Power Mode $(lpm)"
    log_step "$1" "stopped" "power source $(power_src), Low Power Mode $(lpm)"; finish STOPPED; exit 1
  fi
  echo "=== $(stamp) $1 $2 [$(power_src); Low Power Mode $(lpm)]"
}
skip(){ echo "SKIP $1: $2"; log_step "$1" skipped "$2"; }
run(){  # run ID FOLDER CMD...: logs to FOLDER.log, records the exit code
  local id=$1 dir=$2; shift 2
  "$@" > "$O/$dir.log" 2>&1; local rc=$?
  log_step "$id" "exit $rc" "$dir/"; echo "exit $rc (log: $O/$dir.log)"
}
finish(){
  {
    echo "# Mac energy suite: $(sysctl -n hw.model), $(date +%F)${SMOKE:+ (SMOKE: a check of the setup, not results)}"
    echo
    local sets="the protocol's subset, 4 copy-heavy, 8 everyday, 4 coding-agent" arms="the protocol's"
    [ -n "$FULL" ] && sets="every prompt (--full-sets)"
    [ -n "$ALLD" ] && arms="every one (--all-drafting)"
    echo "Prompt sets: $sets; drafting arms: $arms."
    echo
    echo "whittle-engine $(git rev-parse --short HEAD); $(sw_vers -productVersion); $(pmset -g batt | head -2 | tail -1 | cut -f2 | sed "s| present: true||")"
    echo
    echo "| Step | Result | Where |"; echo "|---|---|---|"; printf '%s\n' "${STEPS[@]}"
    for f in "$O"/A_decode/summary.md "$O"/B*/summary.md; do
      [ -f "$f" ] || continue
      echo; echo "---"; echo; echo "## $(basename "$(dirname "$f")")"; echo
      sed '1{/^# /d;}' "$f"
    done
  } > "$O/SUMMARY.md"
  echo "$1 $(date "+%F %T")" > "$O/$1"
  echo "=== $(stamp) $1: $O/SUMMARY.md"
}
rm -f "$O/DONE" "$O/STOPPED"
step start "settle 60 s"
[ -n "$SMOKE" ] || sleep 60

# ---------------------------------------------------------------- A
if want A; then
  A=()
  [ -x "$REPO/tg_cli" ] && have "$M/whittle-9b-WTG2_0.whittlebin" && A+=(--arm "wtg2_0=whittle:$REPO/tg_cli:$M/whittle-9b-WTG2_0.whittlebin")
  [ -x "$REPO/tg_cli" ] && have "$M/whittle-9b-WTG1_0.whittlebin" && A+=(--arm "wtg1_0=whittle:$REPO/tg_cli:$M/whittle-9b-WTG1_0.whittlebin")
  for x in "bonsai_pq2_0=bonsai2-gguf/Ternary-Bonsai-2-9B-PQ2_0.gguf" "qwen_q4_k_m=qwen-gguf/Qwen3.5-9B-Q4_K_M.gguf" \
           "qwen_bf16=qwen-gguf/Qwen3.5-9B-BF16.gguf"; do
    [ -x "$PL/llama-bench" ] && have "$M/${x#*=}" && A+=(--arm "${x%%=*}=llama:$PL/llama-bench:$M/${x#*=}")
  done
  for x in bonsai_mlx_2bit=bonsai2-mlx-2bit qwen_mlx_4bit=qwen-mlx-4bit qwen_mlx_bf16=qwen-mlx-bf16; do
    have "$M/${x#*=}/config.json" && A+=(--arm "${x%%=*}=mlx:$PY:$M/${x#*=}")
  done
  [ -x "$SB" ] && have "$M/bonsai2-mlx-2bit/config.json" && A+=(--arm "bonsai_mlx_swift=swift:$SB:$M/bonsai2-mlx-2bit")
  if [ ${#A[@]} -gt 0 ]; then
    step A "1,024-token decode, $(( ${#A[@]} / 2 )) of 9 arms, 2 rounds in alternating order"
    run A A_decode "$PY" tools/mac_energy/decode_energy.py --rounds 2 --out "$O/A_decode" $SMOKE "${A[@]}"
  else skip A "no engine and model pair found"; fi
fi

# ---------------------------------------------------------------- B
DB="tools/device_bench/tg_device_bench.py --only workloads $FULL $SMOKE"
ALL_TEXT="every drafting arm"
for x in "B1|WTG2_0|whittle-9b-WTG2_0.whittlebin|${ALLD:-}|${ALLD:+$ALL_TEXT}" \
         "B2|WTG1_0|whittle-9b-WTG1_0.whittlebin|${ALLD:---no-drafting}|${ALLD:+$ALL_TEXT}"; do
  IFS="|" read -r id what file arms text <<< "$x"
  want "$id" || continue
  [ -n "$text" ] || text=$([ "$id" = B1 ] && echo "plain, MTP 1, MTP 2 + lookup 8" || echo "plain")
  if [ -x "$REPO/tg_server" ] && have "$M/$file"; then
    step "$id" "Whittle $what on the prompt sets, tg_server: $text"
    # shellcheck disable=SC2086
    run "$id" "${id}_whittle_$what" "$PY" $DB --bin-dir "$REPO" --no-dense --lookup 8 $arms --model "$M/$file" \
      --out "$O/${id}_whittle_$what"
  else skip "$id" "tg_server or $file missing"; fi
done
for x in "B3|bonsai2-gguf/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf|bonsai2-ternary-9b|${ALLD:-}|B3_bonsai_pq2_0_mtp" \
         "B5|qwen-gguf/Qwen3.5-9B-BF16-MTP.gguf|qwen35-9b|--server-arms plain,mtp1,mtp2,mtp3|B5_qwen_bf16_mtp" \
         "B6|qwen-gguf/Qwen3.5-9B-Q4_K_M.gguf|qwen35-9b|--no-drafting|B6_qwen_q4_k_m"; do
  IFS="|" read -r id file mid arms dir <<< "$x"
  want "$id" || continue
  if [ -x "$PL/llama-server" ] && have "$M/$file"; then
    text=$(echo "${arms:-plain, mtp3, mtp3_lookup}" | sed "s/--server-arms //; s/--no-drafting/plain/; s/--all-drafting/$ALL_TEXT/")
    step "$id" "$(basename "$file") on PrismML's llama-server: $text"
    # shellcheck disable=SC2086
    run "$id" "$dir" "$PY" $DB --backend llama-server --server "$PL/llama-server" $arms --model "$M/$file" \
      --model-id "$mid" --out "$O/$dir"
  else skip "$id" "llama-server or $file missing$([ "$id" = B5 ] && echo ' (setup.sh --qwen-mtp makes it)')"; fi
done
if want B4; then
  if [ -x "$SB" ] && have "$M/bonsai2-mlx-2bit/config.json"; then
    step B4 "Bonsai 2 MLX 2-bit on MLX Swift on the prompt sets"
    # shellcheck disable=SC2086
    run B4 B4_swift_bonsai2-mlx-2bit "$PY" $DB --backend mlx-swift --model "$M/bonsai2-mlx-2bit" \
      --model-id bonsai2-ternary-9b --out "$O/B4_swift_bonsai2-mlx-2bit"
  else skip B4 "whittle-mlx-bench (tools/mlx_bench/setup.sh --swift) or bonsai2-mlx-2bit missing"; fi
fi
for x in "B7|qwen-mlx-4bit|qwen35-9b" "B7|qwen-mlx-bf16|qwen35-9b" "B8|bonsai2-mlx-2bit|bonsai2-ternary-9b"; do
  IFS="|" read -r id dir mid <<< "$x"
  want "$id" || continue
  if have "$M/$dir/config.json"; then
    step "$id" "mlx-lm $dir on the prompt sets"
    # shellcheck disable=SC2086
    run "$id" "${id}_mlx_$dir" "$PY" $DB --backend mlx-lm --model "$M/$dir" --model-id "$mid" --out "$O/${id}_mlx_$dir"
  else skip "$id" "$dir missing"; fi
done

finish DONE
