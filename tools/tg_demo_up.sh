#!/bin/sh
# make demo: the chat UI in the browser, starting tg_server first if it is not already up.
#   make demo                                   (the model in $WHITTLE_MODELS, default ~/models/whittle)
#   make demo MODEL=path/to/model.whittlebin    (WHITTLE_MODEL=... works too)
#   WHITTLE_PORT=8081 make demo
set -e
cd "$(dirname "$0")/.."
. tools/whittle_paths.sh
M=$WHITTLE_MODELS
# the WTG2_0 file; whittle-9b.whittlebin is its name in downloads from before the formats were named
[ -f "$M/whittle-9b-WTG2_0.whittlebin" ] || [ ! -f "$M/whittle-9b.whittlebin" ] || D=$M/whittle-9b.whittlebin
MODEL=${MODEL:-${WHITTLE_MODEL:-${D:-$M/whittle-9b-WTG2_0.whittlebin}}}
PORT=${WHITTLE_PORT:-8080}
URL="http://127.0.0.1:$PORT"
if curl -s -m 2 "$URL/health" >/dev/null 2>&1; then
  echo "tg_server already running on $URL"
else
  [ -f "$MODEL" ] || { echo "model not found: $MODEL (see docs/model-files.md, or make demo MODEL=path/to/model.whittlebin)"; exit 1; }
  # one model at a time: two would compete for the GPU and memory
  if pgrep -x tg_server >/dev/null || pgrep -x tg_cli >/dev/null; then
    echo "another tg_server or tg_cli is running; stop it first"; exit 1
  fi
  # the model file plus about 3 GB for a 96k context (the 8-bit KV cache is 1.8 GiB of it)
  need=$(( $(stat -f %z "$MODEL") / 1048576 + 3072 ))
  free=$(memory_pressure 2>/dev/null | awk -F': ' '/free percentage/{gsub("%","",$2); print $2}')
  total=$(( $(sysctl -n hw.memsize) / 1048576 ))
  if [ -n "$free" ] && [ $(( total * free / 100 )) -lt "$need" ]; then
    echo "only $(( total * free / 100 )) MB free and the model needs about $need MB: close something first"; exit 1
  fi
  LOG=${TMPDIR:-/tmp}/tg_server.$PORT.log
  BASE=${MODEL%.whittlebin}
  BASE=${BASE%-WTG2_0}; BASE=${BASE%-WTG1_0}  # whittle-9b-WTG2_0.whittlebin's tower is whittle-9b-vision.whittlebin
  VISION=$BASE-vision.whittlebin  # images, when the vision tower sits beside the model
  if [ -f "$VISION" ]; then
    nohup ./tg_server "$MODEL" --port "$PORT" --ctx 98304 --vision "$VISION" >"$LOG" 2>&1 &
  else
    nohup ./tg_server "$MODEL" --port "$PORT" --ctx 98304 >"$LOG" 2>&1 &
  fi
  printf "starting tg_server (log: %s)" "$LOG"
  i=0
  until curl -s -m 2 "$URL/health" >/dev/null 2>&1; do
    i=$((i + 1))
    if [ $i -gt 120 ] || ! kill -0 $! 2>/dev/null; then echo " failed"; tail -5 "$LOG"; exit 1; fi
    printf "."; sleep 1
  done
  echo " ready (stop it with: pkill -x tg_server)"
fi
open "$URL" 2>/dev/null || echo "open $URL"
