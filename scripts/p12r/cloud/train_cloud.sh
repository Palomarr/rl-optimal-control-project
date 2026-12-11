#!/bin/bash
# Phase 12r rented-A100 launcher (spec section 13). Usage: train_cloud.sh [--print-command] ARM SEED N OUT [VARIANT]
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
LIB="$HERE/cloud_lib.py"
BASE_COMMIT=9d14f6d
PY=${P12R_PY:-python}
POOLS=${P12R_POOLS:-/root/autodl-tmp/pools}
LEDGER=${P12R_LEDGER:-/root/p12r-ledger.txt}
POWEROFF_CMD=${P12R_POWEROFF_CMD:-/usr/bin/shutdown}
NO_POWEROFF=${P12R_NO_POWEROFF:-0}
KEEPS_DISK=${P12R_POWEROFF_KEEPS_DISK:-0}
TICK_S=${P12R_TICK_S:-60}
PULLED_WAIT_S=${P12R_PULLED_WAIT_S:-3600}
NEXT=${P12R_NEXT:-}
lib() { "$PY" "$LIB" "$@"; }
refuse() { echo "CLOUD refused: $*"; exit 2; }

# B. --print-command
if [ "${1:-}" = "--print-command" ]; then
  shift
  lib command "${1:-}" "${2:-}" "${3:-}" "${4:-}" "$POOLS" WALL "${5:-}"
  exit $?
fi

# C. Arguments and refusals
ARM=${1:-} SEED=${2:-} N=${3:-} OUT=${4:-} VARIANT=${5:-}
MSG=$(lib command "$ARM" "$SEED" "$N" "$OUT" "$POOLS" 1 "$VARIANT") || refuse "$MSG"
TEST_SET=0
for NAME in P12R_TEST_NO_PREFLIGHT P12R_TICK_S P12R_PULLED_WAIT_S; do
  if [ -n "${!NAME:-}" ]; then
    echo "CLOUD TEST SETTING $NAME=${!NAME}"
    TEST_SET=1
  fi
done
if [ "$TEST_SET" -eq 1 ]; then
  case "$OUT" in
    /tmp/*) ;;
    *) refuse "test-only settings need OUT under /tmp/" ;;
  esac
fi
lib wall-limit "$LEDGER" > /dev/null
if [ $? -eq 2 ]; then refuse "P12R_RATE and P12R_CAP must be set to positive numbers"; fi
case "${P12R_GPU_GB:-}" in
  40|80) ;;
  *) refuse "P12R_GPU_GB must be 40 or 80" ;;
esac
mkdir -p "$OUT" || refuse "cannot create $OUT"

# D. Pre-flight
if [ "${P12R_TEST_NO_PREFLIGHT:-0}" != 1 ]; then
  [ -n "${TMUX:-}" ] || refuse "run inside tmux"
  command -v gcc > /dev/null || refuse "gcc not found"
  command -v rsync > /dev/null || refuse "rsync not found"
  [ -z "$(git -C "$REPO" status --porcelain)" ] || refuse "the repo has uncommitted changes"
  git -C "$REPO" diff --quiet "$BASE_COMMIT" HEAD -- dreamnav/ || refuse "dreamnav/ differs from 9d14f6d"
  HW=$(nvidia-smi ${CUDA_VISIBLE_DEVICES:+-i "$CUDA_VISIBLE_DEVICES"} --query-gpu=name,memory.total --format=csv,noheader,nounits | lib hardware "$P12R_GPU_GB") \
    || refuse "hardware: $HW"
  if [ -f "$OUT/hardware.txt" ]; then
    [ "$(cat "$OUT/hardware.txt")" = "$HW" ] || refuse "hardware differs from $OUT/hardware.txt"
  else
    echo "$HW" > "$OUT/hardware.txt"
  fi
  FREE_KB=$(df --output=avail -k "$OUT" | tail -1 | tr -d ' ')
  [ "$FREE_KB" -ge 20971520 ] || refuse "less than 20 GB free on the disk of OUT"
  [ -f "$POOLS/train.pt" ] && [ -f "$POOLS/score.pt" ] || refuse "pool files missing in $POOLS"
  if [ "$NO_POWEROFF" != 1 ]; then
    PW=${POWEROFF_CMD%% *}
    [ -f "$PW" ] && [ -x "$PW" ] || refuse "power-off command $PW is not an executable file"
  fi
fi

# E. OUT/env.txt (only when the file does not exist yet)
if [ ! -f "$OUT/env.txt" ]; then
  {
    echo -n "python: "; "$PY" --version || echo unavailable
    echo -n "driver: "; nvidia-smi --query-gpu=driver_version --format=csv,noheader || echo unavailable
    echo -n "torch cuda cudnn: "
    "$PY" -c "import torch; print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version())" \
      || echo unavailable
    echo -n "cpu: "; grep -m1 "model name" /proc/cpuinfo || echo unavailable
    echo -n "head: "; git -C "$REPO" rev-parse HEAD || echo unavailable
    echo "base: $BASE_COMMIT"
    echo "pip freeze:"; "$PY" -m pip freeze || echo unavailable
  } > "$OUT/env.txt" 2>&1
fi

# F. Ledger, samples, minute loop
rm -f "$OUT/PULLED"
lib tick "$LEDGER"
SAMPLES="$(dirname "$LEDGER")/p12r-samples-$(basename "$OUT").txt"
STARTFILE="$(dirname "$LEDGER")/p12r-startno-$(basename "$OUT").txt"
if [ -f "$STARTFILE" ]; then START_NO=$(( $(cat "$STARTFILE") + 1 )); else START_NO=0; fi
echo "$START_NO" > "$STARTFILE"
NEXT_N=0
if [ -n "$NEXT" ]; then read -r -a NX <<< "$NEXT"; NEXT_N=${NX[2]:-0}; fi

minute_loop() {
  local k=0 line child=
  trap '[ -n "$child" ] && kill "$child" 2>/dev/null; exit 0' TERM
  while :; do
    sleep "$TICK_S" & child=$!
    wait "$child"; child=
    lib tick "$LEDGER"
    lib sample "$SAMPLES" "$OUT/log.jsonl" "$(cat "$STARTFILE")"
    k=$((k + 1))
    if [ $((k % 10)) -eq 0 ]; then
      line=$(lib project "$LEDGER" "$SAMPLES" "$N" "$NEXT_N")
      echo "CLOUD $line"
      case "$line" in
        *over=1) [ -f "$OUT/.cap-pending" ] || echo "$line" > "$OUT/.cap-pending" ;;
      esac
    fi
  done
}
LOOP_PID=
stop_loop() {
  if [ -n "$LOOP_PID" ]; then kill "$LOOP_PID" 2>/dev/null; wait "$LOOP_PID" 2>/dev/null; LOOP_PID=; fi
}
trap stop_loop EXIT
minute_loop &
LOOP_PID=$!

# G. Run loop
resume_iter() {   # the iteration stored in OUT/resume.pt, 0 if there is none (train.sbatch line 62)
  if [ -f "$OUT/resume.pt" ]; then
    "$PY" -c "import torch; print(torch.load('$OUT/resume.pt', map_location='cpu', mmap=True, weights_only=False)['iteration'])" | tail -1
  else
    echo 0
  fi
}
alive() {         # true while the process runs; false when it is gone or a zombie
  local s
  s=$(cat "/proc/$1/stat" 2>/dev/null) || return 1
  s=${s##*) }
  [ -n "$s" ] && [ "${s:0:1}" != Z ]
}

RESTARTS=0; CAPKILL=0; ACTION=; RC=0; IT_NOW=0
cd "$REPO" || refuse "cannot cd to $REPO"
while :; do
  IT_START=$(resume_iter)
  IT_NOW=$IT_START
  WALL=$(lib wall-limit "$LEDGER")
  if [ $? -ne 0 ]; then ACTION=cap_stop; break; fi
  read -r -a CMD <<< "$(lib command "$ARM" "$SEED" "$N" "$OUT" "$POOLS" "$WALL" "$VARIANT")"
  PYTHONPATH="$REPO" "$PY" "${CMD[@]:1}" &
  TRAIN_PID=$!
  while alive "$TRAIN_PID"; do
    if [ "$CAPKILL" -eq 0 ] && [ -f "$OUT/.cap-pending" ] && [ "$OUT/resume.pt" -nt "$OUT/.cap-pending" ]; then
      kill -TERM "$TRAIN_PID"; CAPKILL=1
    fi
    sleep 1
  done
  wait "$TRAIN_PID"; RC=$?
  IT_NOW=$(resume_iter)
  ACTION=$(lib next-action "$RC" "$IT_NOW" "$IT_START" "$RESTARTS" "$N")
  if [ "$CAPKILL" -eq 1 ] && [ "$ACTION" != done ]; then ACTION=cap_stop; fi
  [ "$ACTION" = restart ] || break
  echo "$(date -Is) iteration=$IT_NOW exit=$RC" >> "$OUT/restarts.txt"
  RESTARTS=$((RESTARTS + 1)); START_NO=$((START_NO + 1)); echo "$START_NO" > "$STARTFILE"
done

# H. After the loop
if [ "$ACTION" = cap_stop ]; then
  TRIPPED=none
  if [ -f "$OUT/.cap-pending" ]; then TRIPPED=$(cat "$OUT/.cap-pending"); fi
  {
    echo "hours=$(lib hours "$LEDGER")"
    echo "iteration=$IT_NOW"
    echo "now: $(lib project "$LEDGER" "$SAMPLES" "$N" "$NEXT_N")"
    echo "tripped: $TRIPPED"
  } > "$OUT/cap-stop.txt"
fi
if [ "$ACTION" = stopped ]; then
  echo "CLOUD STOPPED unfinished"
fi
stop_loop
rm -f "$OUT/.cap-pending"
lib manifest "$OUT"
if [ "$ACTION" = done ] && [ -n "$NEXT" ]; then
  export P12R_NEXT=
  exec bash "$HERE/train_cloud.sh" "${NX[@]}"
fi
if [ "$NO_POWEROFF" = 1 ]; then
  echo "CLOUD done: stop the machine by hand"
else
  T0=$SECONDS; WARNED=0; REASON=
  while ! lib pulled-ok "$OUT"; do
    if [ "$WARNED" -eq 0 ] && [ $((SECONDS - T0)) -ge "$PULLED_WAIT_S" ]; then
      if [ "$KEEPS_DISK" = 1 ]; then REASON="no PULLED after ${PULLED_WAIT_S} s, the disk is kept"; break; fi
      echo "still waiting for PULLED" > "$OUT/shutdown.txt"; WARNED=1
    fi
    sleep "$TICK_S"
    lib tick "$LEDGER"
  done
  [ -n "$REASON" ] || REASON="PULLED confirmed"
  echo "$(date -Is) power-off: $REASON" > "$OUT/shutdown.txt"
  eval "$POWEROFF_CMD"
fi
case "$ACTION" in
  done) exit 0 ;;
  cap_stop) exit 4 ;;
  *) exit 5 ;;
esac
