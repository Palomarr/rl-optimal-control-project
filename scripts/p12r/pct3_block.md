# Task: phase 12r cloud T3 — write the launcher `scripts/p12r/cloud/train_cloud.sh`

Create exactly ONE file: `scripts/p12r/cloud/train_cloud.sh` (bash, LF line endings, first line `#!/bin/bash`,
second code line `set -uo pipefail`, NOT `set -e`). Do not create, edit or delete any other file. Do not edit
`tests/`, `docs/`, `data/`, `runs/`, `dreamnav/`, `.claude/`, `scripts/p12r/cloud/cloud_lib.py`. Do not
install anything.

The red tests are `tests/test_p12r_cloud_sh.py` (10 tests, already in the tree; do not edit) with the fake
python `tests/p12r_cloud_fake_py.sh` (do not edit). Read both once. All 10 tests must pass.

**HOW TO WORK.** Do not explore the repo beyond the two test files and
`scripts/p12r/cloud/cloud_lib.py` (only its `main`, to see the sub-commands). Write the script following the
sections below in this order. Quote every expansion (`"$OUT"`, `"$REPO"`): the repo path contains `&`.
No `eval` anywhere except the single `eval "$POWEROFF_CMD"`. No `awk`, no `ps`, no `pgrep`, no network
command, no `sudo`. Lines at most 120 characters. Run `bash -n` on the file before you finish.

Usage: `train_cloud.sh ARM SEED N OUT [VARIANT]` and `train_cloud.sh --print-command ARM SEED N OUT [VARIANT]`.

## A. Header

```bash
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
```

## B. `--print-command`

If `$1` is `--print-command`: `shift`, then run
`lib command "${1:-}" "${2:-}" "${3:-}" "${4:-}" "$POOLS" WALL "${5:-}"` (the sixth argument is the literal
word `WALL`) and `exit $?`. Nothing else runs.

## C. Arguments and refusals, in exactly this order

`ARM=${1:-} SEED=${2:-} N=${3:-} OUT=${4:-} VARIANT=${5:-}`.

1. `MSG=$(lib command "$ARM" "$SEED" "$N" "$OUT" "$POOLS" 1 "$VARIANT") || refuse "$MSG"`.
2. Test-only settings. For each NAME of `P12R_TEST_NO_PREFLIGHT`, `P12R_TICK_S`, `P12R_PULLED_WAIT_S` whose
   variable is set and not empty (use `${!NAME:-}`): print `CLOUD TEST SETTING NAME=value`, and remember that
   one was set. After the loop, if one was set and OUT does not start with `/tmp/`
   (`case "$OUT" in /tmp/*) ;; *) refuse ... ;; esac`): `refuse "test-only settings need OUT under /tmp/"`.
3. Money: `lib wall-limit "$LEDGER" > /dev/null`; if its exit code is exactly 2:
   `refuse "P12R_RATE and P12R_CAP must be set to positive numbers"`. (Exit codes 0 and 3 pass here.)
4. `case "${P12R_GPU_GB:-}" in 40|80) ;; *) refuse "P12R_GPU_GB must be 40 or 80" ;; esac`.
5. `mkdir -p "$OUT" || refuse "cannot create $OUT"`.

## D. Pre-flight (the whole section is skipped when `${P12R_TEST_NO_PREFLIGHT:-0}` is `1`)

Each failed check calls `refuse` with a short reason. In this order:

- `[ -n "${TMUX:-}" ]` (reason: `run inside tmux`).
- `command -v gcc > /dev/null` and `command -v rsync > /dev/null`.
- `[ -z "$(git -C "$REPO" status --porcelain)" ]` (reason: `the repo has uncommitted changes`).
- `git -C "$REPO" diff --quiet "$BASE_COMMIT" HEAD -- dreamnav/` (reason: `dreamnav/ differs from 9d14f6d`).
- `HW=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits | lib hardware "$P12R_GPU_GB")
  || refuse "hardware: $HW"`.
- If `"$OUT/hardware.txt"` exists: `[ "$(cat "$OUT/hardware.txt")" = "$HW" ]` (reason:
  `hardware differs from $OUT/hardware.txt`); otherwise `echo "$HW" > "$OUT/hardware.txt"`.
- `FREE_KB=$(df --output=avail -k "$OUT" | tail -1 | tr -d ' ')`; `[ "$FREE_KB" -ge 20971520 ]` (reason:
  `less than 20 GB free on the disk of OUT`).
- `[ -f "$POOLS/train.pt" ] && [ -f "$POOLS/score.pt" ]` (reason: `pool files missing in $POOLS`).
- Unless `NO_POWEROFF` is `1`: `PW=${POWEROFF_CMD%% *}`; `[ -f "$PW" ] && [ -x "$PW" ]` (reason:
  `power-off command $PW is not an executable file`).

## E. `OUT/env.txt` (always; only when the file does not exist yet)

Write one block `{ ...; } > "$OUT/env.txt" 2>&1`. Every command in it is followed by `|| echo unavailable` so
that a missing tool never stops the launcher. Lines, in this order, each prefixed with its label by `echo -n`:

```bash
echo -n "python: "; "$PY" --version || echo unavailable
echo -n "driver: "; nvidia-smi --query-gpu=driver_version --format=csv,noheader || echo unavailable
echo -n "torch cuda cudnn: "
"$PY" -c "import torch; print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version())" \
  || echo unavailable
echo -n "cpu: "; grep -m1 "model name" /proc/cpuinfo || echo unavailable
echo -n "head: "; git -C "$REPO" rev-parse HEAD || echo unavailable
echo "base: $BASE_COMMIT"
echo "pip freeze:"; "$PY" -m pip freeze || echo unavailable
```

## F. Ledger, samples, minute loop

```bash
rm -f "$OUT/PULLED"
lib tick "$LEDGER"
SAMPLES="$(dirname "$LEDGER")/p12r-samples-$(basename "$OUT").txt"
STARTFILE="$(dirname "$LEDGER")/p12r-startno-$(basename "$OUT").txt"
if [ -f "$STARTFILE" ]; then START_NO=$(( $(cat "$STARTFILE") + 1 )); else START_NO=0; fi
echo "$START_NO" > "$STARTFILE"
NEXT_N=0
if [ -n "$NEXT" ]; then read -r -a NX <<< "$NEXT"; NEXT_N=${NX[2]:-0}; fi
```

The minute loop is a function run in the background. It must be written exactly like this (the `trap` makes
it stop cleanly: the sleep is killed, a running `lib` call finishes first, nothing is left behind):

```bash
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
```

(`.cap-pending` holds the projection line that tripped the cap; it is created only if it does not exist.)

## G. Run loop

Two helpers:

```bash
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
```

(The long `-c` line may exceed 120 characters; it is the only line allowed to.)

Then:

```bash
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
```

Rules that must hold: the training command is started with a plain `&` in the main shell (NOT inside `( )`,
`$( )` or a pipe), so `$!` is the training process itself; `"${CMD[@]:1}"` drops the first word `python`
printed by `cloud_lib.py command`; the SIGTERM is sent only after `resume.pt` is newer than `.cap-pending`.

## H. After the loop, in exactly this order

1. If ACTION is `cap_stop`, write `"$OUT/cap-stop.txt"` with these four lines:
   `hours=$(lib hours "$LEDGER")`, `iteration=$IT_NOW`, `now: $(lib project "$LEDGER" "$SAMPLES" "$N" "$NEXT_N")`,
   `tripped: <the text of "$OUT/.cap-pending" if that file exists, else the word none>`.
   If ACTION is `stopped`: `echo "CLOUD STOPPED unfinished"`.
2. `stop_loop`.
3. `rm -f "$OUT/.cap-pending"`.
4. `lib manifest "$OUT"` (always after steps 1 to 3; `restarts.txt` and `cap-stop.txt` must be in it).
5. If ACTION is `done` and `$NEXT` is not empty: `export P12R_NEXT=` then
   `exec bash "$HERE/train_cloud.sh" "${NX[@]}"`.
6. Otherwise this was the last run (for EVERY ACTION: done, cap_stop, stopped):

```bash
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
```

7. Exit code: `done` -> `exit 0`; `cap_stop` -> `exit 4`; anything else -> `exit 5`.

## Finish

Run `bash -n scripts/p12r/cloud/train_cloud.sh`, then the tests, and report the pytest summary line.

verify: python3 -m pytest tests/test_p12r_cloud_sh.py -q -p no:cacheprovider
