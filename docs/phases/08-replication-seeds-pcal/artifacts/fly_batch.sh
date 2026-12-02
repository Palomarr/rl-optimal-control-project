# T8 step 4: fly_batch.sh <names-file> — four flights at a time (T1 verdict); one failure never stops the others.
# Per name: skip if in skip.txt; skip if check_flight.py passes on its output; move a summary-less output aside.
S='/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p08'
export S
one() {
  NAME=$1; cd "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
  PY=~/venvs/dreamnav/bin/python; LOG=~/p08-logs/batch.out
  if grep -qx -- "$NAME" "$S/skip.txt" 2>/dev/null; then echo "skipped $NAME $(date +%H:%M:%S)" >> $LOG; return 0; fi
  read -r CKPT CTRL OFFSET EPISODES OUT < <(DRY=1 bash "$S/fly.sh" $NAME) || { echo "flew $NAME rc=8 $(date +%H:%M:%S)" >> $LOG; return 0; }
  NOFB=""; case $NAME in *-M) NOFB=--nofb;; esac
  if [ -f "$OUT/summary.json" ] && PYTHONPATH=. $PY "$S/check_flight.py" $OUT $((1000000 + OFFSET)) $EPISODES $CTRL $CKPT $NOFB > /dev/null 2>&1; then
    echo "done $NAME $(date +%H:%M:%S)" >> $LOG; return 0; fi
  if [ -e "$OUT" ] && [ ! -f "$OUT/summary.json" ]; then
    AB=runs/phase08/aborted; [ "${SMOKE:-0}" = 1 ] && AB=/tmp/p08-smoke/aborted
    mkdir -p $AB; mv "$OUT" "$AB/$NAME-$(date +%Y%m%d-%H%M%S)"; echo "aborted $NAME $(date +%H:%M:%S)" >> $LOG; fi
  bash "$S/fly.sh" $NAME >> ~/p08-logs/$NAME.fly.out 2>&1; rc=$?
  echo "flew $NAME rc=$rc $(date +%H:%M:%S)" >> $LOG
  return 0
}
export -f one
mkdir -p ~/p08-logs
P=4
grep -v '^\s*$' "$1" | xargs -P $P -I{} bash -c 'one "$@"' _ {}
echo "BATCH DONE $(date +%H:%M:%S)" >> ~/p08-logs/batch.out
