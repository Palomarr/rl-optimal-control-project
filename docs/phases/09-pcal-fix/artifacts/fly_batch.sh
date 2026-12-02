# T8/T9: fly_batch.sh <names-file> — four flights at a time (T1 verdict); one failure never stops the others.
# Per name: skip if in skip.txt; skip if check_flight.py passes on its output; move a summary-less output aside.
S='/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p09'
export S
one() {
  NAME=$1; cd "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
  PY=~/venvs/dreamnav/bin/python; LOG=~/p09-logs/batch.out
  if grep -qx -- "$NAME" "$S/skip.txt" 2>/dev/null; then echo "skipped $NAME $(date +%H:%M:%S)" >> $LOG; return 0; fi
  read -r CKPT CTRL OFFSET EPISODES OUT CW < <(DRY=1 bash "$S/fly.sh" $NAME) || { echo "flew $NAME rc=8 $(date +%H:%M:%S)" >> $LOG; return 0; }
  [ -n "$CW" ] || { echo "flew $NAME rc=10 $(date +%H:%M:%S)" >> $LOG; return 0; }
  NOFB=""; [ "$CW" != - ] && NOFB="--cw $CW"
  if [ -f "$OUT/summary.json" ] && PYTHONPATH=. $PY "$S/check_flight.py" $OUT $((1000000 + OFFSET)) $EPISODES $CTRL $CKPT $NOFB > /dev/null 2>&1; then
    echo "done $NAME $(date +%H:%M:%S)" >> $LOG; return 0; fi
  if [ -e "$OUT" ] && [ ! -f "$OUT/summary.json" ]; then
    AB=runs/phase09/aborted; [ "${SMOKE:-0}" = 1 ] && AB=/tmp/p09-smoke/aborted
    mkdir -p $AB; mv "$OUT" "$AB/$NAME-$(date +%Y%m%d-%H%M%S)"; echo "aborted $NAME $(date +%H:%M:%S)" >> $LOG; fi
  bash "$S/fly.sh" $NAME >> ~/p09-logs/$NAME.fly.out 2>&1; rc=$?
  echo "flew $NAME rc=$rc $(date +%H:%M:%S)" >> $LOG
  return 0
}
export -f one
mkdir -p ~/p09-logs
P=4
grep -v '^\s*$' "$1" | xargs -P $P -I{} bash -c 'one "$@"' _ {}
echo "BATCH DONE $(date +%H:%M:%S)" >> ~/p09-logs/batch.out
