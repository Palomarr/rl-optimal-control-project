# T8/T9: fly_batch.sh <names-file> — four flights at a time; one failure never stops the others.
# Per name: skip if in skip.txt; skip if check_flight.py passes on its output; move a summary-less output aside.
S='/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11'
export S
one() {
  NAME=$1; cd "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
  PY=~/venvs/dreamnav/bin/python; LOG=~/p11-logs/batch.out
  if grep -qx -- "$NAME" "$S/skip.txt" 2>/dev/null; then echo "skipped $NAME $(date +%H:%M:%S)" >> $LOG; return 0; fi
  R=$(DRY=1 bash "$S/fly.sh" $NAME); rc=$?; [ $rc = 0 ] || { echo "routed $NAME rc=$rc $(date +%H:%M:%S)" >> $LOG; return 0; }
  CKPT=${R%% | *}; read -r CTRL OFFSET EPISODES OUT EXTRA <<< "${R#* | }"
  if [ -f "$OUT/summary.json" ] && PYTHONPATH=. $PY "$S/check_flight.py" $OUT $((1000000 + OFFSET)) $EPISODES $CTRL $CKPT $EXTRA > /dev/null 2>&1; then
    echo "done $NAME $(date +%H:%M:%S)" >> $LOG; return 0; fi
  if [ -e "$OUT" ] && [ ! -f "$OUT/summary.json" ]; then
    AB=runs/phase11/aborted; [ "${SMOKE:-0}" = 1 ] && AB=~/p11-smoke/aborted
    mkdir -p $AB; mv "$OUT" "$AB/$NAME-$(date +%Y%m%d-%H%M%S)"; echo "aborted $NAME $(date +%H:%M:%S)" >> $LOG; fi
  bash "$S/fly.sh" $NAME >> ~/p11-logs/$NAME.fly.out 2>&1; rc=$?
  echo "flew $NAME rc=$rc $(date +%H:%M:%S)" >> $LOG
  return 0
}
export -f one
mkdir -p ~/p11-logs
P=4
grep -v '^\s*$' "$1" | xargs -P $P -I{} bash -c 'one "$@"' _ {}
echo "BATCH DONE $(date +%H:%M:%S)" >> ~/p11-logs/batch.out
