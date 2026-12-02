source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p09/header.inc"
# T8 steps 1-2: check_flight on every W0 flight (with --cw), then w0.py (writes $R9/w0/w0.json).
set +e
bad=0
for NAME in $(grep -v '^\s*$' "$S/w0_names.txt"); do
  read -r CKPT CTRL OFFSET EPISODES OUT CW < <(DRY=1 bash "$S/fly.sh" $NAME)
  r=$(PYTHONPATH=. $PY "$S/check_flight.py" $OUT $((1000000 + OFFSET)) $EPISODES $CTRL $CKPT --cw $CW 2>&1 | tail -1)
  rc=$?; echo "$NAME: $r"; case "$r" in *OK*) ;; *) bad=1;; esac
done
[ $bad = 0 ] || { echo "CHECK_FLIGHT FAILED; not running w0.py"; exit 9; }
$PY "$S/w0.py"; echo "w0 rc=$?"
