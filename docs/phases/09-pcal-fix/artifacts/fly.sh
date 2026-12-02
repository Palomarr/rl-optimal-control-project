# Phase 09 flight driver: fly.sh NAME. CKPT, controller, span and collision weight are derived from NAME, never passed.
# Fresh span 1390000-1390149 (150 courses); stage W0 span 1370000-1370074 (75). SMOKE=1 -> 1950000-1950004 in /tmp.
# DRY=1 prints "CKPT CONTROLLER OFFSET EPISODES OUT CW" (CW = weight or -) and exits 0.
set -uo pipefail
cd "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
PY=~/venvs/dreamnav/bin/python; export PYTHONPATH=.
PRED=2b6c184a63873fa3ab196c0571667adf8d7766e9; ST=runs/phase05/stopping-table.json
[ "${P09_KGB:-}" = 1 ] && [ -n "${P09_FAKE_PRED:-}" ] && PRED=$P09_FAKE_PRED
WSEL=""
L5=runs/world-v2-matrix/mixed+mpc-lead5; TF6=runs/phase06/world; R7=runs/phase07; R8W=runs/phase08/world; R9=runs/phase09
S='/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p09'
NAME=$1; EXTRA=""; CW=-; mkdir -p ~/p09-logs
seed() { s=${NAME#$1}; s=${s%$2}; }
pcal() { if [ $s -le 2 ]; then CKPT=$R7/world/tf-small-pcal/seed$s/world-pcal.pt; else CKPT=$R8W/tf-small-pcal/seed$s/world-pcal.pt; fi; }
BENCH=runs/phase06/bench.json; GATE=$TF6/tf-small/seed0/world-cal.pt; CTRL=mpc+subgoal; OFFSET=390000; EPISODES=150; OUT=$R9/$NAME
case $NAME in
  gru-B-seed[012])
    seed gru-B-seed ""; CKPT=$L5/seed$s/world-cal.pt; GATE=$L5/seed0/world-cal.pt;;
  tf-small-seed[0-5]-B)
    seed tf-small-seed -B
    if [ $s -le 2 ]; then CKPT=$TF6/tf-small/seed$s/world-cal.pt; else CKPT=$R8W/tf-small/seed$s/world-cal.pt; fi;;
  tf-small-pcal-seed[0-5]-B)
    seed tf-small-pcal-seed -B; pcal;;
  tf-small-pcalr-seed[0-5]-B)
    seed tf-small-pcalr-seed -B; CKPT=$R9/world/tf-small-pcalr/seed$s/world-pcalr.pt;;
  tf-small-pcalw-seed[0-5]-B)
    [ -n "$WSEL" ] || { echo "weight not selected"; exit 10; }
    seed tf-small-pcalw-seed -B; pcal; CW=$WSEL; EXTRA="--collision-weight $WSEL";;
  tf-small-pcalw*-seed[012]-W0)
    w=${NAME#tf-small-pcalw}; w=${w%-seed?-W0}
    case $w in 10|5|2.5) ;; *) echo "unknown name $NAME"; exit 8;; esac
    seed tf-small-pcalw$w-seed -W0; pcal; CW=$w; EXTRA="--collision-weight $w"
    OFFSET=370000; EPISODES=75; OUT=$R9/w0/$NAME;;
  *) echo "unknown name $NAME"; exit 8;; esac
if [ "${SMOKE:-0}" = 1 ]; then OFFSET=950000; EPISODES=5; OUT=/tmp/p09-smoke/$NAME; fi
FIRST=$((1000000 + OFFSET))
if [ "${DRY:-0}" = 1 ]; then echo "$CKPT $CTRL $OFFSET $EPISODES $OUT $CW"; exit 0; fi
test ! -e $OUT || { echo "$OUT exists; refusing to refly"; exit 3; }
test -f "$CKPT" || { echo "$CKPT missing"; exit 4; }
[ -z "$(git status --porcelain -- dreamnav scripts)" ] || { echo "code tree dirty; refusing"; exit 5; }
git merge-base --is-ancestor $PRED HEAD 2>/dev/null || { echo "predictions not committed; refusing"; exit 6; }
$PY -c "import json,sys; rows=[r for r in json.load(open('$BENCH')) if r['world']=='$GATE']; assert len(rows)==1 and rows[0]['p95_ms']<100, rows" \
  || { echo "latency gate not passed for $NAME; refusing"; exit 9; }
mkdir -p "$(dirname "$OUT")"
$PY -m dreamnav evaluate --scenario challenge --controllers $CTRL --world $CKPT --stop-table $ST --step-log \
  --split val --layout-offset $OFFSET --episodes $EPISODES --seed 0 --output $OUT $EXTRA > ~/p09-logs/$NAME.log 2>&1
rc=$?; echo "flew $NAME rc=$rc $(date +%H:%M:%S)"; [ $rc -eq 0 ] || { tail -5 ~/p09-logs/$NAME.log; exit $rc; }
CWARG=""; [ "$CW" != - ] && CWARG="--cw $CW"
$PY "$S/check_flight.py" $OUT $FIRST $EPISODES $CTRL $CKPT $CWARG
