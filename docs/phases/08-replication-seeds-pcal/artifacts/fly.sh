# Phase 08 flight driver: fly.sh NAME. CKPT, controller and span are derived from NAME, never passed.
# Fresh span 1380000-1380149 (150 courses); stage M span 1370000-1370074 (75). SMOKE=1 -> 1950000-1950004 in /tmp.
# DRY=1 prints "CKPT CONTROLLER OFFSET EPISODES OUT" and exits 0.
set -uo pipefail
cd "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
PY=~/venvs/dreamnav/bin/python; export PYTHONPATH=.
PRED=${PRED:-a0cece08a881a9646650433d6e5866a6e56b1b2c}; ST=runs/phase05/stopping-table.json
L5=runs/world-v2-matrix/mixed+mpc-lead5; TF6=runs/phase06/world; R7=runs/phase07; R8=runs/phase08; R8W=$R8/world
S='/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p08'
NAME=$1; NOFB=""; mkdir -p ~/p08-logs
seed() { s=${NAME#$1}; s=${s%$2}; }
BENCH=runs/phase06/bench.json; GATE=$TF6/tf-small/seed0/world-cal.pt; CTRL=mpc+subgoal; OFFSET=380000; EPISODES=150; OUT=$R8/$NAME
case $NAME in
  gru-[ABC]-seed[012])
    seed gru-?-seed ""; CKPT=$L5/seed$s/world-cal.pt; GATE=$L5/seed0/world-cal.pt
    case ${NAME:4:1} in A) CTRL=mpc;; B) CTRL=mpc+subgoal;; C) CTRL=mpc+veto;; esac;;
  tf-small-r22-seed[0-5]-B)
    seed tf-small-r22-seed -B; BENCH=$R7/bench-r22.json; GATE=$R7/world/tf-small-r22/seed0/world-cal.pt
    if [ $s -le 2 ]; then CKPT=$R7/world/tf-small-r22/seed$s/world-cal.pt; else CKPT=$R8W/tf-small-r22/seed$s/world-cal.pt; fi;;
  tf-small-pcal-seed[0-5]-B)
    seed tf-small-pcal-seed -B
    if [ $s -le 2 ]; then CKPT=$R7/world/tf-small-pcal/seed$s/world-pcal.pt; else CKPT=$R8W/tf-small-pcal/seed$s/world-pcal.pt; fi;;
  tf-small-seed[0-5]-B)
    seed tf-small-seed -B
    if [ $s -le 2 ]; then CKPT=$TF6/tf-small/seed$s/world-cal.pt; else CKPT=$R8W/tf-small/seed$s/world-cal.pt; fi;;
  pcal-nofb-seed[012]-M|tf-small-nofb-seed[012]-M)
    v=${NAME%-seed*}; seed $v-seed -M; CKPT=$R8/stage-m/$v/seed$s/world.pt
    OFFSET=370000; EPISODES=75; OUT=$R8/stage-m/$NAME; NOFB=--nofb;;
  *) echo "unknown name $NAME"; exit 8;; esac
if [ "${SMOKE:-0}" = 1 ]; then OFFSET=950000; EPISODES=5; OUT=/tmp/p08-smoke/$NAME; fi
FIRST=$((1000000 + OFFSET))
if [ "${DRY:-0}" = 1 ]; then echo "$CKPT $CTRL $OFFSET $EPISODES $OUT"; exit 0; fi
test ! -e $OUT || { echo "$OUT exists; refusing to refly"; exit 3; }
test -f "$CKPT" || { echo "$CKPT missing"; exit 4; }
[ -z "$(git status --porcelain -- dreamnav scripts)" ] || { echo "code tree dirty; refusing"; exit 5; }
git merge-base --is-ancestor $PRED HEAD 2>/dev/null || { echo "predictions not committed; refusing"; exit 6; }
$PY -c "import json,sys; rows=[r for r in json.load(open('$BENCH')) if r['world']=='$GATE']; assert len(rows)==1 and rows[0]['p95_ms']<100, rows" \
  || { echo "latency gate not passed for $NAME; refusing"; exit 9; }
mkdir -p "$(dirname "$OUT")"
$PY -m dreamnav evaluate --scenario challenge --controllers $CTRL --world $CKPT --stop-table $ST --step-log \
  --split val --layout-offset $OFFSET --episodes $EPISODES --seed 0 --output $OUT > ~/p08-logs/$NAME.log 2>&1
rc=$?; echo "flew $NAME rc=$rc $(date +%H:%M:%S)"; [ $rc -eq 0 ] || { tail -5 ~/p08-logs/$NAME.log; exit $rc; }
$PY "$S/check_flight.py" $OUT $FIRST $EPISODES $CTRL $CKPT $NOFB
