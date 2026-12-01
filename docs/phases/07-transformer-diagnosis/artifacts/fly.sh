# Phase 07 flight driver: fly.sh NAME (arm B = mpc+subgoal; evidence span 1370000-1370074, 75 courses).
# CKPT is derived from NAME, never passed. DRY=1 prints the resolved checkpoint and bench file, then exits 0.
set -uo pipefail
cd "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
PY=~/venvs/dreamnav/bin/python; export PYTHONPATH=.
PRED=cf89dded54eefb58565668f37f4c3a5abc35cd2d; ST=runs/phase05/stopping-table.json
L5=runs/world-v2-matrix/mixed+mpc-lead5; TF6=runs/phase06/world; R7=runs/phase07
NAME=$1; OUT=$R7/$NAME; mkdir -p $R7 ~/p07-logs
case $NAME in
  tf-small-r22-seed[012]-B)  s=${NAME#tf-small-r22-seed}; s=${s%-B}; CKPT=$R7/world/tf-small-r22/seed$s/world-cal.pt
                             BENCH=$R7/bench-r22.json; GATE=$R7/world/tf-small-r22/seed0/world-cal.pt;;
  tf-small-pcal-seed[012]-B) s=${NAME#tf-small-pcal-seed}; s=${s%-B}; CKPT=$R7/world/tf-small-pcal/seed$s/world-pcal.pt
                             BENCH=runs/phase06/bench.json; GATE=$TF6/tf-small/seed0/world-cal.pt;;
  tf-small-seed[012]-B)      s=${NAME#tf-small-seed}; s=${s%-B}; CKPT=$TF6/tf-small/seed$s/world-cal.pt
                             BENCH=runs/phase06/bench.json; GATE=$TF6/tf-small/seed0/world-cal.pt;;
  gru-seed[012]-B)           s=${NAME#gru-seed}; s=${s%-B}; CKPT=$L5/seed$s/world-cal.pt
                             BENCH=runs/phase06/bench.json; GATE=$L5/seed0/world-cal.pt;;
  *) echo "unknown model in $NAME"; exit 8;; esac
if [ "${DRY:-0}" = 1 ]; then echo "CKPT=$CKPT BENCH=$BENCH GATE=$GATE"; exit 0; fi
test ! -e $OUT || { echo "$OUT exists; refusing to refly"; exit 3; }
test -f "$CKPT" || { echo "$CKPT missing"; exit 4; }
[ -z "$(git status --porcelain -- dreamnav scripts)" ] || { echo "code tree dirty; refusing"; exit 5; }
git merge-base --is-ancestor $PRED HEAD || { echo "predictions not committed; refusing"; exit 6; }
$PY -c "import json,sys; rows=[r for r in json.load(open('$BENCH')) if r['world']=='$GATE']; assert len(rows)==1 and rows[0]['p95_ms']<100, rows" \
  || { echo "latency gate not passed for $NAME; refusing"; exit 9; }
$PY -m dreamnav evaluate --scenario challenge --controllers mpc+subgoal --world $CKPT --stop-table $ST --step-log \
  --split val --layout-offset 370000 --episodes 75 --seed 0 --output $OUT > ~/p07-logs/$NAME.log 2>&1
rc=$?; echo "flew $NAME rc=$rc $(date +%H:%M:%S)"; [ $rc -eq 0 ] || { tail -5 ~/p07-logs/$NAME.log; exit $rc; }
$PY -c "import json,sys; s=json.load(open('$OUT/summary.json')); assert s['env_config']['scenario']=='challenge' and s['layout_seed_start']==1370000, s['layout_seed_start']"
