source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p10/header.inc"
# Phase 10 flight driver: fly.sh NAME. Checkpoints, config, span are derived from NAME, never passed.
# Fresh span 1400000-1400149 (150); screen span 1370000-1370074 (75). SMOKE=1 -> 1950000-1950004 in ~/p10-smoke/fly.
# DRY=1 prints "<CKPT...> | CTRL OFFSET EPISODES OUT EXTRA" and exits 0.
set +e
NAME=${1:-}; EXTRA=""; mkdir -p ~/p10-logs; LOG=~/p10-logs/$NAME.log; [ "${SMOKE:-0}" = 1 ] && LOG=~/p10-logs/smoke-$NAME.log
T=$TF6/tf-small; N=$R10/world/tf-small
tfs() { if [ $1 -le 2 ]; then echo $T/seed$1/world-cal.pt; elif [ $1 -le 5 ]; then echo $R8W/tf-small/seed$1/world-cal.pt; else echo $N/seed$1/world-cal.pt; fi; }
ens() { CKPT="$*"; }
BENCH=runs/phase06/bench.json; GATE=$T/seed0/world-cal.pt; CTRL=mpc+subgoal; OFFSET=400000; EPISODES=150; OUT=$R10/$NAME; ENSEMBLE=0
base=$NAME; SCREEN=0
case $NAME in *-SCR) base=${NAME%-SCR}-B; SCREEN=1;; ens-a-E1) base=ens-a-B; SCREEN=1;; esac
if [ $SCREEN = 1 ] && ! [[ $NAME =~ ^tf-small-seed([6-9]|1[01])-SCR$ || $NAME = ens-a-E1 ]]; then echo "unknown name $NAME"; exit 8; fi
EA="$(tfs 0) $(tfs 1) $(tfs 2)"; EB="$(tfs 3) $(tfs 4) $(tfs 5)"; EC="$(tfs 6) $(tfs 7) $(tfs 8)"
GE="$L5/seed0/world-cal.pt $L5/seed1/world-cal.pt $L5/seed2/world-cal.pt"
if [[ $base =~ ^gru-B-seed([012])$ ]]; then CKPT=$L5/seed${BASH_REMATCH[1]}/world-cal.pt; GATE=$L5/seed0/world-cal.pt
elif [[ $base =~ ^tf-small-seed([0-9]|1[01])-B$ ]]; then CKPT=$(tfs ${BASH_REMATCH[1]})
else
  case $base in
    ens-a-B) CKPT=$EA; E=E-a;; ens-b-B) CKPT=$EB; E=E-b;; ens-c-B) CKPT=$EC; E=E-c;; gru-ens-B) CKPT=$GE; E=G-E;;
    *) echo "unknown name $NAME"; exit 8;; esac
  ENSEMBLE=1; EXTRA="--ensemble-config $R10/ens/$E/ensemble.json"
fi
[ $SCREEN = 1 ] && { OFFSET=370000; EPISODES=75; OUT=$R10/screen/$NAME; }
if [ "${SMOKE:-0}" = 1 ]; then OFFSET=950000; EPISODES=5; OUT=~/p10-smoke/fly/$NAME; fi
FIRST=$((1000000 + OFFSET))
if [ "${DRY:-0}" = 1 ]; then echo "$CKPT | $CTRL $OFFSET $EPISODES $OUT $EXTRA"; exit 0; fi
test ! -e $OUT || { echo "$OUT exists; refusing to refly"; exit 3; }
for c in $CKPT ${EXTRA#--ensemble-config }; do test -f "$c" || { echo "$c missing"; exit 4; }; done
[ -z "$(git status --porcelain -- dreamnav scripts)" ] || { echo "code tree dirty; refusing"; exit 5; }
source "$S/pred.inc"
if [ $ENSEMBLE = 0 ]; then
  $PY -c "import json,sys; rows=[r for r in json.load(open('$BENCH')) if r['world']=='$GATE']; assert len(rows)==1 and rows[0]['p95_ms']<100, rows" \
    || { echo "latency gate not passed for $NAME; refusing"; exit 9; }
fi
mkdir -p "$(dirname "$OUT")"
$PY -m dreamnav evaluate --scenario challenge --controllers $CTRL --world $CKPT --stop-table $ST --step-log \
  --split val --layout-offset $OFFSET --episodes $EPISODES --seed 0 --output $OUT $EXTRA > $LOG 2>&1
rc=$?; echo "flew $NAME rc=$rc $(date +%H:%M:%S)"; [ $rc -eq 0 ] || { tail -5 $LOG; exit $rc; }
$PY "$S/check_flight.py" $OUT $FIRST $EPISODES $CTRL $CKPT $EXTRA
