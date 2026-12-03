source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
# Phase 11 flight driver: fly.sh NAME (plan T5). Checkpoints, flags, span and output are derived from NAME, never passed.
# Spent span 1400000-1400149 (offset 400000: D0/FB/K0); fresh span 1410000-1410149 (offset 410000: AND/KSEL/gru-B).
# SMOKE=1 -> 1950000-1950004 in ~/p11-smoke/fly/NAME. DRY=1 prints "<CKPT...> | CTRL OFFSET EPISODES OUT EXTRA", exits 0.
# Refusals: 3 output exists, 4 missing checkpoint/config/ksel, 5 dirty dreamnav/ or scripts/, 6 PRED not an ancestor,
# 8 unknown name, 9 latency gate (single-model flights).
set +e
NAME=${1:-}; EXTRA=""; mkdir -p ~/p11-logs; LOG=~/p11-logs/$NAME.log; [ "${SMOKE:-0}" = 1 ] && LOG=~/p11-logs/smoke-$NAME.log
BENCH=runs/phase06/bench.json; GATE=$L5/seed0/world-cal.pt; CTRL=mpc+subgoal; EPISODES=150; ENSEMBLE=1
ens() { case $1 in a) CKPT=$EA; E=E-a;; c) CKPT=$EC; E=E-c;; g) CKPT=$GE; E=G-E;; esac; }
if [[ $NAME =~ ^(ens-([ac])|gru-ens)-D0$ ]]; then
  ens ${BASH_REMATCH[2]:-g}; OFFSET=400000; FLAG="--validity-stats"; OUT=$R11/d0/$NAME
elif [[ $NAME =~ ^ens-([ac])-FB$ ]]; then
  ens ${BASH_REMATCH[1]}; OFFSET=400000; FLAG="--fallback-action best-mean"; OUT=$R11/k0/$NAME
elif [[ $NAME =~ ^ens-([ac])-K([12])$ ]]; then
  ens ${BASH_REMATCH[1]}; OFFSET=400000; FLAG="--valid-quorum ${BASH_REMATCH[2]}"; OUT=$R11/k0/$NAME
elif [[ $NAME =~ ^gru-B-seed([012])$ ]]; then
  CKPT=$L5/seed${BASH_REMATCH[1]}/world-cal.pt; ENSEMBLE=0; OFFSET=410000; FLAG=""; OUT=$R11/$NAME
elif [[ $NAME =~ ^(ens-([ac])|gru-ens)-AND$ ]]; then
  ens ${BASH_REMATCH[2]:-g}; OFFSET=410000; FLAG=""; OUT=$R11/$NAME
elif [[ $NAME =~ ^(ens-([ac])|gru-ens)-KSEL$ ]]; then
  ens ${BASH_REMATCH[2]:-g}; OFFSET=410000; OUT=$R11/$NAME
  K=$($PY "$S/ksel.py") || { echo "ksel unavailable for $NAME; refusing"; exit 4; }
  FLAG="--valid-quorum $K"
else
  echo "unknown name $NAME"; exit 8
fi
[ $ENSEMBLE = 1 ] && EXTRA="--ensemble-config $R10/ens/$E/ensemble.json${FLAG:+ $FLAG}"
if [ "${SMOKE:-0}" = 1 ]; then OFFSET=950000; EPISODES=5; OUT=~/p11-smoke/fly/$NAME; fi
FIRST=$((1000000 + OFFSET))
if [ "${DRY:-0}" = 1 ]; then echo "$CKPT | $CTRL $OFFSET $EPISODES $OUT $EXTRA"; exit 0; fi
test ! -e $OUT || { echo "$OUT exists; refusing to refly"; exit 3; }
for c in $CKPT; do test -f "$c" || { echo "$c missing"; exit 4; }; done
[ $ENSEMBLE = 1 ] && { test -f $R10/ens/$E/ensemble.json || { echo "$R10/ens/$E/ensemble.json missing"; exit 4; }; }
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
