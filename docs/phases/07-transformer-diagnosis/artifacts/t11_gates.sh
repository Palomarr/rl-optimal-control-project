source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p07/header.inc"
set +e
T=/tmp/p07-t11; rm -rf $T; mkdir -p $T
echo "HEAD $(git rev-parse --short HEAD); dreamnav/scripts dirty: $(git status --porcelain dreamnav scripts tests | wc -l)"
echo '=== full suite'; $PY -m pytest -q -p no:cacheprovider 2>&1 | tail -2
echo '=== flight golden'; rm -rf $G/gru-B-head; bash $S/golden_fly.sh $G/gru-B-head >$T/fly.log 2>&1; echo "golden_fly rc=$?"
echo '--- p07 gru-B vs head'; $PY $S/compare_golden.py $G/gru-B $G/gru-B-head 2>&1 | tail -1; echo "rc=${PIPESTATUS[0]}"
cp -r $G/gru-B-head $T/bad-fly
$PY - <<PYEOF
import csv
p='$T/bad-fly/episodes.csv'
f=open(p,newline=''); rd=csv.DictReader(f); rows=list(rd); names=rd.fieldnames; f.close()
flip={'True':'False','False':'True'}; rows[0]['success']=flip[rows[0]['success']]
f=open(p,'w',newline=''); w=csv.DictWriter(f,names); w.writeheader(); w.writerows(rows); f.close()
PYEOF
echo '--- known-bad fly'; $PY $S/compare_golden.py $G/gru-B $T/bad-fly 2>&1 | tail -1; echo "rc=${PIPESTATUS[0]}"
echo '=== training golden'; rm -rf $G/smoke-train-head; bash $S/golden_train.sh $G/smoke-train-head >$T/train.log 2>&1; echo "golden_train rc=$?"
echo '--- smoke-train-a vs head'; $PY $S/compare_world.py $G/smoke-train-a $G/smoke-train-head 2>&1 | tail -1; echo "rc=${PIPESTATUS[0]}"
echo '=== calibration golden'; rm -rf $G/cal-head; bash $S/golden_cal.sh $G/cal-head >$T/cal.log 2>&1; echo "golden_cal rc=$?"
for f in cal-gru0 cal-tfs0; do echo "--- cal-a vs head $f"; $PY $S/compare_ckpt.py $G/cal-a/$f.pt $G/cal-head/$f.pt 2>&1 | tail -1; echo "rc=${PIPESTATUS[0]}"; done
$PY - <<PYEOF
import torch,os
c=torch.load(os.path.expanduser('~/dreamnav-golden/p07/cal-a/cal-gru0.pt'),map_location='cpu',weights_only=False)
c['collision_a']=c['collision_a']+1e-9; torch.save(c,'$T/bad-cal.pt')
PYEOF
echo '--- known-bad cal'; $PY $S/compare_ckpt.py $G/cal-a/cal-gru0.pt $T/bad-cal.pt 2>&1 | tail -1; echo "rc=${PIPESTATUS[0]}"
echo '=== done'
