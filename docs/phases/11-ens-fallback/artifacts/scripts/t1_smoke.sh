source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
# T1 smokes 1-3 + the T1 goldens. Skip-and-verify: an existing output is never re-flown, only re-checked.
# Command line = T0's E-a reference (t0_ref.sh) + --valid-quorum K.
set +e
mkdir -p ~/p11-smoke/t1 /tmp/p11-t1s
REF=~/p11-smoke/ref/ens-a
fly() {  # K OUT
  if [ -e $2 ]; then echo "exists: verified $2"; else
    SECONDS=0
    $PY -m dreamnav evaluate --scenario challenge --controllers mpc+subgoal --world $EA --stop-table $ST --step-log \
      --split val --layout-offset 950000 --episodes 5 --seed 0 --output $2 \
      --ensemble-config $R10/ens/E-a/ensemble.json --valid-quorum $1 > /tmp/p11-t1s/q$1.log 2>&1
    echo "evaluate q$1 exit=$? wall_seconds=$SECONDS"
  fi
}
echo "== smoke 1 (K=3 = members: AND path)"
fly 3 ~/p11-smoke/t1/q3
rm -rf /tmp/p11-t1s/q3-drop
$PY "$S/t1_smoke_check.py" ~/p11-smoke/t1/q3 /tmp/p11-t1s/q3-drop --zero && \
  $PY "$S7/compare_golden.py" $REF /tmp/p11-t1s/q3-drop && echo "SMOKE1 pass" || echo "SMOKE1 FAIL"
echo "== smoke 2 (K=2)"
fly 2 ~/p11-smoke/t1/q2
$PY "$S/t1_summary_check.py" ~/p11-smoke/t1/q2/summary.json 2 $EA && echo "SUMMARY2 pass" || echo "SUMMARY2 FAIL"
$PY "$S/prefix_check.py" $REF ~/p11-smoke/t1/q2 && echo "PREFIX2 pass" || echo "PREFIX2 FAIL"
rm -rf /tmp/p11-t1s/q2-drop
$PY "$S/t1_smoke_check.py" ~/p11-smoke/t1/q2 /tmp/p11-t1s/q2-drop && echo "RESCUES2 present" || echo "RESCUES2 FAIL"
echo "== smoke 3 (refusals)"
$PY -m dreamnav evaluate --scenario challenge --controllers mpc+subgoal --world ${EA%% *} --stop-table $ST \
  --split val --layout-offset 950000 --episodes 5 --seed 0 --output /tmp/p11-t1s/one --valid-quorum 1 > /tmp/p11-t1s/one.log 2>&1
rc=$?; grep -q valid_quorum /tmp/p11-t1s/one.log && m=yes || m=no
echo "one-world K=1: exit=$rc stderr_has_valid_quorum=$m"; [ $rc -eq 2 ] && [ $m = yes ] && echo "SMOKE3a pass" || echo "SMOKE3a FAIL"
$PY -m dreamnav evaluate --scenario challenge --controllers mpc+subgoal --world $EA --stop-table $ST \
  --split val --layout-offset 950000 --episodes 5 --seed 0 --output /tmp/p11-t1s/four \
  --ensemble-config $R10/ens/E-a/ensemble.json --valid-quorum 4 > /tmp/p11-t1s/four.log 2>&1
rc=$?; echo "EA K=4: exit=$rc ($(tail -1 /tmp/p11-t1s/four.log))"; [ $rc -eq 2 ] && echo "SMOKE3b pass" || echo "SMOKE3b FAIL"
if [ "${GOLDENS:-1}" = 1 ]; then
  echo "== goldens"
  g() { if [ -e $2 ]; then echo "exists: verified $2"; else bash $1 $2; fi; }
  g $S7/golden_fly.sh $G11/gru-B-t1
  $PY "$S7/compare_golden.py" $G11/gru-B-head $G11/gru-B-t1 && echo "GRU_T1 pass" || echo "GRU_T1 FAIL"
  g $S8/golden_tfs.sh $G11/tfs-t1
  $PY "$S7/compare_golden.py" $G11/tfs-head $G11/tfs-t1 && echo "TFS_T1 pass" || echo "TFS_T1 FAIL"
fi
