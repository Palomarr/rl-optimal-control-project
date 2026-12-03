source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
# T2 smoke 4 + goldens. Skip-and-verify. Command line = T0's E-a reference (t0_ref.sh) + --validity-stats.
set +e
mkdir -p ~/p11-smoke/t2; T=/tmp/p11-t2s; rm -rf $T; mkdir -p $T
REF=~/p11-smoke/ref/ens-a; O=~/p11-smoke/t2/stats
if [ -e $O ]; then echo "exists: verified $O"; else
  SECONDS=0
  $PY -m dreamnav evaluate --scenario challenge --controllers mpc+subgoal --world $EA --stop-table $ST --step-log \
    --split val --layout-offset 950000 --episodes 5 --seed 0 --output $O \
    --ensemble-config $R10/ens/E-a/ensemble.json --validity-stats > $T/stats.log 2>&1
  echo "evaluate exit=$? wall_seconds=$SECONDS"
fi
$PY "$S7/compare_golden.py" $REF $O && echo "SMOKE4_EQ pass" || echo "SMOKE4_EQ FAIL"
PYTHONPATH=. $PY "$S/t2_smoke_check.py" $O 3 && echo "SMOKE4_ROWS pass" || echo "SMOKE4_ROWS FAIL"
# known-bad: one validity row deleted
mkdir -p $T/kb && cp $O/episodes.csv $O/steps.csv $T/kb/ && sed '2d' $O/validity.csv > $T/kb/validity.csv
PYTHONPATH=. $PY "$S/t2_smoke_check.py" $T/kb 3 > $T/kb.out; echo "KB row-deleted rc=$? (want 1)"
# known-bad 2: a row's step moved to a non-zero step (step 0 of episode 3: the reference flies there)
mkdir -p $T/kb2 && cp $O/episodes.csv $O/steps.csv $T/kb2/ && awk -F, 'BEGIN{OFS=","} NR>1 && $1==3 && !d {$3=0; d=1} {print}' $O/validity.csv > $T/kb2/validity.csv
PYTHONPATH=. $PY "$S/t2_smoke_check.py" $T/kb2 3 > $T/kb2.out; echo "KB step-moved rc=$? (want 1)"
if [ "${GOLDENS:-1}" = 1 ]; then
  echo "== goldens (to /tmp, compared to T0 heads)"
  bash $S7/golden_fly.sh $T/gru > $T/gru.log 2>&1
  $PY "$S7/compare_golden.py" $G11/gru-B-head $T/gru > /dev/null && echo "GRU_T2 pass" || echo "GRU_T2 FAIL"
  bash $S8/golden_tfs.sh $T/tfs > $T/tfs.log 2>&1
  $PY "$S7/compare_golden.py" $G11/tfs-head $T/tfs > /dev/null && echo "TFS_T2 pass" || echo "TFS_T2 FAIL"
fi
