source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
# T3: no-flag ensemble identity (t3_noflag), smoke 8 (best-mean), smoke 1 re-check at T3 code, goldens.
# Skip-and-verify. Command line = T0's E-a reference (t0_ref.sh) + the arm's flag.
set +e
mkdir -p ~/p11-smoke/t3; T=/tmp/p11-t3s; rm -rf $T; mkdir -p $T
REF=~/p11-smoke/ref/ens-a
fly() {  # OUT FLAGS...
  local o=$1; shift
  if [ -e $o ]; then echo "exists: verified $o"; else
    SECONDS=0
    $PY -m dreamnav evaluate --scenario challenge --controllers mpc+subgoal --world $EA --stop-table $ST --step-log \
      --split val --layout-offset 950000 --episodes 5 --seed 0 --output $o \
      --ensemble-config $R10/ens/E-a/ensemble.json "$@" > $T/$(basename $o).log 2>&1
    echo "evaluate $(basename $o) exit=$? wall_seconds=$SECONDS"
  fi
}
echo "== no-flag identity"
fly ~/p11-smoke/t3/noflag
$PY "$S7/compare_golden.py" $REF ~/p11-smoke/t3/noflag && echo "NOFLAG pass" || echo "NOFLAG FAIL"
echo "== smoke 8 (best-mean)"
fly ~/p11-smoke/t3/fb --fallback-action best-mean
$PY "$S/prefix_check.py" $REF ~/p11-smoke/t3/fb && echo "PREFIX8 pass" || echo "PREFIX8 FAIL"
$PY "$S/t3_smoke_check.py" ~/p11-smoke/t3/fb $REF && echo "SMOKE8 pass" || echo "SMOKE8 FAIL"
$PY "$S/t3_smoke_check.py" ~/p11-smoke/t1/q2 $REF > /dev/null; echo "KB checker on a quorum flight rc=$? (want 1)"
echo "== smoke 1 re-check at T3 code (K=3), to /tmp"
fly $T/q3 --valid-quorum 3
$PY "$S/t1_smoke_check.py" $T/q3 $T/q3-drop --zero > /dev/null && $PY "$S7/compare_golden.py" $REF $T/q3-drop > /dev/null && echo "SMOKE1_T3 pass" || echo "SMOKE1_T3 FAIL"
echo "== refusals"
$PY -m dreamnav evaluate --scenario challenge --controllers mpc+subgoal --world $EA --stop-table $ST --split val \
  --layout-offset 950000 --episodes 5 --seed 0 --output $T/bad1 --ensemble-config $R10/ens/E-a/ensemble.json \
  --fallback-action best-mean --valid-quorum 2 > $T/bad1.log 2>&1; echo "best-mean + quorum rc=$? (want 2): $(tail -1 $T/bad1.log)"
$PY -m dreamnav evaluate --scenario challenge --controllers mpc+subgoal --world $EA --stop-table $ST --split val \
  --layout-offset 950000 --episodes 5 --seed 0 --output $T/bad2 --ensemble-config $R10/ens/E-a/ensemble.json \
  --fallback-action warm-start > $T/bad2.log 2>&1; echo "warm-start rc=$? (want 2): $(tail -1 $T/bad2.log)"
if [ "${GOLDENS:-1}" = 1 ]; then
  echo "== goldens"
  g() { if [ -e $2 ]; then echo "exists: verified $2"; else bash $1 $2 > $T/$(basename $2).log 2>&1; fi; }
  g $S7/golden_fly.sh $G11/gru-B-t3
  $PY "$S7/compare_golden.py" $G11/gru-B-head $G11/gru-B-t3 > /dev/null && echo "GRU_T3 pass" || echo "GRU_T3 FAIL"
  g $S8/golden_tfs.sh $G11/tfs-t3
  $PY "$S7/compare_golden.py" $G11/tfs-head $G11/tfs-t3 > /dev/null && echo "TFS_T3 pass" || echo "TFS_T3 FAIL"
fi
