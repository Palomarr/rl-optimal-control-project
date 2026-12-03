source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
# T1 final gates after the review fixes: goldens re-flown to /tmp (not $G11) and compared to T0's heads; T1 smokes re-verified.
set +e
rm -rf /tmp/p11-t1g; mkdir -p /tmp/p11-t1g
bash $S7/golden_fly.sh /tmp/p11-t1g/gru > /tmp/p11-t1g/gru.log 2>&1
$PY "$S7/compare_golden.py" $G11/gru-B-head /tmp/p11-t1g/gru | tail -1; echo "GRU_FINAL rc=$?"
bash $S8/golden_tfs.sh /tmp/p11-t1g/tfs > /tmp/p11-t1g/tfs.log 2>&1
$PY "$S7/compare_golden.py" $G11/tfs-head /tmp/p11-t1g/tfs | tail -1; echo "TFS_FINAL rc=$?"
GOLDENS=0 bash "$S/t1_smoke.sh" 2>&1 | grep -E "pass|FAIL|exists"
