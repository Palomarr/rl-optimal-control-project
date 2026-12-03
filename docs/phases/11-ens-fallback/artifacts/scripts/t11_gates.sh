source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
# T11 gates at the final head: smoke 5 (goldens re-flown to /tmp, compared to $G10), no-flag E-a smoke == T0 reference.
set +e
echo "HEAD $(git rev-parse --short HEAD)"
rm -rf /tmp/p11-t11g; mkdir -p /tmp/p11-t11g
bash $S7/golden_fly.sh /tmp/p11-t11g/gru > /tmp/p11-t11g/gru.log 2>&1
$PY "$S7/compare_golden.py" $G10/gru-B-final /tmp/p11-t11g/gru | tail -1; echo "GRU_GOLDEN rc=${PIPESTATUS[0]}"
bash $S8/golden_tfs.sh /tmp/p11-t11g/tfs > /tmp/p11-t11g/tfs.log 2>&1
$PY "$S7/compare_golden.py" $G10/tfs-final /tmp/p11-t11g/tfs | tail -1; echo "TFS_GOLDEN rc=${PIPESTATUS[0]}"
$PY -m dreamnav evaluate --scenario challenge --controllers mpc+subgoal --world $EA --stop-table $ST --step-log \
  --split val --layout-offset 950000 --episodes 5 --seed 0 --output /tmp/p11-t11g/ens-a \
  --ensemble-config $R10/ens/E-a/ensemble.json > /tmp/p11-t11g/ens-a.log 2>&1
echo "ens-a evaluate rc=$?"
$PY "$S7/compare_golden.py" ~/p11-smoke/ref/ens-a /tmp/p11-t11g/ens-a | tail -1; echo "NOFLAG_EA rc=${PIPESTATUS[0]}"
