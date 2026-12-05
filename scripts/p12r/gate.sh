# Phase 12r gate run (Claude only, T15): bash scripts/p12r/gate.sh <float64|float32> [extra gate.py args]
# Reads runs/phase12r/gate-ref/log.npz; writes runs/phase12r/gate/<dtype>.json and <dtype>.log.
source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/header.inc"
D=${1:-float64}
if [ $# -gt 0 ]; then shift; fi
mkdir -p $R12R/gate
$PY -m dreamnav.gpusim.gate --log $R12R/gate-ref/log.npz --out $R12R/gate/$D.json --dtype $D "$@" 2>&1 | tee $R12R/gate/$D.log
