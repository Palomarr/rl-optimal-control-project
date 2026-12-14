#!/bin/bash
# Exploratory diagnosis follow-up: park_switch_probe on one as-specified S-mlp seed, the given saves.
#   wsl -d Ubuntu -- bash scripts/p12r/diag/park_switch_run.sh 0 1000 2000 ...
#   wsl -d Ubuntu -- bash scripts/p12r/diag/park_switch_run.sh 0 --steps 600 1000 2000 ...
# With --steps 600 the flight stops at the time limit: late_* and `real` are cut off there.
source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/header.inc"
s=$1
shift
steps=1550
if [ "$1" = "--steps" ]; then
  steps=$2
  shift 2
fi
$PY scripts/p12r/diag/park_switch_probe.py --run ~/p12r-cloud/spec/runs/mlp-s$s --steps $steps --saves "$@" 2>&1 \
  | grep --line-buffered -E "^PSP|Error|error|Traceback|assert"
