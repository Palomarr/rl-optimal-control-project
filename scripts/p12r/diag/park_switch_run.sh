#!/bin/bash
# Exploratory diagnosis follow-up: park_switch_probe on one as-specified S-mlp seed, the given saves.
#   wsl -d Ubuntu -- bash scripts/p12r/diag/park_switch_run.sh 0 1000 2000 ...
source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/header.inc"
s=$1
shift
$PY scripts/p12r/diag/park_switch_probe.py --run ~/p12r-cloud/spec/runs/mlp-s$s --saves "$@" 2>&1 \
  | grep -E "^PSP|Error|error|Traceback|assert"
