#!/bin/bash
# Exploratory diagnosis follow-up 2: park_start_probe on one as-specified S-mlp seed.
#   wsl -d Ubuntu -- bash scripts/p12r/diag/park_start_run.sh starts 0 4000 10000 ...
#   wsl -d Ubuntu -- bash scripts/p12r/diag/park_start_run.sh starts 0 --pool-first 600000 4000 ...
#   wsl -d Ubuntu -- bash scripts/p12r/diag/park_start_run.sh starts 0 --noise 0.05 4000 ...
#   wsl -d Ubuntu -- bash scripts/p12r/diag/park_start_run.sh drift 0 16000 37000 74999
source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/header.inc"
mode=$1
s=$2
shift 2
extra=""
while [ "$1" = "--pool-first" ] || [ "$1" = "--noise" ]; do
  extra="$extra $1 $2"
  shift 2
done
$PY scripts/p12r/diag/park_start_probe.py $mode --run ~/p12r-cloud/spec/runs/mlp-s$s $extra --saves "$@" 2>&1 \
  | grep --line-buffered -E "^PST|^PDR|Error|error|Traceback|assert|File "
