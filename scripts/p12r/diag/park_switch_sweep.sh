#!/bin/bash
# Exploratory diagnosis follow-up: the sweep behind "when the run parks and what the park value is".
#   wsl -d Ubuntu -- bash scripts/p12r/diag/park_switch_sweep.sh <seed> <first save> <audit saves...>
# Saves <first save>..40000 (every 1000) with 600-step flights, appended (so a stopped sweep resumes) -> runs/phase12r/diag-switch/s<seed>.txt, then the
# audit saves with 1550-step flights (time limit lifted) -> runs/phase12r/diag-switch/s<seed>-long.txt.
cd "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project" || exit 1
s=$1
first=$2
shift 2
out=runs/phase12r/diag-switch
mkdir -p $out
bash scripts/p12r/diag/park_switch_run.sh $s --steps 600 $(seq $first 1000 40000) >> $out/s$s.txt
echo "SWEEP600 exit=$?" >> $out/s$s.txt
bash scripts/p12r/diag/park_switch_run.sh $s "$@" > $out/s$s-long.txt
echo "SWEEP1550 exit=$?" >> $out/s$s-long.txt
