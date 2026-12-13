#!/bin/bash
# Exploratory diagnosis: succ_grad_probe on one S-mlp seed, as-specified vs nosucc, saves 4000 / 37000 / 74999.
#   wsl -d Ubuntu -- bash scripts/p12r/diag/succ_grad_run.sh 0
source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/header.inc"
s=$1
A=~/p12r-cloud/spec/runs/mlp-s$s
B=~/p12r-cloud/rent-mlp-s$s-nosucc
$PY scripts/p12r/diag/succ_grad_probe.py --park $A/ckpt-074999 \
  --spec $A/ckpt-004000 --nosucc $B/ckpt-004000 \
  --spec $A/ckpt-037000 --nosucc $B/ckpt-037000 \
  --spec $A/ckpt-074999 --nosucc $B/ckpt-074999 2>&1 | grep -E "^SGP|Error|error|Traceback" | head -80
