#!/bin/bash
# Train the phase 02 world-model matrix: five data configurations x seeds 0-2.
# usage (from the repository root): scripts/run_world_matrix.sh EPOCHS
if [ $# -ne 1 ]; then echo "usage: run_world_matrix.sh EPOCHS"; exit 2; fi
EPOCHS=$1
PY="$HOME/venvs/dreamnav/bin/python"
[ -x "$PY" ] || PY=python3
ROOT=runs/world-matrix
BASE=data/flights-local
CHALLENGE=data/flights-challenge
CONFIGS="base challenge base-half challenge-half mixed"

arguments() {
  case $1 in
    base) echo "--data $BASE";;
    challenge) echo "--data $CHALLENGE";;
    base-half) echo "--data $BASE --train-transitions 100000";;
    challenge-half) echo "--data $CHALLENGE --train-transitions 100000";;
    mixed) echo "--data $BASE $CHALLENGE --train-transitions 100000";;
  esac
}

# A checkpoint without training.json is a run that died: stop before launching anything.
for seed in 0 1 2; do
  for config in $CONFIGS; do
    target=$ROOT/$config/seed$seed
    if [ -e $target/world.pt ] && [ ! -e $target/training.json ]; then
      echo "incomplete run (world.pt without training.json): $target"
      exit 1
    fi
  done
done

failed=0
for seed in 0 1 2; do
  pids=()
  for config in $CONFIGS; do
    target=$ROOT/$config/seed$seed
    if [ -e $target/training.json ]; then echo "skip $target"; continue; fi
    mkdir -p $target
    $PY -m dreamnav train-world $(arguments $config) --epochs $EPOCHS --seed $seed --output $target > $target/train.log 2>&1 &
    pids+=($!)
    echo "started $target (pid $!)"
  done
  for pid in "${pids[@]}"; do
    wait $pid || { echo "run with pid $pid failed"; failed=1; }
  done
done
exit $failed
