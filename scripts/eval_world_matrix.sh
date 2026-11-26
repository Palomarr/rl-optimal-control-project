#!/bin/bash
# Evaluate the phase 02 world-model matrix and the shipped model on both test sets (32 evaluations).
# usage (from the repository root): scripts/eval_world_matrix.sh EPOCHS
if [ $# -ne 1 ]; then echo "usage: eval_world_matrix.sh EPOCHS"; exit 2; fi
EPOCHS=$1
PY="$HOME/venvs/dreamnav/bin/python"
[ -x "$PY" ] || PY=python3
ROOT=runs/world-matrix

# Nothing reads a test split unless exactly the fifteen finished runs are there.
runs=$(find $ROOT -name training.json -not -path "$ROOT/_*" | sort)
if [ "$(echo "$runs" | grep -c .)" -ne 15 ]; then echo "expected 15 training.json under $ROOT, found $(echo "$runs" | grep -c .)"; exit 1; fi
for file in $runs; do
  rows=$($PY -c "import json, sys; print(len(json.load(open(sys.argv[1]))['history']))" $file)
  if [ "$rows" != "$EPOCHS" ]; then echo "$file has $rows history rows, expected $EPOCHS"; exit 1; fi
  if [ ! -e $(dirname $file)/world.pt ]; then echo "no world.pt beside $file"; exit 1; fi
done

targets=""
for file in $runs; do targets="$targets $(dirname $file)/world.pt:$(dirname $file)"; done
targets="$targets runs/world/world.pt:$ROOT/shipped"
for target in $targets; do
  for test in base challenge; do
    if [ -e ${target#*:}/forecast-$test/forecast.json ]; then echo "refusing to overwrite ${target#*:}/forecast-$test/forecast.json"; exit 1; fi
  done
done

failed=0
pids=()
for target in $targets; do
  world=${target%%:*}; output=${target#*:}
  mkdir -p $output
  ( $PY -m dreamnav eval-world --world $world --data data/flights-local --split test --max-windows 100000 --output $output/forecast-base \
    && $PY -m dreamnav eval-world --world $world --data data/flights-challenge --split test --max-windows 100000 --output $output/forecast-challenge
  ) > $output/eval.log 2>&1 &
  pids+=($!)
  if [ ${#pids[@]} -ge 8 ]; then
    for pid in "${pids[@]}"; do wait $pid || failed=1; done
    pids=()
  fi
done
for pid in "${pids[@]}"; do wait $pid || failed=1; done
if [ $failed -ne 0 ]; then echo "an evaluation failed; see the eval.log files"; fi
exit $failed
