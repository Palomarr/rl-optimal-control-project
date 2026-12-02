source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p10/header.inc"
# T6 step 3: calibrate --ensemble for E-a, E-b, E-c (tf-small) and G-E (GRU) on $VAL4. Existing outputs are re-checked, never overwritten.
set +e
T=$TF6/tf-small; N=$R10/world/tf-small
declare -A M=(
  [E-a]="$T/seed0/world-cal.pt $T/seed1/world-cal.pt $T/seed2/world-cal.pt"
  [E-b]="$R8W/tf-small/seed3/world-cal.pt $R8W/tf-small/seed4/world-cal.pt $R8W/tf-small/seed5/world-cal.pt"
  [E-c]="$N/seed6/world-cal.pt $N/seed7/world-cal.pt $N/seed8/world-cal.pt"
  [G-E]="$L5/seed0/world-cal.pt $L5/seed1/world-cal.pt $L5/seed2/world-cal.pt")
fail=0
for e in E-a E-b E-c G-E; do
  J=$R10/ens/$e/ensemble.json
  if [ -e $J ]; then echo "$e exists: verifying"; else
    mkdir -p $R10/ens/$e; t=$(date +%s)
    $PY -m dreamnav calibrate --ensemble ${M[$e]} --data $VAL4 --output $J > $R10/ens/$e/calibrate.log 2>&1
    echo "$e calibrate rc=$? secs=$(( $(date +%s)-t ))"; fi
  $PY $S/ens_check.py $J ${M[$e]} || fail=1
done
$PY $S/ens_check.py --same $R10/ens/E-a/ensemble.json ~/p10-smoke/t1/ens-a.json || fail=1
exit $fail
