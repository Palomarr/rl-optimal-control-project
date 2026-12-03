source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p10/header.inc"
# T6 step 2 + records: recipe check of each new training.json vs seed 3's; known-bad patience 9; per-seed summary.
set +e
REF=$R8W/tf-small/seed3/training.json
for s in 6 7 8 9 10 11; do
  J=$R10/world/tf-small/seed$s/training.json
  $PY $S8/check_recipe.py $J $REF | tail -2 | tr '\n' ' '; echo "seed $s rc=${PIPESTATUS[0]}"
  $PY $S/t6_summary.py $J $R10/world/tf-small/seed$s/calibrate.log
done
mkdir -p /tmp/p10-t6; $PY -c "import json,sys; j=json.load(open(sys.argv[1])); j['patience']=9; json.dump(j,open(sys.argv[2],'w'))" $REF /tmp/p10-t6/bad.json
$PY $S8/check_recipe.py /tmp/p10-t6/bad.json $REF > /tmp/p10-t6/bad.out; echo "known-bad patience 9 rc=$? $(grep DIFF /tmp/p10-t6/bad.out)"
