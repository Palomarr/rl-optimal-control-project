source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p10/header.inc"
source "$S/pred.inc"
# T6: train tf-small seeds 6..11 (phase 08 recipe, unchanged) in parallel, then calibrate each.
set +e
SEEDS="6 7 8 9 10 11"
for s in $SEEDS; do O=$R10/world/tf-small/seed$s; [ -e $O ] && { echo "$O exists; refusing"; exit 3; }; done
for s in $SEEDS; do
  ( O=$R10/world/tf-small/seed$s
    t=$(date +%s); bash $S8/train_tf.sh $s $O; rc=$?; echo "seed $s train rc=$rc secs=$(( $(date +%s)-t ))"
    [ $rc -eq 0 ] || exit $rc
    t=$(date +%s); OMP_NUM_THREADS=1 $PY -m dreamnav calibrate --world $O/world.pt --data $VAL4 \
      --output $O/world-cal.pt > $O/calibrate.log 2>&1
    echo "seed $s calibrate rc=$? secs=$(( $(date +%s)-t ))" ) &
done
wait; echo "ALL DONE $(date +%H:%M:%S)"
