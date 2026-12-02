# usage: fit_r.sh  — T6: arm R (de-duplicated planner Platt) fits, seeds 0-5, two at a time
source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p09/header.inc"
source "$S/pred.inc"
fit() {
  s=$1
  if [ $s -le 2 ]; then src=$TF6/tf-small/seed$s/world.pt; else src=$R8W/tf-small/seed$s/world.pt; fi
  d=$R9/world/tf-small-pcalr/seed$s
  mkdir -p $d
  OMP_NUM_THREADS=2 $PY -m dreamnav calibrate --regime planner --dedupe --world $src --data $VALC \
    --output $d/world-pcalr.pt > $d/calibrate.log 2>&1
  echo "seed $s rc=$? $(date +%T)"
}
for pair in "0 1" "2 3" "4 5"; do
  set -- $pair
  fit $1 & fit $2 & wait
done
echo "fit_r done $(date +%T)"
