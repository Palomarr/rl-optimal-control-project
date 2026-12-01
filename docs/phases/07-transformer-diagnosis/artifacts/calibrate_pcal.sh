# usage: calibrate_pcal.sh <seed>  — T9: planner-regime calibration of tf-small seed <seed>, then compare to stage O
source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p07/header.inc"
s=$1
out=$R7/world/tf-small-pcal/seed$s/world-pcal.pt
mkdir -p "$(dirname "$out")"
OMP_NUM_THREADS=1 $PY -m dreamnav calibrate --regime planner --world $TF6/tf-small/seed$s/world.pt --data $VALC --output "$out" > "$R7/world/tf-small-pcal/seed$s/calibrate.log" 2>&1
$PY "$S/pcal_check.py" "$out" docs/phases/07-transformer-diagnosis/artifacts/stage-o/tf-small-s$s-subgoal.json $TF6/tf-small/seed$s/world-cal.pt
