# T7 steps 4 (records + recipe), 5 (teacher calibration), 6 (pcal fits), 7 (pcal checks), 8 (smoke 3)
source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p08/header.inc"
set +e
R8W=runs/phase08/world
echo "=== training records + recipe"
for v in tf-small tf-small-r22; do for s in 3 4 5; do
  d=$R8W/$v/seed$s; ref=$TF6/tf-small/seed0/training.json; [ $v = tf-small-r22 ] && ref=$R7/world/tf-small-r22/seed0/training.json
  $PY -c "import json;d=json.load(open('$d/training.json'));print('$v seed$s best_epoch',d['best_epoch'],'stopped',d['stopped_epoch'],'secs',round(d['seconds']),'best_val_loss',d['best_val_loss'])"
  $PY $S/check_recipe.py $d/training.json $ref | tail -1
done; done
echo "=== teacher calibration"
for v in tf-small tf-small-r22; do for s in 3 4 5; do
  d=$R8W/$v/seed$s
  ( test ! -e $d/world-cal.pt && $PY -m dreamnav calibrate --world $d/world.pt --data $VAL4 --output $d/world-cal.pt > $d/calibrate.log 2>&1; echo "calibrate $v seed$s rc=$?" ) &
done; done; wait
for v in tf-small tf-small-r22; do for s in 3 4 5; do
  $PY -c "import torch;c=torch.load('$R8W/$v/seed$s/world-cal.pt',weights_only=True,map_location='cpu');print('$v seed$s a=%.6f b=%.6f thr=%.4f'%(float(c['collision_a']),float(c['collision_b']),c['risk_threshold']))"
done; done
echo "=== pcal fits"
for s in 3 4 5; do
  o=$R8W/tf-small-pcal/seed$s; mkdir -p $o
  ( test ! -e $o/world-pcal.pt && $PY -m dreamnav calibrate --regime planner --world $R8W/tf-small/seed$s/world.pt --data $VALC --output $o/world-pcal.pt > $o/calibrate.log 2>&1; echo "pcal seed$s rc=$?" ) &
done
( $PY -m dreamnav calibrate --regime planner --world $R8W/tf-small/seed3/world.pt --data $VALC --output /tmp/p08-t7/pcal3b.pt > /tmp/p08-t7/pcal3b.log 2>&1; echo "pcal3b rc=$?" ) &
wait
echo "=== pcal checks"
for s in 3 4 5; do
  $PY -c "import torch;c=torch.load('$R8W/tf-small-pcal/seed$s/world-pcal.pt',weights_only=True,map_location='cpu');print('pcal seed$s a=%.6f b=%.6f thr=%.4f'%(float(c['collision_a']),float(c['collision_b']),c['risk_threshold']))"
  $PY $S/pcal_check8.py $R8W/tf-small-pcal/seed$s/world-pcal.pt $R8W/tf-small/seed$s/world.pt 2>&1 | grep -E "logits=|OK|FAIL"; echo "check seed$s rc=${PIPESTATUS[0]}"
done
echo "=== smoke 3"; $PY $S7/compare_ckpt.py $R8W/tf-small-pcal/seed3/world-pcal.pt /tmp/p08-t7/pcal3b.pt 2>&1 | tail -2; echo rc=${PIPESTATUS[0]}
echo T7 POST DONE
