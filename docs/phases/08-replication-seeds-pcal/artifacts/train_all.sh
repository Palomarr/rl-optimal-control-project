source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p08/header.inc"
R8W=runs/phase08/world
for s in 3 4 5; do
  ( t=$(date +%s); bash $S/train_tf.sh $s $R8W/tf-small/seed$s; echo "tf-small seed$s rc=$? secs=$(( $(date +%s)-t ))" ) &
  ( t=$(date +%s); bash $S/train_r22.sh $s $R8W/tf-small-r22/seed$s; echo "tf-small-r22 seed$s rc=$? secs=$(( $(date +%s)-t ))" ) &
done
wait; echo ALL DONE
