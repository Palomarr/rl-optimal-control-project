# T10 step 1: threshold-1.0 (nofb) variants of pcal and tf-small seeds 0-2, with source/variant sha256
source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p08/header.inc"
for s in 0 1 2; do
  for pair in "pcal-nofb $R7/world/tf-small-pcal/seed$s/world-pcal.pt" "tf-small-nofb $TF6/tf-small/seed$s/world-cal.pt"; do
    set -- $pair; v=$1; src=$2; dst=$R8/stage-m/$v/seed$s/world.pt
    mkdir -p $R8/stage-m/$v/seed$s
    echo "$v seed$s: $($PY scripts/calibration_variant.py $src $dst 2>&1 | tail -1) src=$(sha256sum $src | cut -c1-16) variant=$(sha256sum $dst | cut -c1-16)"
  done
done
