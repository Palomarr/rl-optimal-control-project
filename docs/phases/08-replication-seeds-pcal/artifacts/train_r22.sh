source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p08/header.inc"
SIZE=small; S=$1; OUT=$2; shift 2
case $SIZE in
  small) A="--d-model 64 --layers 2 --heads 4 --feedforward 128 --context 32";;
  large) A="--d-model 128 --layers 3 --heads 4 --feedforward 256 --context 32";;
  *) exit 2;; esac
test ! -e $OUT
mkdir -p "$(dirname "$OUT")"
$PY -m dreamnav train-world --data $D --train-transitions 150000 150000 0 0 --val-data $VAL4 \
  --patience 8 --epochs 100 --rollout-burn 22 --rollout-steps 10 --lead-steps 5 --seed $S --architecture transformer $A \
  --output $OUT "$@" > $OUT.log 2>&1
