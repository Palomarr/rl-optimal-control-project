source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p08/header.inc"
# Phase 12r header = p08 header (cd repo, PY, PYTHONPATH, L5, ST, OMP_NUM_THREADS=1) plus the phase 12r names.
# OMP_NUM_THREADS=1 stays: PyBullet workers single-threaded; the code calls torch.set_num_threads(8) itself (T5).
S12R='/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r'; S=$S12R; R12R=runs/phase12r
GRU=$L5/seed0/world-cal.pt
DC="data/flights-challenge/train data/mpc-train-challenge/train"
DS="data/flights-local/train data/mpc-train-sparse/train"
# parking guard: never train, fly or score while data/ or runs/ is parked
for d in data runs; do
  [ -e /mnt/c/Users/Palomar/p12r-parked/$d ] && { echo "p12r-parked/$d exists: run scripts/p12r/unpark.sh"; exit 7; }
  [ -d $d ] || { echo "$d/ missing from the repo: run scripts/p12r/unpark.sh"; exit 7; }
done
