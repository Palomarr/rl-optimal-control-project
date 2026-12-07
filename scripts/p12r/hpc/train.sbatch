#!/bin/bash
#SBATCH --job-name=p12r-train
#SBATCH --account=rob_gy_6323-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
# Phase 12r Part 2 T14/T16: one training run. Submit from the repo root at the pushed commit:
#   sbatch --time=HH:MM:SS scripts/p12r/hpc/train.sbatch ARM SEED N OUT [VARIANT]     ARM = mlp | gru | ppo
# VARIANT (spec section 12, S arms only): empty = the code of the main runs; nosucc = --no-success-term.
# S arms stop 30 min before the job's time limit (--wall-limit) and write resume.pt; P-gpu resumes from its last
# checkpoint. An unfinished run that made progress resubmits itself with the same time limit (at most
# P12R_MAX_RESUB times, default 8). The budget is charged for --time x 1 GPU, so always pass --time.
set -uo pipefail
limit_s() {  # Slurm time limit "M", "M:S", "H:M:S", "D-H", "D-H:M", "D-H:M:S" -> seconds; empty if not a time
  echo "$1" | awk -F'[-:]' '
    !/^[0-9]+(-[0-9]+)?(:[0-9]+)*$/ { exit }
    /-/ { print $1*86400 + $2*3600 + $3*60 + $4; exit }
    NF==1 { print $1*60 } NF==2 { print $1*60 + $2 } NF==3 { print $1*3600 + $2*60 + $3 }'
}
if [ "${P12R_SELFTEST:-0}" = 1 ]; then   # P12R_SELFTEST=1 bash scripts/p12r/hpc/train.sbatch
  for t in 30 30:10 12:00:00 1-09 1-09:30 1-09:30:05 UNLIMITED ""; do echo "$t => $(limit_s "$t")"; done
  exit 0
fi
ARM=${1:?ARM} SEED=${2:?SEED} N=${3:?N} OUT=${4:?OUT} VARIANT=${5:-}
case "$VARIANT" in
  "") FLAGS="" ;;
  nosucc) FLAGS="--no-success-term" ;;
  *) echo "TRAIN refused: unknown VARIANT '$VARIANT' (empty or nosucc)"; exit 2 ;;
esac
[ -z "$VARIANT" ] || [ "$ARM" != ppo ] || { echo "TRAIN refused: VARIANT is for the S arms, not ppo"; exit 2; }
P12R=${P12R:-/scratch/$USER/p12r}
POOLS=${P12R_POOLS:-/scratch/$USER/p12r-pools}
REPO=$SLURM_SUBMIT_DIR
IMAGE=$(cat "$P12R/image.txt")
py() { singularity exec --nv --overlay "$P12R/overlay.ext3":ro "$IMAGE" /bin/bash -c \
  "source /ext3/env.sh && cd '$REPO' && PYTHONPATH='$REPO' python $*"; }
TL=$(squeue -h -j "$SLURM_JOB_ID" -o %l)
SECS=$(limit_s "$TL")
[ -n "$SECS" ] && [ "$SECS" -gt 3600 ] || { echo "TRAIN refused: time limit '$TL' is not a time above 1 h"; exit 2; }
WALL=$((SECS - 1800))
mkdir -p "$OUT"
# A run is bit-reproducible only on one node type (rounding differs between CPUs and GPUs), so every job of a run,
# the self-resubmitted ones included, stays on the partition of its first job, recorded in OUT/partition.txt.
PART=${SLURM_JOB_PARTITION:?}
if [ -f "$OUT/partition.txt" ]; then
  FIRST=$(cat "$OUT/partition.txt")
  [ "$FIRST" = "$PART" ] || { echo "TRAIN refused: $OUT was started on partition '$FIRST', this job is on '$PART'"; exit 2; }
else
  echo "$PART" > "$OUT/partition.txt"
fi
progress() {  # iterations (S arms) or transitions (ppo) reached so far; 0 before the first save
  if [ "$ARM" = ppo ]; then
    cat "$OUT"/ckpt-*/training.json 2>/dev/null | python3 -c '
import sys, json
t = [json.loads(x)["transitions"] for x in sys.stdin.read().replace("}{", "}\n{").split("\n") if x.strip()]
print(max(t) if t else 0)'
  elif [ -f "$OUT/resume.pt" ]; then
    py -c "\"import torch; print(torch.load('$OUT/resume.pt', map_location='cpu', mmap=True, weights_only=False)['iteration'])\"" | tail -1
  else
    echo 0
  fi
}
echo "TRAIN arm=$ARM seed=$SEED N=$N out=$OUT limit=$TL wall_limit_s=$WALL commit=$(git -C "$REPO" rev-parse HEAD)"
[ -z "$VARIANT" ] || echo "TRAIN variant=$VARIANT flags=$FLAGS"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sed 's/^/TRAIN gpu /'
HW="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) | $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ *//')"
echo "TRAIN partition=$PART node=$(hostname) hardware: $HW"
if [ -f "$OUT/hardware.txt" ] && [ "$(cat "$OUT/hardware.txt")" != "$HW" ]; then
  echo "TRAIN WARNING hardware changed within the partition (first job: $(cat "$OUT/hardware.txt")): this run is no longer bit-reproducible"
fi
[ -f "$OUT/hardware.txt" ] || echo "$HW" > "$OUT/hardware.txt"
BEFORE=$(progress)
echo "TRAIN progress before: $BEFORE"
if [ "$ARM" = ppo ]; then
  # S saves at iteration it (it % 1000 == 0, and the last one, N - 1) hold (it + 1) * 4096 transitions; P-gpu
  # saves at the same counts
  SAVE_AT=$(python3 -c "print(','.join(str((i + 1) * 4096) for i in sorted(set(range(0, $N, 1000)) | {$N - 1})))")
  TARGET=$(python3 -c "print(-(-$N * 4096 // 98304) * 98304)")   # the last save = the end of the run
  py -m dreamnav.supermimic.ppo_gpu --seed "$SEED" --max-transitions $((N * 4096)) --out "$OUT" \
    --save-at "$SAVE_AT" --resume --pool "$POOLS/train.pt" --score-pool "$POOLS/score.pt"
else
  TARGET=$N
  py -m dreamnav.supermimic.runner --arm "$ARM" --seed "$SEED" --max-iterations "$N" --out "$OUT" --resume \
    --pool "$POOLS/train.pt" --score-pool "$POOLS/score.pt" --wall-limit "$WALL" --compile $FLAGS
fi
RC=$?
AFTER=$(progress)
echo "TRAIN exit=$RC progress after: $AFTER target: $TARGET"
if [ "$AFTER" -ge "$TARGET" ] 2>/dev/null; then
  echo "TRAIN done"
elif [ "$RC" -eq 0 ] && [ "$AFTER" -gt "$BEFORE" ] && [ "${P12R_RESUB:-0}" -lt "${P12R_MAX_RESUB:-8}" ]; then
  cd "$REPO" && sbatch --time="$TL" --partition="$PART" --export=ALL,P12R_RESUB=$(( ${P12R_RESUB:-0} + 1 )) \
    scripts/p12r/hpc/train.sbatch "$ARM" "$SEED" "$N" "$OUT" "$VARIANT" | sed 's/^/TRAIN resubmitted: /'
else
  echo "TRAIN STOPPED unfinished (exit $RC, no progress or resubmit cap): not resubmitted"
fi
exit $RC
