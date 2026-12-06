#!/bin/bash
#SBATCH --job-name=p12r-fly
#SBATCH --account=rob_gy_6323-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=20G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
# Phase 12r Part 2: CPU job for PyBullet flights and other GPU-free work (no GPU-hours charged). From the repo root:
#   sbatch [--time=HH:MM:SS] scripts/p12r/hpc/fly_cpu.sbatch <python args...>
#   e.g. sbatch scripts/p12r/hpc/fly_cpu.sbatch -m pytest -q tests -k test_sm_
set -uo pipefail
[ $# -ge 1 ] || { echo "FLY refused: no python arguments"; exit 2; }
P12R=${P12R:-/scratch/$USER/p12r}
REPO=$SLURM_SUBMIT_DIR
IMAGE=$(cat "$P12R/image.txt")
echo "FLY commit=$(git -C "$REPO" rev-parse HEAD) args: $*"
ARGS=$(printf ' %q' "$@")
singularity exec --overlay "$P12R/overlay.ext3":ro "$IMAGE" /bin/bash -c \
  "source /ext3/env.sh && cd '$REPO' && CUDA_VISIBLE_DEVICES= PYTHONPATH='$REPO' python$ARGS"
RC=$?
echo "FLY exit=$RC"
exit $RC
