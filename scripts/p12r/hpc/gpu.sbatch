#!/bin/bash
#SBATCH --job-name=p12r-gpu
#SBATCH --account=rob_gy_6323-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
# Phase 12r Part 2: one short python command on the A100 (GPU-hours ARE charged: keep --time small). From the repo root:
#   sbatch [--time=HH:MM:SS] scripts/p12r/hpc/gpu.sbatch <python args...>
#   e.g. sbatch scripts/p12r/hpc/gpu.sbatch scripts/p12r/compile_tolerance.py --out /scratch/$USER/p12r/probe/compile-tolerance.json
#        sbatch scripts/p12r/hpc/gpu.sbatch -m dreamnav.gpusim.gate --log runs/phase12r/gate-ref/log.npz \
#          --out runs/phase12r/gate/float32-a100.json --dtype float32 --thresholds runs/phase12r/gate/fp32_thresholds.json
set -uo pipefail
[ $# -ge 1 ] || { echo "GPU refused: no python arguments"; exit 2; }
P12R=${P12R:-/scratch/$USER/p12r}
REPO=$SLURM_SUBMIT_DIR
IMAGE=$(cat "$P12R/image.txt")
echo "GPU commit=$(git -C "$REPO" rev-parse HEAD) args: $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sed 's/^/GPU gpu /'
ARGS=$(printf ' %q' "$@")
singularity exec --nv --overlay "$P12R/overlay.ext3":ro "$IMAGE" /bin/bash -c \
  "source /ext3/env.sh && cd '$REPO' && PYTHONPATH='$REPO' python$ARGS"
RC=$?
echo "GPU exit=$RC"
exit $RC
