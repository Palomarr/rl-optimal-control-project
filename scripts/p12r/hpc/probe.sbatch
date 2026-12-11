#!/bin/bash
#SBATCH --job-name=p12r-probe
#SBATCH --account=rob_gy_6323-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
# Phase 12r Part 2 T14 (job batch 1): build the pools once, then the timing probe, the A1 ratio with the real
# sizes and the T13 checks on the A100. Submit from the repo root at the pushed commit:
#   sbatch scripts/p12r/hpc/probe.sbatch
# Result: $P12R/probe/probe.json (+ compile-tolerance.json, cuda-checks.json in probe.json.work) and PROBE lines here.
set -uo pipefail
P12R=${P12R:-/scratch/$USER/p12r}
POOLS=${P12R_POOLS:-/scratch/$USER/p12r-pools}
REPO=$SLURM_SUBMIT_DIR
IMAGE=$(cat "$P12R/image.txt")
py() { singularity exec --nv --overlay "$P12R/overlay.ext3":ro "$IMAGE" /bin/bash -c \
  "source /ext3/env.sh && cd '$REPO' && PYTHONPATH='$REPO' python $*"; }
echo "PROBE commit $(git -C "$REPO" rev-parse HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sed 's/^/PROBE gpu /'
mkdir -p "$P12R/probe"
py scripts/p12r/timing_probe.py --build-pools --pools "$POOLS" --workers 12 || { echo "PROBE pool build failed"; exit 3; }
py scripts/p12r/timing_probe.py --pools "$POOLS" --out "$P12R/probe/probe.json" 2>"$P12R/probe/probe.err"
RC=$?
tail -5 "$P12R/probe/probe.err" | sed 's/^/PROBE stderr /'
echo "PROBE exit=$RC"
exit $RC
