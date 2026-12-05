#!/bin/bash
#SBATCH --job-name=p12r-a1
#SBATCH --account=rob_gy_6323-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
# Phase 12r T11b A1 DECISION run (spec A8): submit from the repo root at the pushed commit.
# Prints JSON lines tagged "A1 ..."; the decision rule is applied by the user-visible log, not here.
set -uo pipefail
P12R=${P12R:-/scratch/$USER/p12r}
REPO=$SLURM_SUBMIT_DIR
IMAGE=$(cat "$P12R/image.txt")
run() {  # run <tag> <args...>
  local tag=$1 out
  shift
  out=$(singularity exec --nv --overlay "$P12R/overlay.ext3":ro "$IMAGE" /bin/bash -c \
    "source /ext3/env.sh && cd '$REPO' && PYTHONPATH='$REPO' python scripts/p12r/a1_precheck.py $*" 2>"$P12R/a1-$tag.err" | tail -1)
  echo "A1 $tag $out" >&2   # stderr = same Slurm log; stdout returns the JSON
  printf '%s' "$out"
}
# Spec A14 (A8 made symmetric): both sides compiled with the same settings; A1_FLAGS="" measures neither compiled.
A1_FLAGS=${A1_FLAGS---compile}
echo "A1 flags '$A1_FLAGS'"
echo "A1 commit $(git -C "$REPO" rev-parse HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sed 's/^/A1 gpu /'
r2048=$(run h2048 --hidden 2048 $A1_FLAGS)
run selfcheck_model256 --hidden 256 --skip-sim $A1_FLAGS >/dev/null
run selfcheck_sim64 --hidden 256 --n-envs 64 $A1_FLAGS >/dev/null
ratio=$(printf '%s' "$r2048" | python3 -c 'import sys,json; print(json.load(sys.stdin)["ratio"])' 2>/dev/null || echo nan)
if python3 -c "import sys; sys.exit(0 if float('$ratio') >= 10 else 1)" 2>/dev/null; then
  echo "A1 decision 2048 ratio=$ratio >= 10: PASS, continue to T12 with W1 2048^3"
else
  echo "A1 2048 ratio=$ratio < 10 (or unparsed): measuring the registered A6 256^3 fallback"
  run h256 --hidden 256 $A1_FLAGS >/dev/null
fi
echo "A1 done"
