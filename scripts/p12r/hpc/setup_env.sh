#!/bin/bash
# Phase 12r (spec §P2.0, A8): build the conda ext3 overlay on Cloud Bursting. Run inside a CPU job:
#   sbatch scripts/p12r/hpc/setup_env.sbatch        (or by hand on a compute node, never the login node)
# Inputs (env, both required; pick from `ls /share/apps/overlay-fs-ext3 /share/apps/images`):
#   OVERLAY_SRC  e.g. /share/apps/overlay-fs-ext3/overlay-15GB-500K.ext3.gz
#   IMAGE        a CUDA 12.x+ Ubuntu image .sif from /share/apps/images
# Output: $P12R/overlay.ext3 with /ext3/miniforge3 (python 3.12) holding the WSL venv pins.
set -euo pipefail
: "${OVERLAY_SRC:?set OVERLAY_SRC}" "${IMAGE:?set IMAGE}"
P12R=${P12R:-/scratch/$USER/p12r}
mkdir -p "$P12R"
OV="$P12R/overlay.ext3"
[ -e "$OV" ] && { echo "REFUSED: $OV exists (delete it to rebuild)"; exit 3; }
case "$OVERLAY_SRC" in
  *.gz) gunzip -c "$OVERLAY_SRC" > "$OV" ;;
  *) cp "$OVERLAY_SRC" "$OV" ;;
esac
echo "$IMAGE" > "$P12R/image.txt"
singularity exec --overlay "$OV":rw "$IMAGE" /bin/bash -euo pipefail -c '
cd /ext3
wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O mf.sh
bash mf.sh -b -p /ext3/miniforge3 && rm mf.sh
source /ext3/miniforge3/etc/profile.d/conda.sh
conda create -y -q -n p12r python=3.12
conda activate p12r
# pins = local WSL venv (2026-12-04); torch 2.15.0+cu132 = local WSL wheel
pip install -q --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0
pip install -q numpy==2.5.5 scipy==1.18.1 gymnasium==1.4.0 pybullet==3.2.7 gym-pybullet-drones==2.2.0 pytest==9.2.0
cat > /ext3/env.sh <<EOF
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate p12r
EOF
python -c "import torch, pybullet, numpy; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda, \"numpy\", numpy.__version__)"
'
echo "overlay ready: $OV  image: $IMAGE"
