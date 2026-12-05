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
printf "%s
" torch==2.15.0 numpy==2.5.5 scipy==1.18.1 gymnasium==1.4.0 pybullet==3.2.7 pytest==9.2.0 > /ext3/pins.txt
pip install -q -c /ext3/pins.txt numpy scipy gymnasium pybullet pytest
# gym-pybullet-drones is not on PyPI for py3.12: same commit as pyproject.toml, as a tarball (no git needed in the image)
pip install -q -c /ext3/pins.txt "gym-pybullet-drones @ https://github.com/learnsyslab/gym-pybullet-drones/archive/781e4340fd1a83d643ae8f874b9ec0172d0a99d3.tar.gz"   "stable-baselines3>=2.4,<3" "matplotlib>=3.8,<4" "pillow>=10" "imageio>=2.34" "imageio-ffmpeg>=0.5" "transforms3d>=0.4"
cat > /ext3/env.sh <<EOF
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate p12r
EOF
python -c "import torch, pybullet, numpy, gym_pybullet_drones; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda, \"numpy\", numpy.__version__)"
'
echo "overlay ready: $OV  image: $IMAGE"
