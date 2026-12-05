#!/bin/bash
#SBATCH --job-name=p12r-setup
#SBATCH --account=rob_gy_6323-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
# usage: OVERLAY_SRC=... IMAGE=... sbatch --export=ALL scripts/p12r/hpc/setup_env.sbatch
bash "$SLURM_SUBMIT_DIR/scripts/p12r/hpc/setup_env.sh"
