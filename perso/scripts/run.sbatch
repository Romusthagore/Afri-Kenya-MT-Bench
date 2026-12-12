#!/usr/bin/env bash
# Run any scripts/*.sh wrapper as a Slurm job on Mila.
#
# Usage (from the repo root, on the login node):
#   sbatch scripts/slurm/run.sbatch scripts/train_m2m_agric.sh [extra train.py args]
#   sbatch --time=24:00:00 scripts/slurm/run.sbatch scripts/train_nllb_mixed.sh
#
# Flags passed to sbatch override the #SBATCH defaults below.
#SBATCH --job-name=comp400
#SBATCH --gres=gpu:a100l:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=perso/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load python/3.10
export HF_HOME="${HF_HOME:-$SCRATCH/hf_cache}"
export PYTHONUNBUFFERED=1
source $SCRATCH/MT_Project/venv/bin/activate
export PYTHONPATH=perso:.

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "Running: $*"

bash "$@"

echo "Finished $(date)"
