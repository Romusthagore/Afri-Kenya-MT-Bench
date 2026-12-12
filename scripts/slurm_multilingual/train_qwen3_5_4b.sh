#!/bin/bash
#SBATCH --job-name=multi-qwen3_5_4b
#SBATCH --gres=gpu:1
#SBATCH --constraint=ampere
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=48:00:00
#SBATCH --output=/network/scratch/a/ahomagnr/MT_Project/logs/%x-%j.out
#SBATCH --error=/network/scratch/a/ahomagnr/MT_Project/logs/%x-%j.err

set -euo pipefail

cd /network/scratch/a/ahomagnr/MT_Project

export LD_LIBRARY_PATH="/cvmfs/ai.mila.quebec/apps/x86_64/debian/anaconda/3/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME=/network/scratch/a/ahomagnr/huggingface
export HF_HUB_CACHE=$HF_HOME/hub
export HF_XET_CACHE=$HF_HOME/xet
export TOKENIZERS_PARALLELISM=false
export PYTHONFAULTHANDLER=1
export PYTHONUNBUFFERED=1

/network/scratch/a/ahomagnr/MT_Project/MT_Project/bin/python   -m src.training.train_multilingual   --config configs/models/qwen3_5_4b_lora.yaml   --language multilingual   --output_dir /network/scratch/a/ahomagnr/MT_Project/outputs/multilingualqwen3_5_4b
