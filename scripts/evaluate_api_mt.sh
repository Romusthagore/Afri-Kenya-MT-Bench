#!/bin/bash
#SBATCH --job-name=api-mt-final
#SBATCH --output=logs/api-mt-final-%j.out
#SBATCH --error=logs/api-mt-final-%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail

cd "$HOME/MT_Project/NEW/Afri-Kenya-MT-Bench"

source /home/mila/a/ahomagnr/venvs/mt-api-eval310/bin/activate

export PYTHONUNBUFFERED=1

/home/mila/a/ahomagnr/venvs/mt-api-eval310/bin/python -m src.evaluation.evaluate_api_mt sweep \
    --data-root /network/scratch/a/ahomagnr/MT_Project/data_construction/processed/multilingual \
    --results-root results/api_mt_final \
    --score-after-run

/home/mila/a/ahomagnr/venvs/mt-api-eval310/bin/python -m src.evaluation.evaluate_api_mt aggregate \
    --results-root results/api_mt_final
