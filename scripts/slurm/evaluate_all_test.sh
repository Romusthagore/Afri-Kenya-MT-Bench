#!/bin/bash
#SBATCH --job-name=mt-test
#SBATCH --array=0-11%3
#SBATCH --gres=gpu:1
#SBATCH --constraint=ampere
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=/network/scratch/a/ahomagnr/MT_Project/logs/%x-%A_%a.out
#SBATCH --error=/network/scratch/a/ahomagnr/MT_Project/logs/%x-%A_%a.err

set -euo pipefail

ROOT=/network/scratch/a/ahomagnr/MT_Project
cd "$ROOT"

source "$ROOT/MT_Project/bin/activate"

export LD_LIBRARY_PATH="/cvmfs/ai.mila.quebec/apps/x86_64/debian/anaconda/3/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME=/network/scratch/a/ahomagnr/huggingface
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet"
export TOKENIZERS_PARALLELISM=false

models=(afriqueqwen3_5_4b gemma4_e4b qwen3_5_4b)
langs=(gusii kamba luhya somali)

model=${models[$((SLURM_ARRAY_TASK_ID / 4))]}
lang=${langs[$((SLURM_ARRAY_TASK_ID % 4))]}

config="configs/models/${model}_lora.yaml"
base="outputs_lora_2epochs/$model/$lang"

if [[ ! -f "$config" ]]; then
    echo "Missing config: $config" >&2
    exit 1
fi

mapfile -t adapters < <(
    find "$base" -mindepth 2 -maxdepth 2 \
        -type d -name adapter | sort
)

if [[ ${#adapters[@]} -ne 1 ]]; then
    echo "Expected one final adapter in $base; found ${#adapters[@]}" >&2
    exit 1
fi

adapter=${adapters[0]}

if [[ ! -f "$adapter/adapter_model.safetensors" ||
      ! -f "$adapter/adapter_config.json" ]]; then
    echo "Incomplete adapter: $adapter" >&2
    exit 1
fi

echo "Model: $model"
echo "Language: $lang"
echo "Adapter: $adapter"

python scripts/evaluate_mt_test.py \
    --config "$config" \
    --adapter "$adapter" \
    --language "$lang" \
    --dataset data_construction/processed/multilingual/test.jsonl \
    --output "results/final_test_evaluation/$model/$lang" \
    --batch-size 2 \
    --max-new-tokens 256
