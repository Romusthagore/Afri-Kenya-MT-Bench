#!/bin/bash
#SBATCH --job-name=mt-scaling
#SBATCH --array=0-47%4
#SBATCH --gres=gpu:1
#SBATCH --constraint=ampere
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=5-00:00:00
#SBATCH --output=/network/scratch/a/ahomagnr/MT_Project/logs/%x-%A_%a.out
#SBATCH --error=/network/scratch/a/ahomagnr/MT_Project/logs/%x-%A_%a.err

set -euo pipefail
ROOT=/network/scratch/a/ahomagnr/MT_Project
cd "$ROOT"

export LD_LIBRARY_PATH="/cvmfs/ai.mila.quebec/apps/x86_64/debian/anaconda/3/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME=/network/scratch/a/ahomagnr/huggingface
export HF_HUB_CACHE=$HF_HOME/hub
export HF_XET_CACHE=$HF_HOME/xet
export TOKENIZERS_PARALLELISM=false

models=(afriqueqwen3_5_4b gemma4_e4b qwen3_5_4b)
langs=(gusii kamba luhya somali)
sizes=(1000 2500 5000 10000)
eval_every=(200 200 200 500)   # eval_steps = save_steps, par taille

id=$SLURM_ARRAY_TASK_ID
size=${sizes[$((id % 4))]}
steps=${eval_every[$((id % 4))]}
lang=${langs[$(((id / 4) % 4))]}
model=${models[$((id / 16))]}

out="$ROOT/outputs_data_scaling/${model}/${lang}/n${size}"

# Ne pas refaire un run déjà terminé
if [[ -n "$(find "$out" -type d -name adapter -print -quit 2>/dev/null)" ]]; then
    echo "Already done: $out"; exit 0
fi

# Config dérivée : seules eval_steps et save_steps changent
mkdir -p "$out"
cfg="$out/config_used.yaml"
sed -e "s/eval_steps: 500/eval_steps: ${steps}/" \
    -e "s/save_steps: 500/save_steps: ${steps}/" \
    "configs/models/${model}_lora.yaml" > "$cfg"
grep -q "eval_steps: ${steps}" "$cfg" && grep -q "save_steps: ${steps}" "$cfg"

echo "Model=$model Language=$lang max_samples=$size eval/save every $steps steps"

"$ROOT/MT_Project/bin/python" -m src.training.train \
    --config "$cfg" \
    --language "$lang" \
    --max_samples "$size" \
    --output_dir "$out"
