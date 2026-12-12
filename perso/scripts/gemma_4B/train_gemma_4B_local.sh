#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."

PYTHONPATH=perso:. python3 perso/train_llm.py --model gemma_4B --dataset local "$@"
