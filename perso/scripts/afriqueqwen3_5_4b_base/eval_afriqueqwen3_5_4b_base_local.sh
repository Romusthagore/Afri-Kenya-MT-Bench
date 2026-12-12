#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."

PYTHONPATH=perso:. python3 perso/run_eval_llm.py --model afriqueqwen3.5-4b-base --dataset local "$@"
