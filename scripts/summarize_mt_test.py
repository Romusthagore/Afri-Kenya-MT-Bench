#!/usr/bin/env python3
import json
from pathlib import Path

root = Path("results/test_evaluation")

models = [
    "afriqueqwen3_5_4b",
    "gemma4_e4b",
    "qwen3_5_4b",
]

languages = ["gusii", "kamba", "luhya", "somali"]

print(
    f'{"Model":<20} {"Language":<9} {"Direction":<22} '
    f'{"N":>5} {"BLEU":>8} {"chrF++":>8}'
)
print("-" * 80)

for model in models:
    for language in languages:
        path = root / model / language / "metrics.json"

        if not path.exists():
            print(f"{model:<20} {language:<9} PENDING")
            continue

        report = json.loads(path.read_text(encoding="utf-8"))

        for direction, scores in report["per_direction"].items():
            print(
                f'{model:<20} '
                f'{language:<9} '
                f'{direction:<22} '
                f'{scores["num_examples"]:>5} '
                f'{scores["bleu"]:>8.2f} '
                f'{scores["chrf++"]:>8.2f}'
            )
