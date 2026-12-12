import json
import random
from pathlib import Path


def select_examples(path, language, direction):
    examples = []

    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            row = json.loads(line)
            if row["target_lang"].lower() != language.lower():
                continue

            english = row["source_text"]
            translation = row["target_text"]

            if direction == "forward":
                source_lang = "English"
                target_lang = language.capitalize()
                source = english
                target = translation
                example_id = f'{row["id"]}_en_to_{language}'
            else:
                source_lang = language.capitalize()
                target_lang = "English"
                source = translation
                target = english
                example_id = f'{row["id"]}_{language}_to_en'

            examples.append({
                "id": example_id,
                "source_lang": source_lang.lower(),
                "target_lang": target_lang.lower(),
                "instruction": (
                    f"Translate the following text from "
                    f"{source_lang} to {target_lang}. "
                    f"Return only the translation."
                ),
                "input": source,
                "output": target,
            })

    return examples


def build_prompt(example, train_examples=None, shots=0, seed=42):
    instruction = example["instruction"]

    if shots == 0:
        return f'{instruction}\n\n{example["input"]}'

    if train_examples is None:
        raise ValueError("Training examples required for few-shot")

    candidates = [
        row for row in train_examples
        if isinstance(row["input"], str)
        and row["input"].strip()
        and isinstance(row["output"], str)
        and row["output"].strip()
    ]

    if len(candidates) < shots:
        raise ValueError("Not enough few-shot examples")

    language_pair = (
        example["source_lang"],
        example["target_lang"],
    )

    rng = random.Random(f"{seed}:{language_pair[0]}:{language_pair[1]}")
    selected = rng.sample(candidates, shots)

    parts = [instruction]

    for row in selected:
        parts.append(
            f'Input: {row["input"]}\n'
            f'Output: {row["output"]}'
        )

    parts.append(f'Input: {example["input"]}\nOutput:')

    return "\n\n".join(parts)


def load_jsonl(path):
    """Load a JSONL dataset."""
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    rows = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}"
                ) from exc

    return rows
