#!/usr/bin/env python3
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def save_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def get_stop_ids(tokenizer):
    ids = []
    eos = tokenizer.eos_token_id
    if eos is not None:
        ids.extend(eos if isinstance(eos, list) else [eos])

    vocab = tokenizer.get_vocab()
    for token in ("<|im_end|>", "<turn|>", "<end_of_turn>"):
        if token in vocab:
            ids.append(vocab[token])

    return list(dict.fromkeys(ids))


def build_prompt(tokenizer, example):
    is_qwen = "qwen" in tokenizer.name_or_path.lower()
    kwargs = {"enable_thinking": False} if is_qwen else {}

    return tokenizer.apply_chat_template(
        [{
            "role": "user",
            "content": example["instruction"] + "\n\n" + example["input"],
        }],
        tokenize=False,
        add_generation_prompt=True,
        **kwargs,
    )


def generate_batch(model, tokenizer, prompts, max_new_tokens, stop_ids):
    import torch

    encoded = tokenizer(
        prompts,
        padding=True,
        return_tensors="pt",
        add_special_tokens=False,
    ).to(model.device)

    with torch.inference_mode():
        outputs = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            eos_token_id=stop_ids or None,
            pad_token_id=tokenizer.pad_token_id,
            use_cache=True,
        )

    generated = outputs[:, encoded["input_ids"].shape[1]:]

    predictions = []
    truncated = []

    for tensor in generated:
        ids = tensor.tolist()
        stop_positions = [
            i for i, token in enumerate(ids)
            if token in stop_ids
        ]

        if stop_positions:
            ids = ids[:stop_positions[0]]

        predictions.append(
            tokenizer.decode(ids, skip_special_tokens=True).strip()
        )
        truncated.append(
            not stop_positions and len(ids) >= max_new_tokens
        )

    return predictions, truncated


def summarize(rows):
    from src.evaluation.metrics import compute_translation_metrics

    predictions = [r["prediction"] for r in rows]
    references = [r["reference"] for r in rows]

    scores = compute_translation_metrics(predictions, references)
    n = len(rows)

    scores.update({
        "empty_pct": round(
            100 * sum(not p for p in predictions) / n, 2
        ),
        "truncated_pct": round(
            100 * sum(r["truncated"] for r in rows) / n, 2
        ),
        "copy_source_pct": round(
            100 * sum(
                r["prediction"] == r["source"] for r in rows
            ) / n, 2
        ),
    })

    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument(
        "--language",
        required=True,
        choices=["gusii", "kamba", "luhya", "somali"],
    )
    parser.add_argument(
        "--dataset",
        default="data_construction/processed/multilingual/test.jsonl",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    if args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error("batch-size and max-new-tokens must be positive")

    from src.data.preprocessing import prepare_translation_examples
    from src.evaluation.generate import load_translation_model

    config = Path(args.config).resolve(strict=True)
    adapter = Path(args.adapter).resolve(strict=True)
    dataset = Path(args.dataset).resolve(strict=True)

    for filename in ("adapter_model.safetensors", "adapter_config.json"):
        if not (adapter / filename).is_file():
            raise FileNotFoundError(adapter / filename)

    examples = prepare_translation_examples(
        str(dataset), args.language
    )

    if not examples:
        raise RuntimeError("No test examples found")

    ids = [example["id"] for example in examples]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate example IDs")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    predictions_file = output / "predictions.jsonl"
    manifest_file = output / "manifest.json"

    manifest = {
        "config": str(config),
        "adapter": str(adapter),
        "dataset": str(dataset),
        "language": args.language,
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "num_examples": len(examples),
        "dataset_size_bytes": dataset.stat().st_size,
        "dataset_mtime_ns": dataset.stat().st_mtime_ns,
    }

    if manifest_file.exists():
        previous = json.loads(
            manifest_file.read_text(encoding="utf-8")
        )
        if previous != manifest:
            raise RuntimeError(
                "Evaluation settings changed. Use a new output directory."
            )
    else:
        if predictions_file.exists():
            raise RuntimeError(
                "Predictions exist without manifest. Inspect before resuming."
            )
        save_json(manifest_file, manifest)

    completed = {}

    if predictions_file.exists():
        with predictions_file.open(encoding="utf-8") as f:
            for line_number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise RuntimeError(
                        f"Invalid JSON at line {line_number}"
                    ) from error

                if row["id"] in completed:
                    raise RuntimeError(
                        f'Duplicate saved prediction: {row["id"]}'
                    )
                completed[row["id"]] = row

    by_id = {example["id"]: example for example in examples}

    for example_id, row in completed.items():
        if example_id not in by_id:
            raise RuntimeError(
                f"Saved example absent from test: {example_id}"
            )

        example = by_id[example_id]
        if (
            row["source"] != example["input"]
            or row["reference"] != example["output"]
            or row["instruction"] != example["instruction"]
        ):
            raise RuntimeError(
                f"Saved example differs from test: {example_id}"
            )

    pending = [
        example for example in examples
        if example["id"] not in completed
    ]

    print(
        f"{args.language}: {len(completed)}/{len(examples)} saved",
        flush=True,
    )

    start_time = time.monotonic()

    if pending:
        model, tokenizer = load_translation_model(
            str(config), str(adapter)
        )

        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        stop_ids = get_stop_ids(tokenizer)
        prompts = [
            build_prompt(tokenizer, example)
            for example in pending
        ]

        lengths = [
            len(tokenizer(p, add_special_tokens=False)["input_ids"])
            for p in prompts
        ]

        order = sorted(
            range(len(pending)),
            key=lambda i: lengths[i],
            reverse=True,
        )

        with predictions_file.open("a", encoding="utf-8") as f:
            for start in range(0, len(order), args.batch_size):
                indices = order[start:start + args.batch_size]

                batch_prompts = [
                    prompts[i] for i in indices
                ]

                predictions, cuts = generate_batch(
                    model,
                    tokenizer,
                    batch_prompts,
                    args.max_new_tokens,
                    stop_ids,
                )

                for i, prediction, truncated in zip(
                    indices, predictions, cuts
                ):
                    example = pending[i]

                    row = {
                        "id": example["id"],
                        "direction": (
                            f'{example["source_lang"]}_to_'
                            f'{example["target_lang"]}'
                        ),
                        "instruction": example["instruction"],
                        "source": example["input"],
                        "reference": example["output"],
                        "prediction": prediction,
                        "truncated": truncated,
                    }

                    f.write(
                        json.dumps(row, ensure_ascii=False) + "\n"
                    )
                    completed[example["id"]] = row

                f.flush()
                os.fsync(f.fileno())

                print(
                    f"{len(completed)}/{len(examples)}",
                    flush=True,
                )

    ordered = [
        completed[example["id"]]
        for example in examples
    ]

    directions = [
        f"english_to_{args.language}",
        f"{args.language}_to_english",
    ]

    per_direction = {}

    for direction in directions:
        rows = [
            row for row in ordered
            if row["direction"] == direction
        ]
        if not rows:
            raise RuntimeError(
                f"Missing direction: {direction}"
            )
        per_direction[direction] = summarize(rows)

    report = {
        **manifest,
        "num_pairs": len(examples) // 2,
        "generation_seconds_this_run": round(
            time.monotonic() - start_time, 2
        ),
        "per_direction": per_direction,
        "mixed_all_directions": summarize(ordered),
    }

    save_json(output / "metrics.json", report)

    print("\nTEST RESULTS")

    for direction, scores in per_direction.items():
        print(
            f'{direction}: '
            f'n={scores["num_examples"]} '
            f'BLEU={scores["bleu"]:.2f} '
            f'chrF++={scores["chrf++"]:.2f}',
            flush=True,
        )

    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
