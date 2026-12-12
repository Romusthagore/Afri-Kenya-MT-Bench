import os
"""
Evaluate a decoder-only LLM (models.LLM_REGISTRY) on one dataset config:
zero-shot, few-shot (--shots, AfriScience-MT's template 5 with examples from
the same domain's training split), or with a LoRA adapter / fully fine-tuned
checkpoint from train_llm.py.

Decoding follows AfriScience-MT (Appendix C.1): greedy, at most 512 new
tokens, repetition penalty 1.08, stopping at the chat template's stop
tokens. The base model is loaded in 4-bit NF4, as during QLoRA training;
a fully fine-tuned checkpoint (--checkpoint) is loaded unquantized in bf16.
Predictions and chrF scores are written in the same format as run_eval.py,
so ssa_comet.py and summarize_results.py work unchanged.
"""
import argparse
import re
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from tqdm import tqdm
from transformers import LogitsProcessor, LogitsProcessorList

from models import LLM_REGISTRY, get_llm_module
from preprocess import expand_batch, DIRECTIONS
from prompt import (
    DEFAULT_FEW_SHOT,
    build_chat_messages,
    build_few_shot_messages,
    build_few_shot_text,
    sample_few_shot_examples
)
from evaluate import evaluate_chrf, save_predictions, save_scores
from train_llm import nf4_quantization_config

TEST_SIZE = 5

MAX_NEW_TOKENS = 512
REPETITION_PENALTY = 1.08

# Optional fixes for outputs that loop on a phrase until MAX_NEW_TOKENS
# (all off by default, which is AfriScience-MT's setup). With a source-
# relative cap, each output stops after
# MAX_NEW_TOKENS_PER_SOURCE_TOKEN * source tokens + MAX_NEW_TOKENS_SLACK.
MAX_NEW_TOKENS_SLACK = 20


class GeneratedNoRepeatNGram(LogitsProcessor):
    """
    Ban any token that would repeat an n-gram the model has already
    generated. Unlike transformers' no_repeat_ngram_size, the prompt is
    ignored, so copying names or numbers from the source stays allowed.
    """

    def __init__(self, ngram_size, prompt_length):
        self.ngram_size = ngram_size
        self.prompt_length = prompt_length

    def __call__(self, input_ids, scores):
        n = self.ngram_size

        for row, ids in enumerate(input_ids[:, self.prompt_length:].tolist()):
            if len(ids) < n:
                continue

            prefix = tuple(ids[-(n - 1):])
            banned = [
                ids[i + n - 1]
                for i in range(len(ids) - n + 1)
                if tuple(ids[i:i + n - 1]) == prefix
            ]
            scores[row, banned] = -float("inf")

        return scores


# Strips a reasoning block if a model emits one despite thinking being off.
THINK_BLOCK = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)

def load_model(model_module, adapter, checkpoint, device):
    """
    Load the 4-bit base model, plus a LoRA adapter on top if one is given;
    or, for a fully fine-tuned checkpoint, that model unquantized in bf16
    (it was trained without quantization).
    """
    if checkpoint is not None:
        model, tokenizer = model_module.load_model_and_tokenizer(
            checkpoint, device
        )
    else:
        model, tokenizer = model_module.load_model_and_tokenizer(
            model_module.BASE_CHECKPOINT,
            device,
            quantization_config=nf4_quantization_config()
        )

    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter)

    model.eval()

    # Decoder-only generation needs the padding on the left, so every
    # prompt ends right where its continuation starts.
    tokenizer.padding_side = "left"

    return model, tokenizer

def stop_token_ids(model, tokenizer, model_module):
    """
    The chat template's end-of-turn token plus whatever the model's own
    generation config treats as end of sequence.
    """
    ids = model.generation_config.eos_token_id
    ids = [] if ids is None else ids if isinstance(ids, list) else [ids]

    candidates = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids(getattr(model_module, "END_OF_TURN_TOKEN", "<|im_end|>")),
    ]

    for token_id in candidates:
        if token_id not in ids:
            ids.append(token_id)

    return ids

def translate_batch(model, tokenizer, prompts, device, template_kwargs,
                    eos_token_ids, sources, decoding):
    """
    Generate a continuation of each prompt (one per sentence) with greedy
    decoding, returning only the newly generated text. A prompt is either a
    chat (list of messages) or, for few-shot base models, plain text; plain
    text stops at the end of the line, before the model invents the next
    example. `decoding` holds the repetition settings (see parse_args);
    `sources` are the source sentences, for the source-relative length cap.
    """
    plain_text = isinstance(prompts[0], str)

    if not plain_text:
        prompts = [
            tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
                **template_kwargs
            )
            for messages in prompts
        ]

    stop_kwargs = (
        {"stop_strings": ["\n"], "tokenizer": tokenizer} if plain_text else {}
    )

    encoded = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        add_special_tokens=False
    ).to(device)

    prompt_length = encoded["input_ids"].shape[1]

    # Per-sentence length caps. Greedy decoding of one sentence doesn't
    # depend on the others in the batch, so generating to the largest cap
    # and cutting each output at its own cap is the same as stopping there.
    caps = [MAX_NEW_TOKENS] * len(prompts)
    if decoding["cap_ratio"]:
        caps = [
            min(
                MAX_NEW_TOKENS,
                int(decoding["cap_ratio"] * len(source_ids)) + MAX_NEW_TOKENS_SLACK
            )
            for source_ids in tokenizer(
                sources, add_special_tokens=False
            )["input_ids"]
        ]

    logits_processor = LogitsProcessorList()
    if decoding["no_repeat_ngram"]:
        logits_processor.append(
            GeneratedNoRepeatNGram(decoding["no_repeat_ngram"], prompt_length)
        )

    with torch.no_grad():
        generated = model.generate(
            **encoded,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            max_new_tokens=max(caps),
            repetition_penalty=decoding["repetition_penalty"],
            logits_processor=logits_processor,
            eos_token_id=eos_token_ids,
            pad_token_id=tokenizer.pad_token_id,
            **stop_kwargs
        )

    new_tokens = generated[:, prompt_length:]

    translations = tokenizer.batch_decode(
        [tokens[:cap] for tokens, cap in zip(new_tokens, caps)],
        skip_special_tokens=True
    )

    if plain_text:
        translations = [text.split("\n")[0] for text in translations]

    return [THINK_BLOCK.sub("", text).strip() for text in translations]

def build_prompt(src_lang, tgt_lang, text, index, shots, example_pool,
                 plain_text):
    """
    The zero-shot chat prompt, or with shots > 0, the few-shot prompt with
    examples drawn at random from example_pool (each test sentence gets its
    own draw, seeded by its position so reruns see the same examples), as a
    chat or, with plain_text, as plain text.
    """
    if shots == 0:
        return build_chat_messages(src_lang, tgt_lang, text)

    examples = sample_few_shot_examples(
        example_pool, src_lang, tgt_lang, index, shots
    )

    if plain_text:
        return build_few_shot_text(src_lang, tgt_lang, text, examples)

    return build_few_shot_messages(src_lang, tgt_lang, text, examples)

def evaluate_direction(model, tokenizer, dataset, src_lang, tgt_lang, device,
                       batch_size, template_kwargs, eos_token_ids,
                       shots, example_pool, plain_text, decoding):
    predictions = []
    references = []

    for start in tqdm(
        range(0, len(dataset), batch_size),
        desc=f"Evaluating {src_lang} -> {tgt_lang}",
        ):

        batch = dataset[start:start + batch_size]

        prompts = [
            build_prompt(
                src_lang, tgt_lang, text, start + offset, shots, example_pool,
                plain_text
            )
            for offset, text in enumerate(batch["source"])
        ]

        predictions.extend(translate_batch(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            device=device,
            template_kwargs=template_kwargs,
            eos_token_ids=eos_token_ids,
            sources=batch["source"],
            decoding=decoding
        ))
        references.extend(batch["target"])

    return evaluate_chrf(predictions, references), predictions, references

def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a decoder-only LLM (chrF) on one dataset config."
    )
    parser.add_argument(
        "--model", required=True, choices=sorted(LLM_REGISTRY),
        help="Which LLM to evaluate."
    )
    parser.add_argument(
        "--dataset", required=True, choices=["agric", "civic", "local"],
        help="Which dataset config to evaluate on."
    )
    adapter_or_checkpoint = parser.add_mutually_exclusive_group()
    adapter_or_checkpoint.add_argument(
        "--adapter", default=None,
        help="LoRA adapter directory or HF hub id from train_llm.py. "
             "Omit both this and --checkpoint to evaluate the base model zero-shot."
    )
    adapter_or_checkpoint.add_argument(
        "--checkpoint", default=None,
        help="Fully fine-tuned model directory from train_llm.py --full."
    )
    parser.add_argument(
        "--shots", type=int, default=0, nargs="?", const=DEFAULT_FEW_SHOT,
        help="Few-shot prompting with this many examples from the training "
             f"split (bare --shots means {DEFAULT_FEW_SHOT}, as in "
             "AfriScience-MT). 0, the default, is zero-shot."
    )
    parser.add_argument(
        "--run-name", default=None,
        help="Name of the results subdirectory (results/<run-name>/<dataset>). "
             "Defaults to --model (plus -<k>shot with --shots); set it to "
             "keep runs of different adapters apart."
    )
    parser.add_argument(
        "--batch-size", type=int, default=16
    )
    parser.add_argument(
        "--repetition-penalty", type=float, default=REPETITION_PENALTY,
        help=f"Repetition penalty (default {REPETITION_PENALTY}, as in AfriScience-MT)."
    )
    parser.add_argument(
        "--no-repeat-ngram", type=int, default=0,
        help="Never repeat a generated n-gram of this many tokens "
             "(the prompt doesn't count). 0, the default, is off."
    )
    parser.add_argument(
        "--max-new-tokens-per-source-token", type=float, default=0,
        dest="cap_ratio",
        help="Cap each output at this many tokens per source token, plus "
             f"{MAX_NEW_TOKENS_SLACK} (never above {MAX_NEW_TOKENS}). "
             "0, the default, is off."
    )
    parser.add_argument(
        "--test-mode", action="store_true",
        help="Run on a tiny slice of data, for a quick smoke test."
    )
    return parser.parse_args()

def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for 4-bit evaluation.")
    device = torch.device("cuda", torch.cuda.current_device())

    model_module = get_llm_module(args.model)

    print(f"\nEvaluating {args.model} on {args.dataset}")
    if args.checkpoint is not None:
        print(f"Fully fine-tuned model: {args.checkpoint}")
    else:
        print(f"Base model: {model_module.BASE_CHECKPOINT}")
        print(f"Adapter: {args.adapter or 'none'}")
    # Base models don't follow chat turns, so few-shot prompts for them are
    # plain text (fine-tuned checkpoints learned the chat format).
    plain_text = bool(
        args.shots
        and not model_module.INSTRUCTION_TUNED
        and args.adapter is None
        and args.checkpoint is None
    )
    print(
        f"Prompting: {f'{args.shots}-shot' if args.shots else 'zero-shot'}"
        f"{' (plain text)' if plain_text else ' (chat template)'}"
    )
    decoding = {
        "repetition_penalty": args.repetition_penalty,
        "no_repeat_ngram": args.no_repeat_ngram,
        "cap_ratio": args.cap_ratio
    }
    print(f"Decoding: {decoding}")

    model, tokenizer = load_model(
        model_module, args.adapter, args.checkpoint, device
    )
    eos_token_ids = stop_token_ids(model, tokenizer, model_module)

    if args.dataset == "local":
        from domains import load_local, get_directions
        dataset = load_local(languages=os.environ["LANGS"].split(",") if os.environ.get("LANGS") else None)
        directions = get_directions(os.environ["LANGS"].split(",") if os.environ.get("LANGS") else ["guz", "kam", "luy", "so"])
    else:
        dataset = load_dataset("WHOP3/m2mdataset", name=args.dataset)
        directions = DIRECTIONS

    expanded = dataset if args.dataset == "local" else dataset.map(
        expand_batch,
        batched=True,
        remove_columns=dataset["train"].column_names
    )

    results = {}
    run_name = args.run_name or (
        f"{args.model}-{args.shots}shot" if args.shots else args.model
    )

    if args.test_mode:
        output_dir = f"results/test/{run_name}/{args.dataset}" + ("-" + os.environ["LANGS"] if os.environ.get("LANGS") else "")
    else:
        output_dir = f"results/{run_name}/{args.dataset}" + ("-" + os.environ["LANGS"] if os.environ.get("LANGS") else "")

    for src_lang, tgt_lang in directions:

        direction_dataset = expanded["test"].filter(
            lambda example:
                example["src_lang"] == src_lang
                and example["tgt_lang"] == tgt_lang
        )

        if args.test_mode:
            direction_dataset = direction_dataset.select(
                range(min(int(os.environ.get("N_EVAL", TEST_SIZE)), len(direction_dataset)))
            )

        # Few-shot examples come from the same domain and direction.
        example_pool = []
        if args.shots:
            train_direction = expanded["train"].filter(
                lambda example:
                    example["src_lang"] == src_lang
                    and example["tgt_lang"] == tgt_lang
            )
            example_pool = list(zip(
                train_direction["source"],
                train_direction["target"]
            ))

        score, predictions, references = evaluate_direction(
            model=model,
            tokenizer=tokenizer,
            dataset=direction_dataset,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            device=device,
            batch_size=args.batch_size,
            template_kwargs=model_module.CHAT_TEMPLATE_KWARGS,
            eos_token_ids=eos_token_ids,
            shots=args.shots,
            example_pool=example_pool,
            plain_text=plain_text,
            decoding=decoding
        )

        save_predictions(
            dataset=direction_dataset,
            predictions=predictions,
            references=references,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            output_dir=output_dir
        )

        results[f"{src_lang}-{tgt_lang}"] = score

    results_dir = Path(output_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    save_scores(
        results,
        output_dir=results_dir,
        filename="chrf_scores.json"
    )

    print(f"\n=== {args.dataset} chrF Results ({run_name}) ===")

    for direction, score in results.items():
        print(f"{direction}: {score:.2f}")

    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
