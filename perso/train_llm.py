import os
"""
Fine-tune a decoder-only LLM (models.LLM_REGISTRY) for translation with
QLoRA, following the AfriScience-MT LLM setup (Appendix B.3): 4-bit NF4 base
model, LoRA r in {4, 64} with alpha = r and dropout 0.05, 8-bit AdamW with
lr 2e-4 and weight decay 0.01, linear schedule with 5 warm-up steps,
batch 4 x grad accum 4, up to 10 epochs with patience-2 early stopping, and
the loss masked to the assistant span of the chat template.

Unlike AfriScience-MT (one model per language pair), one model is trained on
all six directions, matching the seq2seq runs in train.py. The epoch loop,
validation, and checkpointing are shared with train.py.

With --full, the model is instead fully fine-tuned (fp32 weights under bf16
autocast, no quantization or LoRA) at FULL_LEARNING_RATE, with every other
setting unchanged, to measure what QLoRA costs.
"""
import argparse
import math
from pathlib import Path

import torch
from bitsandbytes.optim import AdamW8bit
from peft import (
    LoraConfig,
    PeftModel,
    get_peft_model,
    prepare_model_for_kbit_training
    )
from transformers import (
    set_seed,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    get_linear_schedule_with_warmup
    )
from torch.utils.data import DataLoader

from models import LLM_REGISTRY, get_llm_module
from preprocess import expand_batch, MAX_LENGTH
from prompt import build_chat_messages
from train import (
    TEST_SIZE,
    MAX_GRAD_NORM,
    load_training_dataset,
    train_model
)

IGNORE_INDEX = -100

# AfriScience-MT LLM hyperparameters (Appendix B.3).
BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 4
NUM_EPOCHS = 10
EARLY_STOPPING_PATIENCE = 2
LEARNING_RATE = float(os.environ.get("LR", 2e-4))
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 5
LORA_RANKS = [4, 64]
LORA_DROPOUT = 0.05

# Full fine-tuning updates every weight, so it needs a lower learning rate
# than LoRA; 5e-5 is what AfriScience-MT and train.py use for full fine-tuning.
FULL_LEARNING_RATE = float(os.environ.get("LR", 5e-5))

def tokenize_llm_example(example, tokenizer, template_kwargs):
    """
    Tokenize one translation pair as prompt + target, masking the prompt
    out of the loss.

    Source and target are each capped at MAX_LENGTH tokens, as in the
    seq2seq setup (nothing in agric/civic reaches that limit).
    """
    source = example["source"]
    source_ids = tokenizer(source, add_special_tokens=False)["input_ids"]
    if len(source_ids) > MAX_LENGTH:
        source = tokenizer.decode(source_ids[:MAX_LENGTH])

    messages = build_chat_messages(
        example["src_lang"],
        example["tgt_lang"],
        source
    )

    prompt = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
        **template_kwargs
    )

    full = tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": example["target"]}],
        tokenize=False,
        **template_kwargs
    )

    # The target is whatever the template adds after the generation prompt:
    # the translation plus the end-of-turn token.
    if not full.startswith(prompt):
        raise ValueError(
            "Chat template output doesn't start with the generation prompt; "
            "can't locate the target span."
        )

    # Tokenize the two parts separately so the prompt tokens match exactly
    # what the model will see at inference time.
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(
        full[len(prompt):],
        add_special_tokens=False
    )["input_ids"][:MAX_LENGTH]

    return {
        "input_ids": prompt_ids + target_ids,
        "attention_mask": [1] * (len(prompt_ids) + len(target_ids)),
        "labels": [IGNORE_INDEX] * len(prompt_ids) + target_ids
    }

def nf4_quantization_config():
    """
    4-bit NF4 with bf16 compute, as in AfriScience-MT. Shared with
    run_eval_llm.py so evaluation sees the same base weights as training.
    """
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

def load_quantized_base(model_module, device):
    """
    Load the base model in 4-bit NF4 (bf16 compute), ready for LoRA training.
    """
    model, tokenizer = model_module.load_model_and_tokenizer(
        model_module.BASE_CHECKPOINT,
        device,
        quantization_config=nf4_quantization_config()
    )

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True
    )
    model.config.use_cache = False

    return model, tokenizer

def load_full_model(checkpoint, model_module, device):
    """
    Load a model in fp32 (trained under bf16 autocast, like train.py) for
    full fine-tuning.
    """
    model, tokenizer = model_module.load_model_and_tokenizer(
        checkpoint,
        device,
        dtype=torch.float32
    )

    # Some models have a weight too large to fully fine-tune (see
    # FULL_FT_FROZEN_PARAMETERS in their model module); it stays frozen.
    frozen = getattr(model_module, "FULL_FT_FROZEN_PARAMETERS", [])
    for name, param in model.named_parameters():
        if any(part in name for part in frozen):
            param.requires_grad_(False)
            print(f"Frozen: {name} ({param.numel():,} params)")

    # Doesn't change results; keeps activation memory low.
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.config.use_cache = False

    return model, tokenizer

def build_optimizer(model, learning_rate):
    return AdamW8bit(
        [param for param in model.parameters() if param.requires_grad],
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY
    )

def load_training_checkpoint(checkpoint_dir, model_module, device, full):
    """
    Resume from a `last/` directory written by train_model: the LoRA adapter
    (or, with full, the whole model) plus training_state.pt (optimizer,
    scheduler, epoch counters).
    """
    checkpoint_dir = Path(checkpoint_dir)

    if full:
        model, tokenizer = load_full_model(checkpoint_dir, model_module, device)
    else:
        model, tokenizer = load_quantized_base(model_module, device)
        model = PeftModel.from_pretrained(
            model,
            checkpoint_dir,
            is_trainable=True
        )

    training_state = torch.load(
        checkpoint_dir / "training_state.pt",
        map_location=device
    )

    optimizer = build_optimizer(model, training_state["learning_rate"])
    optimizer.load_state_dict(training_state["optimizer"])

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=training_state["num_warmup_steps"],
        num_training_steps=training_state["num_training_steps"]
    )
    scheduler.load_state_dict(training_state["scheduler"])

    return (
        model,
        tokenizer,
        optimizer,
        scheduler,
        training_state["next_epoch"],
        training_state["global_step"],
        training_state["best_val_loss"],
        training_state["epochs_without_improvement"]
    )

def parse_args():
    parser = argparse.ArgumentParser(
        description="QLoRA fine-tune a decoder-only LLM on one dataset config."
    )
    parser.add_argument(
        "--model", required=True, choices=sorted(LLM_REGISTRY),
        help="Which LLM to train."
    )
    parser.add_argument(
        "--dataset", required=True, choices=["agric", "civic", "mixed", "local"],
        help="Which dataset config to train on."
    )
    parser.add_argument(
        "--lora-r", type=int, default=64, choices=LORA_RANKS,
        help="LoRA rank (alpha is set equal to it, as in AfriScience-MT)."
    )
    parser.add_argument(
        "--full", action="store_true",
        help="Fully fine-tune instead of QLoRA (no quantization or LoRA, "
             f"lr {FULL_LEARNING_RATE}); every other setting is unchanged."
    )
    parser.add_argument(
        "--checkpoint", default=None,
        help="Resume from this last/ checkpoint directory."
    )
    parser.add_argument(
        "--batch-size", type=int, default=BATCH_SIZE,
        help="Micro-batch size per forward pass (train and validation)."
    )
    parser.add_argument(
        "--grad-accum", type=int, default=GRADIENT_ACCUMULATION_STEPS,
        help="Micro-batches per optimizer step. Keep "
             "batch-size * grad-accum = 16 to match AfriScience-MT."
    )
    parser.add_argument(
        "--test-mode", action="store_true",
        help="Run on a tiny slice of data, for a quick smoke test."
    )
    return parser.parse_args()

def main():
    args = parse_args()

    set_seed(42)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for training.")
    device = torch.device("cuda", torch.cuda.current_device())

    model_module = get_llm_module(args.model)
    method = "full" if args.full else f"lora-r{args.lora_r}"
    run_name = f"{args.model}-{method}/{args.dataset}" + ("-" + os.environ["LANGS"] if os.environ.get("LANGS") else "") + ("-lr" + os.environ["LR"] if os.environ.get("LR") else "")
    learning_rate = FULL_LEARNING_RATE if args.full else LEARNING_RATE

    if args.checkpoint is None:
        print(f"Starting {run_name} from base {model_module.BASE_CHECKPOINT}")

        if args.full:
            model, tokenizer = load_full_model(
                model_module.BASE_CHECKPOINT, model_module, device
            )
        else:
            model, tokenizer = load_quantized_base(model_module, device)

            # Some base models need specific token embeddings trained too
            # (see LORA_TRAINABLE_TOKENS in their model module).
            trainable_tokens = getattr(
                model_module, "LORA_TRAINABLE_TOKENS", None
            )
            trainable_token_indices = None
            if trainable_tokens:
                trainable_token_indices = tokenizer.convert_tokens_to_ids(
                    trainable_tokens
                )
                print(
                    f"Also training token embeddings: "
                    f"{dict(zip(trainable_tokens, trainable_token_indices))}"
                )

            lora_config = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_r,
                lora_dropout=LORA_DROPOUT,
                target_modules=model_module.LORA_TARGET_MODULES,
                trainable_token_indices=trainable_token_indices,
                bias="none",
                task_type="CAUSAL_LM"
            )
            model = get_peft_model(model, lora_config)

        optimizer = build_optimizer(model, learning_rate)
        scheduler = None
        start_epoch = 0
        global_step = 0
        best_val_loss = float("inf")
        epochs_without_improvement = 0

    else: # Load from checkpoint
        print(f"Resuming {run_name} from {args.checkpoint}")

        (
            model,
            tokenizer,
            optimizer,
            scheduler,
            start_epoch,
            global_step,
            best_val_loss,
            epochs_without_improvement
        ) = load_training_checkpoint(
            args.checkpoint, model_module, device, args.full
        )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"trainable params: {trainable:,} || all params: {total:,} || "
        f"trainable%: {100 * trainable / total:.4f}"
    )

    print(f"\nTraining {run_name} (lr {learning_rate})")
    print(
        f"Batch size {args.batch_size} x grad accum {args.grad_accum} "
        f"= effective batch {args.batch_size * args.grad_accum}"
    )

    # Load the dataset
    if args.dataset == "local":
        from domains import load_local
        dataset = load_local(languages=os.environ["LANGS"].split(",") if os.environ.get("LANGS") else None)
    else:
        dataset = load_training_dataset(args.dataset)

    if args.test_mode:
        dataset["train"] = dataset["train"].select(
            range(min(int(os.environ.get("N_SAMPLES", TEST_SIZE)), len(dataset["train"])))
        )
        dataset["validation"] = dataset["validation"].select(
            range(min(int(os.environ.get("N_SAMPLES", TEST_SIZE)), len(dataset["validation"])))
        )

    expanded = dataset if args.dataset == "local" else dataset.map(
        expand_batch,
        batched=True,
        remove_columns=dataset["train"].column_names,
        load_from_cache_file=False
    )

    tokenized = expanded.map(
        tokenize_llm_example,
        fn_kwargs={
            "tokenizer": tokenizer,
            "template_kwargs": model_module.CHAT_TEMPLATE_KWARGS
        },
        remove_columns=expanded["train"].column_names,
        load_from_cache_file=False
    )

    # Pads input_ids with the pad token and labels with -100; no model is
    # passed because there are no decoder inputs to prepare.
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        label_pad_token_id=IGNORE_INDEX
    )

    train_dataloader = DataLoader(
        tokenized["train"],
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=data_collator
    )

    validation_dataloader = DataLoader(
        tokenized["validation"],
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=data_collator
    )

    num_update_steps_per_epoch = math.ceil(
        len(train_dataloader) / args.grad_accum
    )

    num_training_steps = (
        num_update_steps_per_epoch * NUM_EPOCHS
    )

    if scheduler is None:
        scheduler = get_linear_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=WARMUP_STEPS,
            num_training_steps=num_training_steps
        )

    train_model(
        model,
        tokenizer,
        train_dataloader,
        validation_dataloader,
        optimizer,
        scheduler,
        device,
        NUM_EPOCHS,
        args.grad_accum,
        MAX_GRAD_NORM,
        learning_rate,
        WARMUP_STEPS,
        num_training_steps,
        start_epoch,
        global_step,
        best_val_loss,
        epochs_without_improvement,
        EARLY_STOPPING_PATIENCE,
        run_name,
        args.test_mode
    )

    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()

    print(
        "Peak GPU memory:",
        torch.cuda.max_memory_allocated() / 1024**3,
        "GB"
    )
