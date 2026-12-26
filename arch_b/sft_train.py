"""QLoRA supervised fine-tuning of Qwen2.5-1.5B-Instruct for Architecture B.

Reads the JSONL built by arch_b/sft_build.py (folds 1-4, fold 0 untouched) and
trains a LoRA adapter (4-bit base, completion-token loss).

Run (from the repo root, CUDA GPU):
    python arch_b/sft_train.py --data data/sft_train.jsonl --out sft_out
    python arch_b/sft_train.py --epochs 2 --lr 1e-4 --rank 16 --alpha 32
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from torch.utils.checkpoint import checkpoint


def chunked_loss(model, input_ids, labels, chunk: int = 512):
    """Completion-token cross-entropy without materialising the full logits.

    Qwen's vocab is 151,936, so a 4k-token sequence would need a 2.5 GB fp32
    logits tensor. Compute the transformer features, then lm_head + CE in
    chunks of `chunk` tokens, checkpointed so backward recomputes one chunk.
    """
    import torch.nn.functional as F

    base = model.base_model.model  # PeftModel(Qwen2ForCausalLM)
    hidden = base.model(input_ids=input_ids, use_cache=False).last_hidden_state
    shift_hidden = hidden[:, :-1, :]
    shift_labels = labels[:, 1:]

    total = 0.0
    n_tok = 0
    for s in range(0, shift_hidden.size(1), chunk):
        hc = shift_hidden[:, s:s + chunk, :]
        lc = shift_labels[:, s:s + chunk]
        valid = int((lc != -100).sum())
        if valid == 0:
            continue

        def _loss(hh, ll):
            logits = base.lm_head(hh)
            return F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                   ll.reshape(-1), ignore_index=-100, reduction="sum")

        total = total + checkpoint(_loss, hc, lc, use_reentrant=False)
        n_tok += valid
    return total / max(1, n_tok)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/sft_train.jsonl")
    p.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--out", default="sft_out")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def build_example(tokenizer, record: dict):
    """Return (input_ids, labels). Labels are -100 on the prompt part."""
    prompt_text = tokenizer.apply_chat_template(
        record["messages"], tokenize=False, add_generation_prompt=True
    )
    prompt_ids = tokenizer(prompt_text).input_ids
    target_text = record["target"] + tokenizer.eos_token
    target_ids = tokenizer(target_text, add_special_tokens=False).input_ids
    input_ids = prompt_ids + target_ids
    labels = [-100] * len(prompt_ids) + target_ids
    return input_ids, labels


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        get_cosine_schedule_with_warmup,
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = [json.loads(line) for line in open(args.data, encoding="utf-8") if line.strip()]
    print(f"{len(records)} SFT records from {args.data}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    examples = []
    skipped = 0
    for r in records:
        ids, labels = build_example(tokenizer, r)
        if len(ids) > args.max_len:
            skipped += 1
            continue
        examples.append((ids, labels))
    lens = sorted(len(x[0]) for x in examples)
    print(f"kept {len(examples)} examples (skipped {skipped} > {args.max_len} tokens); "
          f"token len p50={lens[len(lens)//2]} p95={lens[int(len(lens)*0.95)]} max={lens[-1]}",
          flush=True)

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, quantization_config=bnb, device_map="auto", torch_dtype=torch.float16
    )
    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    lora = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay,
    )
    steps_per_epoch = math.ceil(len(examples) / args.accum)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(0.03 * total_steps)), num_training_steps=total_steps
    )
    scaler = torch.cuda.amp.GradScaler()

    step = 0
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        losses = []
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for i, (ids, labels) in enumerate(examples):
            input_ids = torch.tensor([ids], dtype=torch.long, device="cuda")
            labels_t = torch.tensor([labels], dtype=torch.long, device="cuda")
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = chunked_loss(model, input_ids, labels_t)
            scaler.scale(loss / args.accum).backward()
            losses.append(float(loss.item()))
            if (i + 1) % args.accum == 0 or (i + 1) == len(examples):
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 5 == 0 or step == total_steps:
                    print(f"epoch {epoch} step {step}/{total_steps} "
                          f"loss {sum(losses[-args.accum:]) / max(1, len(losses[-args.accum:])):.4f} "
                          f"lr {scheduler.get_last_lr()[0]:.2e} "
                          f"elapsed {time.time() - epoch_start:.0f}s", flush=True)
        ep_dir = out_dir / f"epoch{epoch}"
        model.save_pretrained(ep_dir)
        print(f"epoch {epoch} done: mean loss {sum(losses) / len(losses):.4f}; "
              f"saved adapter to {ep_dir}", flush=True)

    print("SFT DONE", flush=True)


if __name__ == "__main__":
    main()
