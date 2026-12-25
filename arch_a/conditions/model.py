"""Conditions of one study: two small text-to-text models write them, then a vote picks one.

1. train   SciFive-base and Flan-T5-base are fine-tuned to write "cond1 ; cond2" from the title,
           keywords and abstract. Each model is kept after epoch 6 and after epoch 10: 4 voters.
2. decode  beam search gives the 8 most likely answers of every voter.
3. vote    the condition closest on average to all those answers wins (Minimum Bayes Risk with the
           official BioBERT similarity). Only one is returned: a wrong extra one lowers the score.

The full run, with outputs, is in conditions_kaggle.ipynb.
"""

from __future__ import annotations

import ast
import math
import random
import re
from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np

from arch_a.metric import Embedder
from shared.schema import Article

SEP = " ; "
MODELS = ("razent/SciFive-base-Pubmed_PMC", "google/flan-t5-base")
PROMPT = "List the medical conditions studied in this clinical study."


# --------------------------------------------------------------------------- #
# Data helpers
# --------------------------------------------------------------------------- #
def parse_conditions(value) -> list[str]:
    """Gold cell -> list of strings ("['A', 'B']" or a plain string)."""
    if isinstance(value, (list, tuple)):
        items = list(value)
    else:
        s = str(value or "").strip()
        try:
            items = ast.literal_eval(s) if s.startswith("[") else [s]
        except (ValueError, SyntaxError):
            items = [s]
    out = []
    for x in items:
        x = re.sub(r"\s+", " ", str(x)).strip(" .;,")
        if x and x.lower() not in {o.lower() for o in out}:
            out.append(x)
    return out


def source_text(article: Article, max_abstract_chars: int = 2500) -> str:
    kw = ", ".join(article.keywords[:15])
    return (f"{PROMPT}\n\nTitle: {article.title}\nKeywords: {kw}\n"
            f"Abstract: {article.abstract_text[:max_abstract_chars]}")


def target_text(conditions: Sequence[str]) -> str:
    return SEP.join(conditions)


def split_generated(text: str, max_items: int = 6) -> list[str]:
    return parse_conditions([p for p in text.split(";")])[:max_items]


# --------------------------------------------------------------------------- #
# Seq2seq training
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    model_name: str = MODELS[0]
    epochs: int = 10
    checkpoints: tuple[int, ...] = (6, 10)       # each checkpoint is one voter
    lr: float = 3e-4
    batch_size: int = 8
    grad_accum: int = 1
    max_source_len: int = 512
    max_target_len: int = 64
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    seed: int = 42


def set_seed(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_seq2seq(model_name: str, device: str):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
    return tok, model


def train_iter(cfg: TrainConfig, sources: list[str], targets: list[str],
               device: str, log=print) -> Iterator[tuple[int, object, object, list[float]]]:
    """Fine-tune and yield (epoch, tokenizer, model, loss_history) at each checkpoint.

    Plain fp32 AdamW loop: T5 is unstable in fp16, and the T4 has no bf16.
    """
    import torch
    from transformers import get_linear_schedule_with_warmup

    set_seed(cfg.seed)
    tok, model = load_seq2seq(cfg.model_name, device)
    enc = tok(sources, max_length=cfg.max_source_len, truncation=True)
    lab = tok(text_target=targets, max_length=cfg.max_target_len, truncation=True)
    n = len(sources)
    steps_per_epoch = math.ceil(n / (cfg.batch_size * cfg.grad_accum))
    total = steps_per_epoch * cfg.epochs
    no_decay = ("bias", "layer_norm.weight", "LayerNorm.weight")
    params = [
        {"params": [p for k, p in model.named_parameters() if not any(nd in k for nd in no_decay)],
         "weight_decay": cfg.weight_decay},
        {"params": [p for k, p in model.named_parameters() if any(nd in k for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(params, lr=cfg.lr)
    sched = get_linear_schedule_with_warmup(opt, int(cfg.warmup_ratio * total), total)
    losses: list[float] = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = np.random.permutation(n)
        running, count = 0.0, 0
        for bi in range(0, n, cfg.batch_size):
            idx = order[bi:bi + cfg.batch_size]
            batch = tok.pad({"input_ids": [enc["input_ids"][i] for i in idx],
                             "attention_mask": [enc["attention_mask"][i] for i in idx]},
                            return_tensors="pt")
            labels = tok.pad({"input_ids": [lab["input_ids"][i] for i in idx]},
                             return_tensors="pt")["input_ids"]
            labels[labels == tok.pad_token_id] = -100
            out = model(input_ids=batch["input_ids"].to(device),
                        attention_mask=batch["attention_mask"].to(device),
                        labels=labels.to(device))
            (out.loss / cfg.grad_accum).backward()
            running += out.loss.item()
            count += 1
            if count % cfg.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
        losses.append(running / max(count, 1))
        log(f"    epoch {epoch:2d}  train loss {losses[-1]:.4f}")
        if epoch in cfg.checkpoints:
            model.eval()
            yield epoch, tok, model, list(losses)


# --------------------------------------------------------------------------- #
# Decoding and vote
# --------------------------------------------------------------------------- #
Candidate = tuple[list[str], float]          # (condition list, log-probability)


def generate_candidates(tok, model, sources: list[str], device: str, num_beams: int = 8,
                        num_return: int = 8, batch_size: int = 4,
                        max_source_len: int = 512, max_new_tokens: int = 64
                        ) -> list[list[Candidate]]:
    """Beam search with a small batch (beams multiply memory: batch x num_beams sequences,
    each with a cross-attention cache over the 512-token source). On CUDA OOM the batch is
    halved and retried, down to one article at a time."""
    import torch

    def _generate(chunk: list[str]):
        enc = tok(chunk, max_length=max_source_len, truncation=True, padding=True,
                  return_tensors="pt").to(device)
        gen = model.generate(**enc, num_beams=num_beams, num_return_sequences=num_return,
                             max_new_tokens=max_new_tokens, output_scores=True,
                             return_dict_in_generate=True, early_stopping=True)
        return (tok.batch_decode(gen.sequences, skip_special_tokens=True),
                gen.sequences_scores.cpu().numpy())

    out: list[list[Candidate]] = []
    model.eval()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()            # drop cached training activations first
    with torch.no_grad():
        i = 0
        while i < len(sources):
            chunk = sources[i:i + batch_size]
            try:
                texts, scores = _generate(chunk)
            except torch.cuda.OutOfMemoryError:
                if batch_size == 1:
                    raise
                torch.cuda.empty_cache()
                batch_size = max(1, batch_size // 2)
                continue
            i += len(chunk)
            for j in range(len(chunk)):
                cands: list[Candidate] = []
                seen = set()
                for t, s in zip(texts[j * num_return:(j + 1) * num_return],
                                scores[j * num_return:(j + 1) * num_return]):
                    items = split_generated(t)
                    key = tuple(x.lower() for x in items)
                    if items and key not in seen:
                        seen.add(key)
                        cands.append((items, float(s)))
                out.append(cands or [(["Not Specified"], 0.0)])
    return out


def vote(voters: Sequence[Sequence[Candidate]], emb: Embedder) -> str:
    """One condition for one article. `voters` holds the beams of each model and epoch.

    Candidates are all the conditions written in any beam. A candidate's score is its average
    similarity to the first condition of every beam, weighted by the beam's probability.
    """
    names = list({c.lower(): c for beams in voters for items, _ in beams for c in items}.values())
    vectors, score = emb.matrix(names), np.zeros(len(names))
    for beams in voters:
        logp = np.array([lp for _, lp in beams])
        weight = np.exp(logp - logp.max())
        firsts = emb.matrix([items[0] for items, _ in beams])
        score += (vectors @ firsts.T) @ (weight / weight.sum())
    return names[int(np.argmax(score))]
