"""Fine-tune BART on FM3S-selected answers and compare checkpoints on the original fold."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import (
    BartForConditionalGeneration, DataCollatorForSeq2Seq, set_seed,
)

from arch_a.eligibility.data.dataset import Example
from arch_a.eligibility.models.metric import EligibilityScorer
from arch_a.eligibility.models.training import FineTuning
from shared.data import read_jsonl


def make_loaders(tokenizer, selected_path: Path, examples: list[Example], validation: list[Example],
                 *, max_target: int, batch_size: int, seed: int) -> tuple[DataLoader, DataLoader]:
    """Train on generated answers only. Keep full validation references for final scoring."""
    selected = list(read_jsonl(selected_path))
    train_ids = {e.pmcid for e in examples}
    if train_ids.intersection(e.pmcid for e in validation):
        raise ValueError("Validation paper found in the RAFT training set.")
    if len(train_ids) != len(examples) or len(selected) != len(examples):
        raise ValueError("Expected one selected target per training paper.")

    train, val = [], []
    for e, row in zip(examples, selected, strict=True):
        if (row["pmcid"], row["dataset"], row["input"]) != (e.pmcid, e.dataset, e.source):
            raise ValueError(f"Selection does not match training paper PMC{e.pmcid}")
        target = row["output"]
        pair = tokenizer(e.source, text_target=target, truncation=False, verbose=False)
        if not target.strip() or len(pair["labels"]) > max_target:
            raise ValueError(f"Empty or oversized selected answer for PMC{e.pmcid}")
        train.append(dict(pair))
    for e in validation:
        pair = tokenizer(e.source, text_target=e.reference, truncation=False, verbose=False)
        if e.reference.strip() and len(pair["labels"]) <= max_target:
            val.append(dict(pair))
    if not train or not val:
        raise ValueError("Need nonempty training and validation loss sets.")
    collator = DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100, return_tensors="pt")
    train_loader = DataLoader(train, batch_size=batch_size, collate_fn=collator, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val, batch_size=batch_size, collate_fn=collator)
    return train_loader, val_loader


class Training(FineTuning):
    """Refine a supervised BART checkpoint on reward-ranked targets."""

    def fit(self, checkpoint: Path, tokenizer, train: DataLoader, val: DataLoader, output: Path,
            *, device: str, seed: int, decoding: dict, dropout: dict | None = None) -> pd.DataFrame:
        """Always start from supervised weights. Save only the lowest validation-loss model."""
        set_seed(seed)
        model = BartForConditionalGeneration.from_pretrained(
            checkpoint, local_files_only=True, **(dropout or {})
        ).to(device)
        model.generation_config.update(**decoding)
        return self.fit_model(model, tokenizer, train, val, output, stage="RAFT")


@torch.inference_mode()
def _predict(checkpoint: Path, tokenizer, sources: list[str], device: str,
             batch_size: int, decoding: dict) -> list[str]:
    model = BartForConditionalGeneration.from_pretrained(checkpoint, local_files_only=True).to(device).eval()
    predictions = []
    for start in tqdm(range(0, len(sources), batch_size), desc=checkpoint.name):
        inputs = tokenizer(sources[start:start + batch_size], padding=True, truncation=False, return_tensors="pt")
        output = model.generate(**inputs.to(device), **decoding)
        predictions.extend(tokenizer.batch_decode(output, skip_special_tokens=True))
    return predictions


def compare_checkpoints(supervised: Path, refined: Path, tokenizer, validation: list[Example],
                        *, device: str, batch_size: int, decoding: dict) -> pd.DataFrame:
    """Score one prediction per model per held-out paper with identical deterministic decoding."""
    if decoding.get("do_sample") is not False or decoding.get("num_return_sequences", 1) != 1:
        raise ValueError("Evaluation requires one deterministic prediction per paper.")
    scorer = EligibilityScorer()
    sources = [e.source for e in validation]
    result = pd.DataFrame({"pmcid": [e.pmcid for e in validation],
                           "reference": [e.reference for e in validation]}).set_index("pmcid")
    for name, path in (("supervised", supervised), ("raft", refined)):
        texts = _predict(path, tokenizer, sources, device, batch_size, decoding)
        result[name + "_prediction"] = texts
        result[name + "_fm3s"] = [scorer.score(text, e.reference)
                                  for text, e in zip(texts, validation, strict=True)]
    result["delta"] = result.raft_fm3s - result.supervised_fm3s
    return result


def paired_interval(delta: pd.Series, repeats: int, seed: int) -> tuple[float, float]:
    """95% paired bootstrap interval for mean held-out FM3S change."""
    draws = np.random.default_rng(seed).choice(delta.to_numpy(), size=(repeats, len(delta)))
    low, high = np.quantile(draws.mean(axis=1), [0.025, 0.975])
    return float(low), float(high)
