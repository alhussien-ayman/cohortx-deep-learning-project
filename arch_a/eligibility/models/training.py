"""BART training stages shared by supervised fine-tuning and RAFT."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import BartForConditionalGeneration, get_linear_schedule_with_warmup

from arch_a.eligibility.data.dataset import Dataset


def checkpoint_prefix(fold: int, experiment: str, mode: str) -> str:
    """Keep existing combined checkpoint names and separate sequential runs."""
    if experiment not in {"E10", "E12"} or mode not in {"combined", "sequential"}:
        raise ValueError("Choose E10 or E12 and combined or sequential training.")
    suffix = "_e12_v1" if experiment == "E12" else ""
    if mode == "sequential":
        suffix += "_sequential"
    return f"fold{fold}_hybrid_structure{suffix}_arm_c_"


@dataclass(frozen=True)
class FineTuning:
    """One stage of BART fine-tuning with token-weighted cross-entropy."""

    epochs: int
    patience: int
    learning_rate: float
    weight_decay: float
    warmup_ratio: float
    accumulation_steps: int
    max_grad_norm: float

    def _epoch(self, model, loader: DataLoader, optimizer=None, scheduler=None) -> float:
        training = optimizer is not None
        model.train(training)
        if training:
            optimizer.zero_grad(set_to_none=True)
        loss_sum, total, pending = 0.0, 0, 0
        with torch.set_grad_enabled(training):
            for step, batch in enumerate(loader, 1):
                tokens = batch["labels"].ne(-100).sum().item()
                inputs = {k: v.to(model.device) for k, v in batch.items()}
                loss = model(**inputs, use_cache=False).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at batch {step}")
                loss_sum += loss.item() * tokens
                total += tokens
                if not training:
                    continue
                (loss * tokens).backward()
                pending += tokens
                if step % self.accumulation_steps == 0 or step == len(loader):
                    # The last window can be shorter and each target has a different length.
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.div_(pending)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm,
                                                   error_if_nonfinite=True)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    pending = 0
        return loss_sum / total

    def fit_model(self, model, tokenizer, train: DataLoader, val: DataLoader, output: Path,
                  *, stage: str) -> pd.DataFrame:
        """Start a fresh optimizer and keep this stage's lowest validation loss."""
        if min(self.epochs, self.patience, self.accumulation_steps) < 1 or self.learning_rate <= 0:
            raise ValueError("Epochs, patience, accumulation steps and learning rate must be positive.")
        output.mkdir(parents=True, exist_ok=False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        updates = self.epochs * math.ceil(len(train) / self.accumulation_steps)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=math.ceil(updates * self.warmup_ratio), num_training_steps=updates,
        )
        history = []
        best_loss, best_epoch = math.inf, 0
        for epoch in tqdm(range(1, self.epochs + 1), desc=stage):
            train_loss = self._epoch(model, train, optimizer, scheduler)
            val_loss = self._epoch(model, val)
            history.append(dict(epoch=epoch, train=train_loss, validation=val_loss))
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                model.save_pretrained(output, safe_serialization=True)
                tokenizer.save_pretrained(output)
            elif epoch - best_epoch >= self.patience:
                break
        return pd.DataFrame(history).set_index("epoch")


@dataclass(frozen=True)
class Stage:
    """Training examples and optimizer settings for one pass through a dataset."""

    name: str
    loader: DataLoader
    settings: FineTuning


def training_stages(dataset: Dataset, mode: str, settings: FineTuning, *, arm_epochs: int,
                    cohort_epochs: int, cohort_lr: float, batch_size: int, collate, seed: int) -> list[Stage]:
    """Use identical screened pairs in a single shuffled pool or two disjoint stages."""
    if mode == "combined":
        plan = [("Combined", settings)]
    elif mode == "sequential":
        plan = [
            ("Arm C", replace(settings, epochs=arm_epochs)),
            ("CohortX", replace(settings, epochs=cohort_epochs, learning_rate=cohort_lr)),
        ]
    else:
        raise ValueError("Choose combined or sequential training.")

    stages = []
    for name, config in plan:
        pairs = [dataset.train_pairs[e.pmcid] for e in dataset.train
                 if mode == "combined" or e.dataset == name]
        if not pairs or config.epochs < 1 or config.learning_rate <= 0:
            raise ValueError(f"Check training pairs, epochs and learning rate for {name}.")
        loader = DataLoader(pairs, batch_size=batch_size, collate_fn=collate, shuffle=True,
                            generator=torch.Generator().manual_seed(seed))
        stages.append(Stage(name, loader, config))
    return stages


def fit_supervised(model, tokenizer, stages: list[Stage], val: DataLoader, output: Path) -> pd.DataFrame:
    """Transfer the best Arm C weights and retain only the final inference checkpoint."""
    output.parent.mkdir(parents=True, exist_ok=True)
    history = []
    with TemporaryDirectory(dir=output.parent) as temp:
        for index, stage in enumerate(stages):
            final = index == len(stages) - 1
            path = output if final else Path(temp) / "arm_c"
            losses = stage.settings.fit_model(model, tokenizer, stage.loader, val, path, stage=stage.name)
            history.append(losses.assign(stage=stage.name))
            if not final:
                # Load on CPU so the transition never needs two models on the GPU.
                best = BartForConditionalGeneration.from_pretrained(path, local_files_only=True)
                model.load_state_dict(best.state_dict())
                del best
    result = pd.concat(history, ignore_index=True)
    result.index = pd.RangeIndex(1, len(result) + 1, name="epoch")
    return result
