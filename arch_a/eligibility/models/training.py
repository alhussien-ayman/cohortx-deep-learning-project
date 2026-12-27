"""Training loop shared by supervised fine-tuning and RAFT."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup


EpochEvaluator = Callable[[torch.nn.Module], dict[str, float]]


@dataclass(frozen=True)
class FineTuning:
    """BART fine-tuning with token-weighted cross-entropy."""

    epochs: int
    patience: int
    learning_rate: float
    weight_decay: float
    warmup_ratio: float
    accumulation_steps: int
    max_grad_norm: float
    bf16: bool = False

    def _weight(self, batch: dict) -> int:
        return batch["labels"].ne(-100).sum().item()

    def _loss(self, model, inputs: dict) -> torch.Tensor:
        return model(**inputs, use_cache=False).loss

    def _epoch(self, model, loader: DataLoader, optimizer=None, scheduler=None) -> float:
        training = optimizer is not None
        model.train(training)
        if training:
            optimizer.zero_grad(set_to_none=True)
        loss_sum, total, pending = 0.0, 0, 0
        use_bf16 = (
            self.bf16 and torch.device(model.device).type == "cuda"
            and torch.cuda.get_device_capability(model.device)[0] >= 8
            and torch.cuda.is_bf16_supported()
        )
        with torch.set_grad_enabled(training):
            for step, batch in enumerate(loader, 1):
                weight = self._weight(batch)
                inputs = {k: v.to(model.device) for k, v in batch.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    loss = self._loss(model, inputs)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at batch {step}")
                loss_sum += loss.item() * weight
                total += weight
                if not training:
                    continue
                (loss * weight).backward()
                pending += weight
                if step % self.accumulation_steps == 0 or step == len(loader):
                    # Normalize even a partial final window by its actual contribution.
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
                  *, stage: str, evaluate: EpochEvaluator | None = None) -> pd.DataFrame:
        """Keep this stage's best generation score, or lowest loss without an evaluator."""
        if min(self.epochs, self.patience, self.accumulation_steps) < 1 or self.learning_rate <= 0:
            raise ValueError("Epochs, patience, accumulation steps and learning rate must be positive.")
        output.mkdir(parents=True, exist_ok=False)
        # Exclude biases and layer normalization parameters from weight decay.
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW([
            {"params": [p for p in params if p.ndim > 1], "weight_decay": self.weight_decay},
            {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0},
        ], lr=self.learning_rate)
        updates = self.epochs * math.ceil(len(train) / self.accumulation_steps)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=math.ceil(updates * self.warmup_ratio), num_training_steps=updates,
        )
        history = []
        best_score, best_epoch = -math.inf, 0
        for epoch in tqdm(range(1, self.epochs + 1), desc=stage):
            train_loss = self._epoch(model, train, optimizer, scheduler)
            val_loss = self._epoch(model, val)
            metrics = evaluate(model) if evaluate is not None else {}
            score = metrics["selection"] if evaluate is not None else -val_loss
            if not math.isfinite(score):
                raise FloatingPointError(f"Non-finite selection score in {stage} epoch {epoch}")
            history.append(dict(epoch=epoch, train=train_loss, validation=val_loss, **metrics))
            if evaluate is not None:
                tqdm.write(f"{stage} {epoch} | FM3S {metrics['fm3s']:.4f} | selection {score:.4f}")
            if score > best_score:
                best_score, best_epoch = score, epoch
                model.save_pretrained(output, safe_serialization=True)
                tokenizer.save_pretrained(output)
            elif epoch - best_epoch >= self.patience:
                break
        table = pd.DataFrame(history).set_index("epoch")
        if evaluate is not None:
            table["selected"] = table.index == best_epoch
        return table
