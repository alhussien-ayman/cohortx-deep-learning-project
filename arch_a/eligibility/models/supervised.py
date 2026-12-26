"""Shared supervised workflow for BART and BioBART eligibility extraction."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, BartForConditionalGeneration, set_seed

from arch_a.eligibility.data.dataset import Dataset, Example, load_dataset
from arch_a.eligibility.models.evaluation import evaluate_systems
from arch_a.eligibility.models.sections import (
    EncoderPrompts, SectionBatches, SectionEvaluation, SectionTraining, register_markers,
)


def fit_source(example: Example, tokenizer, prompts: EncoderPrompts) -> Example:
    """Keep the same whole-word prefix for both BioBART prompts and numeric weights."""
    if not example.source.startswith(prompts.prefix):
        raise ValueError(f"Unexpected input prefix for PMC{example.pmcid}")
    article = example.source[len(prompts.prefix):]
    offsets = tokenizer(
        [prompt + article for prompt in prompts.prompts],
        return_offsets_mapping=True, truncation=False, verbose=False,
    )["offset_mapping"]
    # Reserve the final token for EOS in both encoder inputs.
    ends = [row[prompts.max_source - 2][1] - len(prompt)
            for prompt, row in zip(prompts.prompts, offsets, strict=True)
            if len(row) > prompts.max_source]
    if not ends:
        return example
    end = min(ends)
    text = article[:end]
    if not article[end:end + 1].isspace():
        text = re.sub(r"\S+$", "", text)
    if not text.strip():
        raise ValueError(f"No article text fits for PMC{example.pmcid}")
    return replace(example, source=prompts.prefix + text.rstrip())


def checkpoint_path(run: Path) -> Path:
    """Locate the saved model, including the winner of an older multi-stage run."""
    if (run / "config.json").is_file():
        return run
    stage = json.loads((run / "best_stage.json").read_text(encoding="utf-8"))["stage"]
    folder = {"CohortX": "cohortx", "Combined": "combined",
              "Arm C": "arm_c", "PubMed External": "pubmed_external"}[stage]
    return run / folder


@dataclass
class SupervisedRun:
    """Settings and operations shared by both section-generation notebooks."""

    checkpoint: str
    revision: str
    mode: str
    data: dict
    encoder_prompts: tuple[str, str]
    training: SectionTraining
    batch_size: int
    seed: int
    dropout: dict
    generation: dict
    generation_batch_size: int
    selection: dict
    evaluation: dict
    packing_tokenizer: str
    packing_revision: str

    def __post_init__(self):
        if self.mode not in {"combined", "cohortx_only"}:
            raise ValueError("Choose combined or cohortx_only.")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.prompts = EncoderPrompts(self.data["prefix"], self.encoder_prompts, self.data["max_source"])

    def load_data(self, saved: Path | None = None) -> Dataset:
        """Validate retrieval with its original tokenizer before adapting BioBART inputs."""
        set_seed(self.seed)
        packing = AutoTokenizer.from_pretrained(self.packing_tokenizer, revision=self.packing_revision)
        dataset = load_dataset(packing, include_pubmed_external=self.mode == "combined", **self.data)
        if saved:
            info = json.loads((saved / "settings.json").read_text(encoding="utf-8"))
            if (info["checkpoint"] != self.checkpoint or info["fold"] != self.data["fold"]
                    or info["validation_ids"] != [e.pmcid for e in dataset.validation]
                    or (info["mode"] != self.mode and info["mode"] != "sequential")):
                raise ValueError("The saved model, training mode or validation fold does not match.")
            # Early section runs used the original retrieval instruction at inference.
            self.prompts = (EncoderPrompts(info["input_prefix"], tuple(info["encoder_prompts"]), info["max_source"])
                            if "encoder_prompts" in info else None)
            self.tokenizer = AutoTokenizer.from_pretrained(checkpoint_path(saved), local_files_only=True)
        elif self.checkpoint == self.packing_tokenizer and self.revision == self.packing_revision:
            self.tokenizer = packing
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint, revision=self.revision)
        if self.checkpoint != self.packing_tokenizer and self.prompts:
            dataset = replace(dataset,
                              train=[fit_source(e, self.tokenizer, self.prompts) for e in dataset.train],
                              validation=[fit_source(e, self.tokenizer, self.prompts) for e in dataset.validation])
        print(f"{self.mode} | Train {len(dataset.train)} | Validation {len(dataset.val_pairs)}/{len(dataset.validation)}")
        return dataset

    def initialize(self) -> BartForConditionalGeneration:
        """Initialize the two decoder markers and the generation settings."""
        model = BartForConditionalGeneration.from_pretrained(self.checkpoint, revision=self.revision, **self.dropout)
        if max(self.data["max_source"], self.data["max_target"],
               self.generation["max_new_tokens"] + 3) > model.config.max_position_embeddings:
            raise ValueError("The token limits exceed the model's positional embeddings.")
        register_markers(self.tokenizer, model)
        model.generation_config.update(**self.generation)
        print(f"Parameters {model.num_parameters():,} | Trainable {model.num_parameters(only_trainable=True):,}")
        return model.to(self.device)

    def loaders(self, model, dataset: Dataset) -> tuple[DataLoader, DataLoader]:
        """Prepare paired sections and shuffle training papers only."""
        collate = SectionBatches(self.tokenizer, model.config.decoder_start_token_id,
                                 self.data["max_target"], self.training, self.prompts)
        paired = collate.prepare(dataset)
        train = DataLoader(list(paired.train_pairs.values()), batch_size=self.batch_size,
                           collate_fn=collate, shuffle=True, generator=torch.Generator().manual_seed(self.seed))
        val = DataLoader(list(paired.val_pairs.values()), batch_size=self.batch_size, collate_fn=collate)
        return train, val

    def _evaluator(self, dataset: Dataset) -> SectionEvaluation:
        return SectionEvaluation(self.tokenizer, dataset.validation, self.generation_batch_size,
                                 self.generation, encoder_prompts=self.prompts, **self.selection)

    def fit(self, model, dataset: Dataset, train: DataLoader, val: DataLoader,
            output: Path) -> tuple[Path, pd.DataFrame]:
        """Keep a single best checkpoint and its reproducibility metadata."""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run = output / f"sections_fold{self.data['fold']}_{self.mode}_{stamp}"
        losses = self.training.fit_model(model, self.tokenizer, train, val, run,
                                         stage=self.mode, evaluate=self._evaluator(dataset))
        losses.to_csv(run / "losses.csv")
        config = asdict(self)
        config["data"]["external_exclude"] = sorted(self.data["external_exclude"])
        config.update(fold=self.data["fold"], input_prefix=self.data["prefix"], max_source=self.data["max_source"],
                      best_epoch=int(losses.selection.idxmax()), validation_ids=[e.pmcid for e in dataset.validation])
        (run / "settings.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        return run, losses

    def score(self, run: Path, dataset: Dataset, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Generate from the saved winner and compute the full set of metrics once."""
        path = checkpoint_path(run)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = BartForConditionalGeneration.from_pretrained(path, local_files_only=True).to(self.device).eval()
        results = self._evaluator(dataset).predict(model)
        del model
        predictions = run / "predictions.jsonl"
        results.reset_index().to_json(predictions, orient="records", lines=True, force_ascii=False)
        detailed, metrics = evaluate_systems(results, {name: ""}, device=self.device, **self.evaluation)
        detailed.reset_index().to_json(predictions, orient="records", lines=True, force_ascii=False)
        metrics.to_csv(run / "metrics.csv")
        return results, metrics


def plot_losses(losses: pd.DataFrame) -> pd.DataFrame:
    """Plot both losses and compare the lowest loss with the selected epoch."""
    import matplotlib.pyplot as plt

    ax = losses[["train", "validation"]].plot(figsize=(6, 3), xlabel="Epoch", ylabel="Loss", marker="o")
    ax.set_xticks(losses.index)
    plt.tight_layout()
    plt.show()
    columns = ["selected", "validation", "fm3s", "cross_shared", "cross_identical", "selection"]
    return losses.loc[losses.selected | (losses.index == losses.validation.idxmin()), columns].round(4)
