"""Training-only candidate generation and ranking for eligibility RAFT."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import torch
import transformers
from tqdm.auto import tqdm

from arch_a.eligibility.data.dataset import Example
from arch_a.eligibility.models.metric import EligibilityScorer, split_criteria
from shared.data import read_jsonl, write_jsonl


def supervised_checkpoint(directory: Path, name: str, fold: int, external_count: int) -> Path:
    """RAFT requires a historical joint decoder trained with the reviewed exclusions."""
    # These prefixes exist only in previously saved joint-generation runs.
    base = f"fold{fold}_hybrid_structure_e12_v1_"
    prefixes = tuple(f"{base}{tag}pubmed_external_{external_count}_" for tag in ("", "sequential_"))
    paths = [directory / name] if name else sorted(directory.glob(base + "*"))
    runs = [p for p in paths if p.name.replace("_arm_c_", "_pubmed_external_").startswith(prefixes)
            and (p / "model.safetensors").is_file()]
    if len(runs) != 1:
        raise ValueError(f"Choose one matching joint BART checkpoint for fold {fold}. Found {len(runs)}.")
    return runs[0]


def pilot_examples(pool: list[Example], per_source: int | None, seed: int) -> list[Example]:
    """Draw equal-sized groups reproducibly, or keep the full pool with None."""
    if not pool or len({e.pmcid for e in pool}) != len(pool):
        raise ValueError("Expected unique training PMCIDs and a nonempty pool.")
    if per_source is None:
        return pool
    if per_source < 1:
        raise ValueError("Use a positive pilot size per source.")
    rng = random.Random(seed)
    return [item for source in ("CohortX", "PubMed External")
            for item in rng.sample([e for e in pool if e.dataset == source], per_source)]


@dataclass(frozen=True)
class Sampling:
    """Candidate settings independent of the checkpoint's inference defaults."""

    samples: int = 8
    temperature: float = 0.8
    top_p: float = 0.92
    top_k: int = 50
    beams: int = 4
    max_length: int = 384
    no_repeat_ngram_size: int = 10

    @torch.inference_mode()
    def generate(self, model, tokenizer, source: str) -> list[dict]:
        """Return the deterministic beam first, followed by all sampled sequences."""
        encoded = tokenizer(source, truncation=False, return_tensors="pt").to(model.device)
        # Clear the supervised max_new_tokens setting, which would override max_length.
        common = dict(max_length=self.max_length, max_new_tokens=None,
                      no_repeat_ngram_size=self.no_repeat_ngram_size)
        sampled = model.generate(**encoded, **common, do_sample=True, num_beams=1, early_stopping=False,
                                 num_return_sequences=self.samples, temperature=self.temperature,
                                 top_p=self.top_p, top_k=self.top_k)
        beam = model.generate(**encoded, **common, do_sample=False, num_beams=self.beams,
                              early_stopping=True, num_return_sequences=1)
        outputs = []
        for i, sequence in enumerate([beam[0], *sampled]):
            length = int(sequence.ne(tokenizer.pad_token_id).sum())
            outputs.append(dict(candidate=f"sample_{i}" if i else "beam", tokens=length,
                                at_limit=length == self.max_length,
                                text=tokenizer.decode(sequence, skip_special_tokens=True)))
        return outputs


def run_directory(root: Path, checkpoint: Path, examples: list[Example], sampling: Sampling,
                  seed: int, device: str) -> Path:
    """Separate caches by checkpoint contents, selected examples and sampling settings."""
    digest = hashlib.sha256()
    for name in ["model.safetensors", "config.json", "generation_config.json",
                 "tokenizer.json", "tokenizer_config.json"]:
        with (checkpoint / name).open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
    data = json.dumps([asdict(e) for e in examples], sort_keys=True).encode()
    config = dict(checkpoint=checkpoint.name, checkpoint_sha256=digest.hexdigest(),
                  data_sha256=hashlib.sha256(data).hexdigest(), ids=[e.pmcid for e in examples],
                  sampling=asdict(sampling), seed=seed, device=str(device),
                  transformers=transformers.__version__, torch=torch.__version__)
    metadata = json.dumps(config, indent=2, sort_keys=True)
    folder = root / checkpoint.name / hashlib.sha256(metadata.encode()).hexdigest()[:16]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "settings.json").write_text(metadata, encoding="utf-8")
    return folder


def generate_candidates(model, tokenizer, examples: list[Example], sampling: Sampling,
                        seed: int, folder: Path) -> list[dict]:
    """Cache each finished paper so an interrupted pilot can continue safely."""
    rows = []
    model.eval()
    for e in tqdm(examples, desc="Generate"):
        path = folder / "candidates" / f"{e.pmcid}.jsonl"
        if not path.exists():
            torch.manual_seed(seed + int(e.pmcid))
            candidates = sampling.generate(model, tokenizer, e.source)
            staged = path.with_suffix(".tmp")
            write_jsonl(staged, (dict(pmcid=e.pmcid, dataset=e.dataset, **c) for c in candidates))
            staged.replace(path)
        group = list(read_jsonl(path))
        expected = ["beam"] + [f"sample_{i+1}" for i in range(sampling.samples)]
        if ([c["candidate"] for c in group] != expected
                or any(c["pmcid"] != e.pmcid or c["dataset"] != e.dataset for c in group)):
            raise ValueError(f"Invalid cached candidates in {path}")
        rows.extend(group)
    return rows


def select_best(group: list[dict]) -> dict:
    """Maximize section-aware FM3S, preferring the beam on ties."""
    return max(group, key=lambda c: (c["fm3s"], c["candidate"] == "beam"))


def score_candidates(examples: list[Example], candidates: list[dict], folder: Path) -> pd.DataFrame:
    """Rank generated training targets against their own references using FM3S."""
    groups = {e.pmcid: [] for e in examples}
    for c in candidates:
        groups[c["pmcid"]].append(c)
    scorer = None
    rows, selected = [], []
    for e in tqdm(examples, desc="Score"):
        group = groups[e.pmcid]
        if len(group) < 2 or group[0]["candidate"] != "beam":
            raise ValueError(f"Missing baseline or samples for PMC{e.pmcid}")
        path = folder / "scores" / f"{e.pmcid}.jsonl"
        if not path.exists():
            if scorer is None:
                scorer = EligibilityScorer()
            # Sampling can produce the same answer more than once.
            values = {text: scorer.score(text, e.reference) for text in dict.fromkeys(c["text"] for c in group)}
            scored = [dict(c, fm3s=values[c["text"]]) for c in group]
            staged = path.with_suffix(".tmp")
            write_jsonl(staged, scored)
            staged.replace(path)
        scored = list(read_jsonl(path))
        if [{k: v for k, v in s.items() if k != "fm3s"} for s in scored] != group:
            raise ValueError(f"Scores do not match generated candidates for PMC{e.pmcid}")
        best = select_best(scored)
        selected.append(dict(pmcid=e.pmcid, dataset=e.dataset, input=e.source, output=best["text"],
                             candidate=best["candidate"], fm3s=best["fm3s"]))
        rows.extend(scored)
    write_jsonl(folder / "selected.jsonl", selected)
    return pd.DataFrame(rows)


def inspect_selection(scores: pd.DataFrame) -> pd.DataFrame:
    """Compare the selected training answer with the beam and the sampled answers."""
    rows = []
    for (dataset, pmcid), frame in scores.groupby(["dataset", "pmcid"], sort=False):
        group = frame.to_dict("records")
        beam = next(c for c in group if c["candidate"] == "beam")
        best = select_best(group)
        samples = frame.loc[frame.candidate.ne("beam")]
        complete = frame.text.map(lambda text: all(split_criteria(text)))
        rows.append(dict(
            dataset=dataset, pmcid=pmcid, selected=best["candidate"],
            unique=frame.text.nunique(), at_limit=int(frame.at_limit.sum()),
            beam_fm3s=beam["fm3s"], selected_fm3s=best["fm3s"],
            delta=best["fm3s"] - beam["fm3s"], sample_fm3s=samples.fm3s.mean(),
            both_sections=all(split_criteria(best["text"])),
            beam_both=all(split_criteria(beam["text"])), any_both=complete.any(),
        ))
    return pd.DataFrame(rows).set_index("pmcid")


def selection_summary(detail: pd.DataFrame) -> pd.DataFrame:
    """Compare reward selection with beam and uniform sampling, weighting papers equally."""
    groups = {"All": detail, **dict(iter(detail.groupby("dataset")))}
    summary = {}
    for name, group in groups.items():
        summary[name] = {
            "Papers": len(group),
            "Mean distinct answers": group.unique.mean(),
            "Answers at length limit": group.at_limit.sum(),
            "Sample selected": group.selected.ne("beam").sum(),
            "Beam selected": group.selected.eq("beam").sum(),
            "FM3S · beam": group.beam_fm3s.mean(),
            "FM3S · mean sample": group.sample_fm3s.mean(),
            "FM3S · selected": group.selected_fm3s.mean(),
            "FM3S · gain over beam": group.delta.mean(),
            "Both sections · beam": group.beam_both.sum(),
            "Both sections · selected": group.both_sections.sum(),
            "Both sections · available": group.any_both.sum(),
        }
    return pd.DataFrame(summary)
