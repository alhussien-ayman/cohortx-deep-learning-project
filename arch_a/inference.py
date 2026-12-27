"""Predict CohortX fields for a single PMC article using the selected local models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import logging

from arch_a.conditions.model import generate_candidates, load_seq2seq, source_text, vote
from arch_a.metric import Embedder, SCORER_MODEL
from arch_a.pipeline import MODELS_DIR, Pipeline
from arch_a.sex.rules import predict_sex
from shared.parse import parse_nxml
from shared.schema import Article, Prediction

VOTERS = ("scifive_epoch6", "scifive_epoch10", "flan_t5_epoch6", "flan_t5_epoch10")


def predict_conditions(article: Article, folder: Path, device: str) -> list[str]:
    """Run one generator at a time to limit peak memory."""
    source = source_text(article)
    voters = []
    for name in VOTERS:
        tokenizer, model = load_seq2seq(str(folder / name), device)
        voters.append(generate_candidates(tokenizer, model, [source], device)[0])
        del model, tokenizer

    scorer = folder / "scorer"
    embedder = Embedder(str(scorer) if scorer.is_dir() else SCORER_MODEL, device=device)
    return [vote(voters, embedder)]


def predict_eligibility(article: Article, folder: Path = MODELS_DIR / "eligibility",
                        device: str | None = None, *,
                        evidence: dict[str, list[int]] | None = None) -> tuple[list[str], list[str]]:
    """Generate the two lists expected by the shared prediction schema."""
    import torch
    from arch_a.eligibility.inference import extract
    from arch_a.eligibility.models.sections import section_targets

    text, ids, _ = extract(article, folder, device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if evidence is not None:
        evidence["eligibility_criteria"] = ids
    inclusion, exclusion = section_targets(text)
    return inclusion.splitlines(), exclusion.splitlines()


def predict(nxml_path: str | Path, models_dir: str | Path = MODELS_DIR,
            device: str | None = None) -> Prediction:
    article = parse_nxml(nxml_path)
    root = Path(models_dir).resolve()
    conditions = root / "conditions"
    missing = [name for name in VOTERS if not (conditions / name / "config.json").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing checkpoints under {conditions}: {', '.join(missing)}. "
                                "See arch_a/README.md")

    # Also accept the existing train_final.py export when no separated tasks are present.
    separated = any((root / task).is_dir() for task in ("age", "study_type"))
    pipeline = Pipeline(folder=root if separated else root / "official", device=device)
    result = pipeline.predict_article(article)
    device = pipeline.device
    del pipeline
    result.sex = predict_sex(article)
    result.conditions = predict_conditions(article, conditions, device)
    result.inclusion, result.exclusion = predict_eligibility(
        article, root / "eligibility", device, evidence=result.evidence,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nxml_path", type=Path)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Defaults to CUDA when available")
    args = parser.parse_args()
    logging.disable_progress_bar()
    try:
        prediction = predict(args.nxml_path, args.models_dir, args.device)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(prediction.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
