"""Glue between the web page and the repository code. No model logic is re-implemented here.

Parsing uses shared/, Architecture A uses arch_a/, Architecture B runs arch_b/infer_article.py.
"""
from __future__ import annotations

import gc
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(os.environ.get("COHORTX_REPO", Path(__file__).resolve().parents[1])).resolve()
if not (REPO / "shared" / "parse.py").is_file():
    raise SystemExit(f"CohortX code not found in {REPO}. Put this folder inside the repository "
                     "or set COHORTX_REPO to the repository path.")
sys.path.insert(0, str(REPO))

from shared.parse import parse_nxml  # noqa: E402
from shared.postprocess import (NOT_SPECIFIED, fix_age_order, normalize_age,  # noqa: E402
                                normalize_sex, normalize_study_type)
from shared.schema import Article  # noqa: E402
from shared.segment import make_passages, split_sentences  # noqa: E402

ARCH_A_MODELS = Path(os.environ.get("COHORTX_ARCH_A_MODELS", REPO / "models" / "arch_a")).resolve()
ARCH_B_ADAPTER = Path(os.environ.get("COHORTX_ARCH_B_ADAPTER",
                                     REPO / "models" / "arch_b" / "best_model")).resolve()
# Arch B may live in its own virtual environment (Unsloth pins its own versions).
ARCH_B_PYTHON = os.environ.get("COHORTX_ARCH_B_PYTHON", sys.executable)
ARCH_B_TIMEOUT = int(os.environ.get("COHORTX_ARCH_B_TIMEOUT", "1800"))
SAVED_PREDICTIONS = REPO / "arch_b" / "outputs" / "prediciton_416.jsonl"  # file name as in the repo


# --------------------------------------------------------------------------- #
# What is available on this computer (for the page only)
# --------------------------------------------------------------------------- #
ARTICLES = REPO / "data" / "PMC_NXML_Archives"
VOTERS = ("scifive_epoch6", "scifive_epoch10", "flan_t5_epoch6", "flan_t5_epoch10")


def arch_b_installed() -> bool:
    return ARCH_B_ADAPTER.is_dir()


def installed_parts() -> list[tuple[str, str, bool]]:
    """(part, what will happen, ready). Checks files only, no model is loaded."""
    exported = (ARCH_A_MODELS / "official").is_dir()
    study = exported or (ARCH_A_MODELS / "study_type").is_dir()
    age = exported or (ARCH_A_MODELS / "age").is_dir()
    conditions = all((ARCH_A_MODELS / "conditions" / v / "config.json").is_file() for v in VOTERS)
    eligibility = ARCH_A_MODELS / "eligibility"
    run = (eligibility / "settings.json").is_file() or any(eligibility.glob("*/settings.json"))
    if run and importlib.util.find_spec("spacy") is None:
        criteria = ("Eligibility, Arch A", "Needs spacy", False)
    else:
        criteria = ("Eligibility, Arch A", "Ready" if run else "No model files", run)
    return [
        ("Conditions, Arch A", "Ready" if conditions else "No model files", conditions),
        ("Sex, Arch A", "Ready", True),
        ("Study type, Arch A", "Ready" if study and age else "No model files", study and age),
        ("Ages, Arch A", "Ready" if study and age else "Rules only", study and age),
        criteria,
        ("Arch B", "Ready" if arch_b_installed() else "Saved results only", arch_b_installed()),
    ]


def example_articles() -> dict[str, Path]:
    """Label -> NXML file, for three fold 0 articles. Only articles on this computer are listed."""
    examples = {"Cough": "12688615", "Lung cancer": "12000946", "Endometriosis": "12469443"}
    paths = {f"{name} (PMC{pmcid})": ARTICLES / f"PMC{pmcid}.nxml" for name, pmcid in examples.items()}
    return {name: path for name, path in paths.items() if path.is_file()}


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def parse(path: str | Path) -> dict:
    """NXML -> article, sentences and passages (the shared pipeline)."""
    article = parse_nxml(path)
    if not article.abstract and not article.body:
        raise ValueError("No abstract or body text found. Is this a PMC (JATS) NXML article?")
    sentences = split_sentences(article)
    passages = make_passages(article, sentences)
    return {"article": article.to_dict(), "n_sentences": len(sentences), "n_passages": len(passages)}


# --------------------------------------------------------------------------- #
# Architecture A
# --------------------------------------------------------------------------- #
def run_arch_a(article_dict: dict, progress=lambda fraction, message: None) -> dict:
    """Run every Arch A component that can run. A missing model leaves its field as None."""
    article = Article.from_dict(article_dict)
    sentences = split_sentences(article)
    passages = make_passages(article, sentences)
    fields = dict.fromkeys(["conditions", "study_type", "sex", "minimum_age", "maximum_age",
                            "eligibility_criteria"])
    notes: dict[str, str] = {}
    evidence: dict[str, list[int]] = {}

    progress(0.05, "Arch A: sex rules")
    try:
        from arch_a.sex.rules import predict_sex
        fields["sex"] = predict_sex(article)
        notes["sex"] = "Rules"
    except Exception as exc:
        notes["sex"] = f"Failed: {exc}"

    progress(0.15, "Arch A: study type and age models")
    pipeline = None
    try:
        from arch_a.pipeline import Pipeline
        separated = any((ARCH_A_MODELS / task).is_dir() for task in ("age", "study_type"))
        pipeline = Pipeline(folder=ARCH_A_MODELS if separated else ARCH_A_MODELS / "official")
        result = pipeline.predict_article(article)
        for name in ("study_type", "minimum_age", "maximum_age"):
            fields[name] = getattr(result, name)
            notes[name] = "Model" if name == "study_type" else "Rules and model"
        evidence.update(result.evidence)
    except Exception as exc:
        notes["study_type"] = f"Model not available: {exc}"
        try:
            from arch_a.age.rules import predict_ages
            minimum, maximum, found = predict_ages(article, sentences)
            for name, value in (("minimum_age", minimum), ("maximum_age", maximum)):
                fields[name] = value or NOT_SPECIFIED
                notes[name] = ("Rules only (model not available)" if name in found
                               else "Rule default, no limit found (model not available)")
                if name in found:
                    evidence[name] = [p.pid for p in passages if found[name] in p.sentence_ids]
        except Exception as rule_exc:
            notes["minimum_age"] = notes["maximum_age"] = f"Failed: {rule_exc}"
    finally:
        del pipeline
        _free_memory()

    progress(0.45, "Arch A: conditions (four generators, one at a time)")
    try:
        folder = ARCH_A_MODELS / "conditions"
        voters = ("scifive_epoch6", "scifive_epoch10", "flan_t5_epoch6", "flan_t5_epoch10")
        missing = [v for v in voters if not (folder / v / "config.json").is_file()]
        if missing:
            raise FileNotFoundError(f"missing checkpoints in {folder}: {', '.join(missing)}")
        import torch
        from arch_a.inference import predict_conditions
        device = "cuda" if torch.cuda.is_available() else "cpu"
        fields["conditions"] = predict_conditions(article, folder, device)
        notes["conditions"] = "Model vote"
    except Exception as exc:
        notes["conditions"] = f"Model not available: {exc}"
    finally:
        _free_memory()

    progress(0.8, "Arch A: retrieving passages and generating eligibility criteria")
    try:
        import torch
        from arch_a.eligibility.inference import extract
        device = "cuda" if torch.cuda.is_available() else "cpu"
        criteria, ids, model_name = extract(
            article, ARCH_A_MODELS / "eligibility", device, sentences=sentences, passages=passages,
        )
        fields["eligibility_criteria"] = criteria
        evidence["eligibility_criteria"] = ids
        notes["eligibility_criteria"] = f"{model_name} · Check generated criteria against the retrieved passages."
    except Exception as exc:
        notes["eligibility_criteria"] = f"Eligibility unavailable: {exc}"
    finally:
        _free_memory()

    used = {pid for pids in evidence.values() for pid in pids}
    texts = {p.pid: {"heading": " > ".join(p.heading_path), "text": p.text}
             for p in passages if p.pid in used}
    return {
        **_normalise(fields),
        "notes": notes,
        "evidence": {name: [texts[i] for i in pids if i in texts] for name, pids in evidence.items()},
    }


def _free_memory() -> None:
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
# Architecture B
# --------------------------------------------------------------------------- #
def run_arch_b(article_dict: dict) -> dict:
    """Call arch_b/infer_article.py in its own process, which also frees the GPU afterwards."""
    if not ARCH_B_ADAPTER.is_dir():
        raise FileNotFoundError(f"Arch B adapter not found at {ARCH_B_ADAPTER}. Copy the trained "
                                "best_model folder there or set COHORTX_ARCH_B_ADAPTER.")
    with tempfile.TemporaryDirectory() as tmp:
        source, target = Path(tmp) / "article.json", Path(tmp) / "prediction.json"
        source.write_text(json.dumps(article_dict, ensure_ascii=False), encoding="utf-8")
        command = [ARCH_B_PYTHON, str(REPO / "arch_b" / "infer_article.py"), "--input", str(source),
                   "--adapter", str(ARCH_B_ADAPTER), "--output", str(target)]
        try:
            done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", timeout=ARCH_B_TIMEOUT,
                                  env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"Arch B did not finish within {ARCH_B_TIMEOUT} seconds.") from None
        if not target.is_file():
            lines = (done.stderr or done.stdout).strip().splitlines()
            raise RuntimeError("Arch B failed: " + (lines[-1] if lines else f"exit code {done.returncode}"))
        result = json.loads(target.read_text(encoding="utf-8"))
    if result.get("status") != "ok":
        errors = result.get("attempt_errors") or [{}]
        raise RuntimeError(f"Arch B returned no valid output: {errors[-1].get('error', 'unknown error')}")
    return _arch_b_result(result["prediction"], "Model (run now)")


def saved_arch_b(pmcid: str) -> dict:
    """Stored fold 0 prediction. It was generated earlier, not by this session."""
    if SAVED_PREDICTIONS.is_file():
        with SAVED_PREDICTIONS.open(encoding="utf-8") as f:
            for line in f:
                record = json.loads(line) if line.strip() else {}
                if str(record.get("pmcid")) == pmcid and record.get("status") == "ok":
                    return _arch_b_result(record["prediction"], "Saved result (not run now)")
    raise LookupError(f"No saved result for PMCID {pmcid or '(unknown)'}. Saved results cover only the "
                      "fold 0 articles, and the file name must look like PMC1234567.nxml.")


def _arch_b_result(prediction: dict, note: str) -> dict:
    names = ["conditions", "study_type", "sex", "minimum_age", "maximum_age", "eligibility_criteria"]
    return {**_normalise({n: prediction.get(n) for n in names}),
            "notes": dict.fromkeys(names, note), "evidence": {}}


def _normalise(fields: dict) -> dict:
    """Same spelling for both architectures. None means the component did not run."""
    out = dict(fields)
    for name, function in (("study_type", normalize_study_type), ("sex", normalize_sex),
                           ("minimum_age", normalize_age), ("maximum_age", normalize_age)):
        if out.get(name) is not None:
            out[name] = function(out[name])
    if out.get("minimum_age") and out.get("maximum_age"):
        out["minimum_age"], out["maximum_age"] = fix_age_order(out["minimum_age"], out["maximum_age"])
    return out
