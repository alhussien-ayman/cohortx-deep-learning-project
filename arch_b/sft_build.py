"""Build the supervised fine-tuning dataset for Architecture B.

Every labelled training article that is NOT in the held-out validation fold
(default: fold 0) is turned into the exact inference input the pipeline gives
at prediction time:

    system   = SYSTEM_PROMPT from arch_b/baseline.py
    user     = build_user_prompt(article, top-20 retrieved passages)
    target   = the gold six-field JSON (same schema the parser expects)

The retrieval for a training article uses the fold-safe BM25 statistics of the
article's own fold (validation_fold=that fold), matching the inference-time
setup where validation statistics are excluded from the fold being predicted.

Run (from the repo root, GPU recommended for MedCPT encoding):
    python arch_b/sft_build.py            # -> data/sft_train.jsonl
    python arch_b/sft_build.py --folds 1 2 3 4
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arch_b.baseline import (  # noqa: E402
    SYSTEM_PROMPT,
    build_user_prompt,
    retrieve_top_passages,
)
from shared.data import load_articles, load_folds, load_passages  # noqa: E402
from shared.retrieve import Retriever  # noqa: E402

NOT_SPECIFIED = "Not Specified"
XLSX_PATH = ROOT / "data" / "Task_1.xlsx"
OUT_PATH = ROOT / "data" / "sft_train.jsonl"

_BULLET = re.compile(r"^\s*(?:[-*•·▪◦]|\(?\d{1,2}[.)]|\(?[a-z][.)])\s+")
_SECTION_RE = re.compile(r"(?i)(?<![A-Za-z])(inclusion|exclusion)\s+criter(?:ia|ion)\s*[\-:]?")


def split_eligibility_sections(value: str) -> tuple[str, str]:
    """Same split rule as scripts/official_scorer.py (kept local, no heavy import)."""
    text = str(value or "").replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    hits = list(_SECTION_RE.finditer(text))
    sections = {"inclusion": "", "exclusion": ""}
    for i, hit in enumerate(hits):
        name = hit.group(1).lower()
        end = hits[i + 1].start() if i + 1 < len(hits) else len(text)
        body = text[hit.end():end]
        sections[name] = (sections[name] + " " + body).strip()
    if not hits:
        sections["inclusion"] = text.strip()
    for name in sections:
        sections[name] = re.sub(r"\s+", " ", sections[name]).strip()
    return sections["inclusion"], sections["exclusion"]


def section_items(section_text: str) -> list[str]:
    """Split a section body into criterion strings (bullets/numbered lines)."""
    if not section_text:
        return []
    # line-level first (gold text is bullet/numbered), fall back to sentence-ish
    parts = [p.strip() for p in re.split(r"[\n\r]+", section_text) if p.strip()]
    items = []
    for part in parts:
        clean = _BULLET.sub("", part).strip()
        clean = re.sub(r"\s+", " ", clean)
        if clean:
            items.append(clean)
    return items


def parse_conditions(value) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple)):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except (ValueError, SyntaxError):
        pass
    return [x.strip() for x in text.split(",") if x.strip()]


def clean_age(value) -> str:
    text = str(value or "").strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return NOT_SPECIFIED
    return text


def gold_to_target(row: pd.Series) -> str:
    incl_text, excl_text = split_eligibility_sections(str(row.get("eligibility_criteria", "")))
    target = {
        "conditions": parse_conditions(row.get("conditions")),
        "study_type": str(row.get("study_type", "")).strip() or NOT_SPECIFIED,
        "sex": str(row.get("sex", "")).strip() or NOT_SPECIFIED,
        "minimum_age": clean_age(row.get("minimum_age")),
        "maximum_age": clean_age(row.get("maximum_age")),
        "eligibility_criteria": {
            "inclusion": section_items(incl_text),
            "exclusion": section_items(excl_text),
        },
    }
    return json.dumps(target, ensure_ascii=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3, 4],
                   help="Training folds to include (fold 0 is the validation fold).")
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--out", default=str(OUT_PATH))
    p.add_argument("--oversample-sex-factor", type=int, default=1,
                   help="Repeat each record whose target sex is MALE/FEMALE this many times "
                        "(class balancing for the collapsed sex predictions).")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_excel(XLSX_PATH, sheet_name="Train", dtype=str).fillna("")
    df["pmcids"] = df["pmcids"].str.replace(r"\.0$", "", regex=True).str.strip()
    labels = {str(r["pmcids"]): r for _, r in df.iterrows()}

    folds = load_folds()
    articles = load_articles()
    passages = load_passages()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with open(out_path, "w", encoding="utf-8") as fout:
        for fold in args.folds:
            pmcids = [p for p, f in folds.items() if int(f) == fold and str(p) in labels]
            print(f"fold {fold}: {len(pmcids)} articles", flush=True)
            retriever = Retriever.load(use_dense=True, device=args.device, validation_fold=fold)
            for i, pmcid in enumerate(pmcids, 1):
                article = articles[pmcid]
                retrieved = retrieve_top_passages(retriever, passages[pmcid], args.top_k)
                user_prompt = build_user_prompt(article, retrieved)
                record = {
                    "pmcid": pmcid,
                    "fold": fold,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    "target": gold_to_target(labels[pmcid]),
                }
                target_obj = json.loads(record["target"])
                copies = 1
                if (args.oversample_sex_factor > 1
                        and str(target_obj.get("sex", "")).upper() in ("MALE", "FEMALE")):
                    copies = args.oversample_sex_factor
                for _ in range(copies):
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += copies
                if i % 20 == 0:
                    print(f"  fold {fold}: {i}/{len(pmcids)}", flush=True)
            del retriever
    print(f"wrote {written} SFT examples to {out_path}", flush=True)


if __name__ == "__main__":
    main()
