"""Build CohortX Qwen SFT dataset and outputs a jsonl ready to use for fine tuning.

Reads the Train worksheet from each workbook (if present) and matches each PMCID only to
its corresponding parsed-article JSONL file. It creates a fresh, reproducible
stratified 5-fold split over the combined labelled set and writes the fold ID
into every SFT record.

Run from the repository root:
    python arch_b/prepare_sft_data.py \
        --task1-xlsx data/Task_1.xlsx \
        --task1-articles data/articles.jsonl \
        --task2-xlsx data/Task_2.xlsx \
        --task2-articles data/articles2.jsonl \
        --output arch_b/data/sft_train.jsonl \
        --folds-output data/folds_combined.json

Optional exact Qwen chat-template token audit:
    add --tokenize --context-limit 24576

The script never edits either workbook or silently changes the gold labels.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.model_selection import StratifiedKFold  # noqa: E402
from shared.postprocess import (  # noqa: E402
    NOT_SPECIFIED,
    normalize_age,
    normalize_sex,
    normalize_study_type,
)

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_CONTEXT_LIMIT = 24576
N_FOLDS = 5
SEED = 42

SYSTEM_PROMPT = """You are a biomedical research information extraction assistant.

Extract the six CohortX fields from the supplied complete research article.

Use only information supported by the article.
Do not infer missing facts.

Return exactly one valid JSON object and no Markdown.

The JSON must contain exactly these six keys:

- conditions: array of medical condition names.
- study_type: INTERVENTIONAL, OBSERVATIONAL, or Not Specified.
- sex: ALL, MALE, FEMALE, or Not Specified.
- minimum_age: age with unit, such as "18 Years", or Not Specified.
- maximum_age: age with unit, such as "75 Years", or Not Specified.
- eligibility_criteria: inclusion and exclusion criteria as one text string, preserving both categories. Use Not Specified if unavailable.

Use valid JSON with double quotes.
Do not add extra keys.
"""

USER_PREFIX = "Extract the six CohortX fields from this complete article.\n\n<ARTICLE>\n"
USER_SUFFIX = "\n</ARTICLE>"
TARGET_FIELDS = [
    "conditions", "study_type", "sex", "minimum_age", "maximum_age",
    "eligibility_criteria",
]
REQUIRED_WORKBOOK_COLUMNS = [
    "pmcids", "conditions", "study_type", "sex", "minimum_age",
    "maximum_age", "eligibility_criteria",
]


def read_jsonl(path: Path):
    """Yield JSONL records with an actionable line-number error."""
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} at line {line_no}: {exc}") from exc


def normalize_pmcid(value: Any) -> str:
    if value is None:
        return ""
    pmcid = str(value).strip()
    if pmcid.endswith(".0"):
        pmcid = pmcid[:-2]
    return pmcid


def load_train_workbook(path: Path, dataset_name: str) -> list[dict[str, Any]]:
    """Read only the Train worksheet; Task_1 Test rows are never added to SFT."""
    import pandas as pd

    try:
        df = pd.read_excel(path, sheet_name="Train", dtype=str).fillna("")
    except Exception as exc:
        raise RuntimeError(f"Could not read the Train worksheet from {path}: {exc}") from exc

    missing_columns = [c for c in REQUIRED_WORKBOOK_COLUMNS if c not in df.columns]
    if missing_columns:
        raise ValueError(
            f"{dataset_name} workbook {path} is missing required Train columns: "
            f"{missing_columns}. Found: {list(df.columns)}"
        )

    df["pmcids"] = df["pmcids"].map(normalize_pmcid)
    blank_rows = df.index[df["pmcids"] == ""].tolist()
    if blank_rows:
        raise ValueError(f"{dataset_name} has blank Train PMCIDs at data rows: {blank_rows[:20]}")

    duplicate_mask = df["pmcids"].duplicated(keep=False)
    if duplicate_mask.any():
        duplicates = sorted(df.loc[duplicate_mask, "pmcids"].unique().tolist())
        raise ValueError(f"{dataset_name} has duplicate Train PMCIDs: {duplicates[:30]}")

    rows = df.to_dict(orient="records")
    for row in rows:
        row["source_dataset"] = dataset_name
    return rows


def load_article_map(path: Path, dataset_name: str) -> dict[str, dict[str, Any]]:
    """Load and validate one JSONL file, keyed by its own PMCID field."""
    article_by_id: dict[str, dict[str, Any]] = {}
    for line_no, article in enumerate(read_jsonl(path), start=1):
        pmcid = normalize_pmcid(article.get("pmcid"))
        if not pmcid:
            raise ValueError(f"{dataset_name} article file {path} contains a record without PMCID")
        if pmcid in article_by_id:
            raise ValueError(f"{dataset_name} article file {path} contains duplicate PMCID {pmcid}")
        article_by_id[pmcid] = article
    return article_by_id


def article_to_text(article: dict[str, Any]) -> str:
    """Render title, keywords, abstract and body in source order."""
    parts: list[str] = []

    title = str(article.get("title") or "").strip()
    if title:
        parts.append(f"# Title\n{title}")

    keywords = [str(x).strip() for x in article.get("keywords", []) if str(x).strip()]
    if keywords:
        parts.append(f"\n# Keywords\n{', '.join(keywords)}")

    for section_group, heading in (
        (article.get("abstract", []), "Abstract"),
        (article.get("body", []), "Article Body"),
    ):
        if not section_group:
            continue
        parts.append(f"\n# {heading}")
        for section in section_group:
            path = section.get("heading_path") or []
            section_heading = " > ".join(str(x) for x in path if str(x).strip())
            if not section_heading:
                section_heading = str(section.get("heading") or "Unlabelled section")
            section_type = str(section.get("section_type") or "other")
            parts.append(f"\n## {section_heading} [section_type={section_type}]")
            for paragraph in section.get("paragraphs", []):
                paragraph = str(paragraph or "").strip()
                if paragraph:
                    parts.append(paragraph)

    return "\n\n".join(parts).strip()


def parse_conditions(raw: Any, pmcid: str) -> list[str]:
    if isinstance(raw, list):
        values = raw
    elif raw is None or not str(raw).strip():
        values = [NOT_SPECIFIED]
    else:
        try:
            values = ast.literal_eval(str(raw))
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f"Could not parse conditions for PMCID {pmcid}: {raw!r}") from exc
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"Conditions for PMCID {pmcid} are not a list: {values!r}")
    cleaned = [str(x).strip() for x in values if str(x).strip()]
    return cleaned or [NOT_SPECIFIED]


def normalize_gold(row: dict[str, Any], pmcid: str) -> dict[str, Any]:
    """Apply the same field normalization as the previous SFT builder."""
    eligibility = row.get("eligibility_criteria")
    eligibility = str(eligibility).strip() if eligibility is not None else ""
    if not eligibility:
        eligibility = NOT_SPECIFIED

    target = {
        "conditions": parse_conditions(row.get("conditions"), pmcid),
        "study_type": normalize_study_type(row.get("study_type")),
        "sex": normalize_sex(row.get("sex")),
        "minimum_age": normalize_age(row.get("minimum_age")),
        "maximum_age": normalize_age(row.get("maximum_age")),
        "eligibility_criteria": eligibility,
    }
    if list(target) != TARGET_FIELDS:
        raise AssertionError("Gold target schema changed unexpectedly")
    return target


def make_combined_folds(
    rows: list[dict[str, Any]], n_folds: int = N_FOLDS, seed: int = SEED
) -> dict[str, int]:
    """Create one deterministic stratified split over both Train worksheets."""
    if len(rows) < n_folds:
        raise ValueError(f"Only {len(rows)} labelled rows are available for {n_folds} folds")

    strata = [normalize_study_type(row.get("study_type")) for row in rows]
    class_counts = Counter(strata)
    too_small = {label: count for label, count in class_counts.items() if count < n_folds}
    if too_small:
        raise ValueError(
            f"Cannot make {n_folds} stratified folds because these study_type classes "
            f"have fewer than {n_folds} examples: {too_small}"
        )

    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds: dict[str, int] = {}
    for fold, (_, validation_indices) in enumerate(splitter.split(list(range(len(rows))), strata)):
        for index in validation_indices:
            pmcid = rows[index]["pmcids"]
            folds[pmcid] = fold

    if len(folds) != len(rows):
        raise AssertionError("Fold generation did not assign exactly one fold to every PMCID")
    return folds


def build_records(
    task1_xlsx: Path,
    task1_articles: Path,
    task2_xlsx: Path,
    task2_articles: Path,
    output_path: Path,
    folds_output_path: Path,
    tokenize: bool,
    context_limit: int,
    model_name: str,
    min_words: int,
    max_words: int,
    n_folds: int,
    seed: int,
) -> dict[str, Any]:
    # Load labels and article maps as paired sources. Do not cross-match records
    # between datasets, even if a PMCID happens to be present in both sources.
    task1_rows = load_train_workbook(task1_xlsx, "Task_1")
    task2_rows = load_train_workbook(task2_xlsx, "Task_2")

    task1_ids = {row["pmcids"] for row in task1_rows}
    task2_ids = {row["pmcids"] for row in task2_rows}
    overlap_labels = sorted(task1_ids & task2_ids)
    if overlap_labels:
        raise ValueError(f"Task_1 and Task_2 Train worksheets overlap in PMCIDs: {overlap_labels[:30]}")

    task1_article_map = load_article_map(task1_articles, "Task_1")
    task2_article_map = load_article_map(task2_articles, "Task_2")
    overlap_articles = sorted(set(task1_article_map) & set(task2_article_map))
    if overlap_articles:
        raise ValueError(f"Task_1 and Task_2 article JSONL files overlap in PMCIDs: {overlap_articles[:30]}")

    missing_task1 = sorted(task1_ids - set(task1_article_map))
    missing_task2 = sorted(task2_ids - set(task2_article_map))
    if missing_task1 or missing_task2:
        raise ValueError(
            "Some labelled PMCIDs have no article in their matching JSONL file. "
            f"Task_1 missing={missing_task1[:30]}; Task_2 missing={missing_task2[:30]}"
        )

    # Article files can contain extra records (for example Task_1 includes the
    # original Test articles). Extras are counted in the manifest but never used.
    task1_extra_articles = sorted(set(task1_article_map) - task1_ids)
    task2_extra_articles = sorted(set(task2_article_map) - task2_ids)

    combined_rows = task1_rows + task2_rows
    # Stable row order makes the seeded fold assignment reproducible even if
    # worksheet rows are later re-ordered.
    combined_rows.sort(key=lambda row: row["pmcids"])
    all_ids = [row["pmcids"] for row in combined_rows]
    if len(all_ids) != len(set(all_ids)):
        raise AssertionError("Duplicate PMCID found after combining the Train worksheets")

    folds = make_combined_folds(combined_rows, n_folds=n_folds, seed=seed)
    for row in combined_rows:
        row["fold"] = folds[row["pmcids"]]

    article_maps = {
        "Task_1": task1_article_map,
        "Task_2": task2_article_map,
    }

    tokenizer = None
    if tokenize:
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("--tokenize requires transformers") from exc
        tokenizer = AutoTokenizer.from_pretrained(model_name)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    folds_output_path.parent.mkdir(parents=True, exist_ok=True)
    exclusion_path = output_path.with_name("sft_exclusions.csv")
    audit_path = output_path.with_name("sft_token_audit.csv")
    manifest_path = output_path.with_name("sft_manifest.json")

    records: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    token_audit: list[dict[str, Any]] = []
    prompt_lengths: list[int] = []
    full_lengths: list[int] = []
    word_counts: list[int] = []

    for row in combined_rows:
        pmcid = row["pmcids"]
        dataset_name = row["source_dataset"]
        article = article_maps[dataset_name][pmcid]
        article_text = article_to_text(article)
        word_count = len(article_text.split())
        fold = folds[pmcid]

        source_pmcid = normalize_pmcid(article.get("source_pmcid"))
        if source_pmcid and source_pmcid != pmcid:
            raise ValueError(
                f"Article identity mismatch for {pmcid}: source_pmcid={source_pmcid} "
                f"(source dataset: {dataset_name})"
            )

        reason = ""
        if not article_text.strip():
            reason = "empty_article_text"
        elif word_count < min_words:
            reason = f"below_min_words:{word_count}<{min_words}"
        elif word_count > max_words:
            reason = f"above_max_words:{word_count}>{max_words}"

        if reason:
            exclusions.append({
                "pmcid": pmcid,
                "source_dataset": dataset_name,
                "fold": fold,
                "title": article.get("title", ""),
                "word_count": word_count,
                "reason": reason,
            })
            continue

        target = normalize_gold(row, pmcid)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PREFIX + article_text + USER_SUFFIX},
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
        ]

        record = {
            "pmcid": pmcid,
            "fold": fold,
            "source_dataset": dataset_name,
            "article_word_count": word_count,
            "quality_flag": "ok",
            "source_pmcid": source_pmcid or None,
            "parser_warnings": article.get("parser_warnings", []),
            "messages": messages,
        }

        if tokenizer is not None:
            prompt_ids = tokenizer.apply_chat_template(
                messages[:2], tokenize=True, add_generation_prompt=True
            )
            full_ids = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=False
            )
            prompt_tokens = len(prompt_ids)
            full_tokens = len(full_ids)
            prompt_lengths.append(prompt_tokens)
            full_lengths.append(full_tokens)
            token_audit.append({
                "pmcid": pmcid,
                "source_dataset": dataset_name,
                "fold": fold,
                "article_words": word_count,
                "prompt_tokens": prompt_tokens,
                "full_sequence_tokens": full_tokens,
                "within_context_limit": full_tokens <= context_limit,
            })
            record["prompt_tokens"] = prompt_tokens
            record["full_sequence_tokens"] = full_tokens

        records.append(record)
        word_counts.append(word_count)

    # Every SFT example retains its fold assignment. The exclusions CSV records
    # any items filtered by the same 100-20,000-word rule as the former builder.
    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    folds_output_path.write_text(
        json.dumps(dict(sorted(folds.items(), key=lambda item: item[0])), indent=2),
        encoding="utf-8",
    )

    with exclusion_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["pmcid", "source_dataset", "fold", "title", "word_count", "reason"],
        )
        writer.writeheader()
        writer.writerows(exclusions)

    if tokenize:
        with audit_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "pmcid", "source_dataset", "fold", "article_words", "prompt_tokens",
                    "full_sequence_tokens", "within_context_limit",
                ],
            )
            writer.writeheader()
            writer.writerows(token_audit)

    fold_counts_original = Counter(folds.values())
    fold_counts_written = Counter(record["fold"] for record in records)
    study_type_by_id = {
        row["pmcids"]: normalize_study_type(row.get("study_type"))
        for row in combined_rows
    }
    fold_class_counts: dict[str, dict[str, int]] = {}
    for fold in range(n_folds):
        counts = Counter(
            study_type_by_id[pmcid]
            for pmcid, assigned_fold in folds.items()
            if assigned_fold == fold
        )
        fold_class_counts[str(fold)] = dict(sorted(counts.items()))

    per_dataset = {}
    for dataset_name, source_ids, article_map in (
        ("Task_1", task1_ids, task1_article_map),
        ("Task_2", task2_ids, task2_article_map),
    ):
        per_dataset[dataset_name] = {
            "labelled_train_rows": len(source_ids),
            "parsed_articles": len(article_map),
            "extra_parsed_articles_not_in_train": len(article_map) - len(source_ids),
            "extra_article_pmids_sample": (task1_extra_articles[:20] if dataset_name == "Task_1" else task2_extra_articles[:20]),
            "sft_records_written": sum(1 for r in records if r["source_dataset"] == dataset_name),
            "records_excluded_by_word_filter": sum(1 for r in exclusions if r["source_dataset"] == dataset_name),
        }

    sorted_words = sorted(word_counts)
    manifest = {
        "model_name": model_name,
        "source_workbooks": {
            "Task_1": str(task1_xlsx),
            "Task_2": str(task2_xlsx),
        },
        "source_article_jsonl": {
            "Task_1": str(task1_articles),
            "Task_2": str(task2_articles),
        },
        "records_in_combined_train_workbooks": len(combined_rows),
        "records_written": len(records),
        "records_excluded": len(exclusions),
        "per_dataset": per_dataset,
        "n_folds": n_folds,
        "fold_seed": seed,
        "fold_stratification_field": "normalized study_type",
        "fold_counts_original": {str(k): int(v) for k, v in sorted(fold_counts_original.items())},
        "fold_counts_written": {str(k): int(v) for k, v in sorted(fold_counts_written.items())},
        "fold_study_type_counts": fold_class_counts,
        "min_article_words": min_words,
        "max_article_words": max_words,
        "article_word_count": {
            "min": min(sorted_words) if sorted_words else None,
            "median": statistics.median(sorted_words) if sorted_words else None,
            "p95": sorted_words[int(0.95 * (len(sorted_words) - 1))] if sorted_words else None,
            "max": max(sorted_words) if sorted_words else None,
        },
        "context_limit_tokens": context_limit,
        "tokenizer_audit_performed": tokenize,
        "prompt_tokens_max": max(prompt_lengths) if prompt_lengths else None,
        "full_sequence_tokens_max": max(full_lengths) if full_lengths else None,
        "combined_folds_file": str(folds_output_path),
        "exclusions_file": str(exclusion_path),
        "token_audit_file": str(audit_path) if tokenize else None,
        "excluded_records": exclusions,
        "normalization_notes": {
            "conditions": "parsed as a Python list, then serialized as a JSON array",
            "study_type": "mapped to INTERVENTIONAL/OBSERVATIONAL/Not Specified",
            "sex": "mapped to ALL/MALE/FEMALE/Not Specified",
            "ages": "unit-preserving normalization; raw values remain in workbook",
            "eligibility_criteria": "preserved from workbook without semantic rewriting",
        },
    }

    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    too_long = [row for row in token_audit if not row["within_context_limit"]]
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"\nWrote: {output_path}")
    print(f"Wrote: {folds_output_path}")
    print(f"Wrote: {manifest_path}")
    print(f"Wrote: {exclusion_path}")
    if tokenize:
        print(f"Wrote: {audit_path}")
    if too_long:
        raise ValueError(
            f"{len(too_long)} full prompt+answer sequences exceed context_limit={context_limit}. "
            f"See {audit_path}. Do not train with silent truncation."
        )

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task1-xlsx", type=Path, default=ROOT / "data" / "Task_1.xlsx")
    parser.add_argument("--task1-articles", type=Path, default=ROOT / "data" / "articles.jsonl")
    parser.add_argument("--task2-xlsx", type=Path, default=ROOT / "data" / "Task_2.xlsx")
    parser.add_argument("--task2-articles", type=Path, default=ROOT / "data" / "articles2.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "arch_b" / "data" / "sft_train.jsonl")
    parser.add_argument("--folds-output", type=Path, default=ROOT / "data" / "folds_combined.json")
    parser.add_argument("--tokenize", action="store_true", help="count actual Qwen chat-template tokens")
    parser.add_argument("--context-limit", type=int, default=DEFAULT_CONTEXT_LIMIT)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--min-words", type=int, default=100)
    parser.add_argument("--max-words", type=int, default=20000)
    parser.add_argument("--n-folds", type=int, default=N_FOLDS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    for path in (
        args.task1_xlsx, args.task1_articles, args.task2_xlsx, args.task2_articles,
    ):
        if not path.exists():
            parser.error(f"Input file does not exist: {path}")
    if args.min_words < 0 or args.max_words <= args.min_words:
        parser.error("Require 0 <= --min-words < --max-words")
    if args.n_folds < 2:
        parser.error("--n-folds must be at least 2")
    if args.context_limit <= 0:
        parser.error("--context-limit must be positive")

    build_records(
        args.task1_xlsx, args.task1_articles,
        args.task2_xlsx, args.task2_articles,
        args.output, args.folds_output,
        args.tokenize, args.context_limit, args.model_name,
        args.min_words, args.max_words, args.n_folds, args.seed,
    )


if __name__ == "__main__":
    main()
