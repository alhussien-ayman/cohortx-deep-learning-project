#!/usr/bin/env python3
"""Lightweight diagnostic evaluator for CohortX Architecture B.

No Transformers, BioBERT, spaCy, NLTK, SciPy, or GPU required.

Metrics (simple diagnostic, NOT the official competition scorer):
- conditions: word-token precision/recall/F1 over condition names
- study_type: normalized exact match (0 or 1)
- sex: normalized exact match (0 or 1)
- minimum_age / maximum_age: numeric-set overlap, as in the project proposal
- eligibility_criteria: word-token precision/recall/F1 over the combined text
- overall: arithmetic mean of the six field scores

The workbook is read using Python's standard library, so no Excel package is needed.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

NS_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
NS_REL_DOC = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
NS_REL_PKG = "http://schemas.openxmlformats.org/package/2006/relationships"


def canonical_pmcid(value: Any) -> str:
    """Normalize Excel numeric/scientific PMCID values to integer strings."""
    if value is None:
        return ""
    text = str(value).strip().replace(",", "")
    text = re.sub(r"^(?:PMC|pmc)", "", text)
    if not text:
        return ""
    try:
        # Handles values such as 1.2300555E7 and 12300555.0.
        number = float(text)
        if math.isfinite(number) and number.is_integer():
            return str(int(number))
    except (ValueError, OverflowError):
        pass
    return text


def _column_name(cell_ref: str) -> str:
    match = re.match(r"([A-Z]+)", cell_ref)
    return match.group(1) if match else ""


def read_xlsx_sheet(path: Path, sheet_name: str) -> list[dict[str, str]]:
    """Read a simple XLSX worksheet using only zipfile and ElementTree."""
    with zipfile.ZipFile(path) as book:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in book.namelist():
            root = ET.fromstring(book.read("xl/sharedStrings.xml"))
            for item in root.findall(f"{{{NS_MAIN}}}si"):
                shared_strings.append("".join(
                    node.text or "" for node in item.iter(f"{{{NS_MAIN}}}t")
                ))

        workbook = ET.fromstring(book.read("xl/workbook.xml"))
        rels_root = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        rels = {
            rel.attrib["Id"]: rel.attrib["Target"]
            for rel in rels_root.findall(f"{{{NS_REL_PKG}}}Relationship")
        }

        target = None
        sheets_node = workbook.find(f"{{{NS_MAIN}}}sheets")
        for sheet in (list(sheets_node) if sheets_node is not None else []):
            if sheet.attrib.get("name") == sheet_name:
                rel_id = sheet.attrib[f"{{{NS_REL_DOC}}}id"]
                target = rels[rel_id]
                break
        if target is None:
            available = [s.attrib.get("name", "") for s in list(sheets_node or [])]
            raise ValueError(f"Sheet {sheet_name!r} not found. Available: {available}")

        target = target.lstrip("/")
        if not target.startswith("xl/"):
            target = "xl/" + target
        sheet_root = ET.fromstring(book.read(target))

        raw_rows: list[dict[str, str]] = []
        sheet_data = sheet_root.find(f"{{{NS_MAIN}}}sheetData")
        for row_node in (list(sheet_data) if sheet_data is not None else []):
            values: dict[str, str] = {}
            for cell in row_node.findall(f"{{{NS_MAIN}}}c"):
                col = _column_name(cell.attrib.get("r", ""))
                cell_type = cell.attrib.get("t")
                value_node = cell.find(f"{{{NS_MAIN}}}v")
                if cell_type == "inlineStr":
                    value = "".join(
                        node.text or "" for node in cell.iter(f"{{{NS_MAIN}}}t")
                    )
                elif value_node is None:
                    value = ""
                else:
                    value = value_node.text or ""
                    if cell_type == "s" and value:
                        value = shared_strings[int(value)]
                values[col] = value
            raw_rows.append(values)

    if not raw_rows:
        return []
    headers = {col: name.strip() for col, name in raw_rows[0].items() if name.strip()}
    rows: list[dict[str, str]] = []
    for raw in raw_rows[1:]:
        row = {name: raw.get(col, "") for col, name in headers.items()}
        if any(str(v).strip() for v in row.values()):
            rows.append(row)
    return rows


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
    return records


def parse_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        items = value
    else:
        text = str(value).strip()
        if not text or text.lower() in {"not specified", "none", "nan"}:
            return []
        items = None
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(text)
                if isinstance(parsed, list):
                    items = parsed
                    break
            except Exception:
                continue
        if items is None:
            items = [text]
    result = []
    for item in items:
        text = str(item).strip()
        if text and text.lower() not in {"not specified", "none", "nan"}:
            result.append(text)
    return result


def normalized_category(value: Any) -> str:
    text = re.sub(r"\s+", " ", str(value or "").strip()).upper()
    aliases = {
        "ALL SEXES": "ALL",
        "BOTH": "ALL",
        "BOTH SEXES": "ALL",
        "MALE AND FEMALE": "ALL",
        "MEN AND WOMEN": "ALL",
        "NOT SPECIFIED": "NOT SPECIFIED",
        "NOT REPORTED": "NOT SPECIFIED",
        "UNKNOWN": "NOT SPECIFIED",
        "": "NOT SPECIFIED",
    }
    return aliases.get(text, text)


def numeric_set(value: Any) -> set[str]:
    text = str(value or "").lower().replace(",", "")
    found = re.findall(r"\d+(?:\.\d+)?", text)
    # Normalize values like 18.0 and 18 to the same representation.
    normalized = set()
    for item in found:
        try:
            number = float(item)
            normalized.add(str(int(number)) if number.is_integer() else str(number))
        except ValueError:
            normalized.add(item)
    return normalized


def numeric_overlap_score(pred: Any, gold: Any) -> float:
    pred_nums = numeric_set(pred)
    gold_nums = numeric_set(gold)
    if not pred_nums and not gold_nums:
        return 1.0
    if not pred_nums or not gold_nums:
        return 0.0
    return len(pred_nums & gold_nums) / max(len(pred_nums), len(gold_nums))


def word_tokens(value: Any, *, eligibility: bool = False) -> list[str]:
    text = str(value or "").lower()
    if eligibility:
        text = re.sub(r"inclusion\s+criteria\s*:?", " ", text)
        text = re.sub(r"exclusion\s+criteria\s*:?", " ", text)
        text = re.sub(r"\bnot\s+specified\b", " ", text)
    return re.findall(r"[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?", text)


def token_prf1(pred_tokens: list[str], gold_tokens: list[str]) -> tuple[float, float, float]:
    pred_counts = Counter(pred_tokens)
    gold_counts = Counter(gold_tokens)
    if not pred_counts and not gold_counts:
        return 1.0, 1.0, 1.0
    if not pred_counts or not gold_counts:
        return 0.0, 0.0, 0.0
    overlap = sum((pred_counts & gold_counts).values())
    precision = overlap / sum(pred_counts.values())
    recall = overlap / sum(gold_counts.values())
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def field_value(record: dict[str, Any], field: str) -> Any:
    """Prefer submission_row because it is what would actually be submitted."""
    row = record.get("submission_row") or {}
    if field in row:
        return row[field]
    prediction = record.get("prediction") or {}
    return prediction.get(field, "")


def evaluate_one(pred_record: dict[str, Any], gold: dict[str, str]) -> dict[str, Any]:
    pmcid = canonical_pmcid(pred_record.get("pmcid") or (pred_record.get("submission_row") or {}).get("pmcids"))

    pred_conditions = parse_list(field_value(pred_record, "conditions"))
    gold_conditions = parse_list(gold.get("conditions", ""))
    cond_p, cond_r, cond_f1 = token_prf1(
        word_tokens(" ".join(pred_conditions)),
        word_tokens(" ".join(gold_conditions)),
    )

    pred_study = normalized_category(field_value(pred_record, "study_type"))
    gold_study = normalized_category(gold.get("study_type", ""))
    study_score = float(pred_study == gold_study)

    pred_sex = normalized_category(field_value(pred_record, "sex"))
    gold_sex = normalized_category(gold.get("sex", ""))
    sex_score = float(pred_sex == gold_sex)

    min_age_score = numeric_overlap_score(field_value(pred_record, "minimum_age"), gold.get("minimum_age", ""))
    max_age_score = numeric_overlap_score(field_value(pred_record, "maximum_age"), gold.get("maximum_age", ""))

    pred_elig = field_value(pred_record, "eligibility_criteria")
    gold_elig = gold.get("eligibility_criteria", "")
    elig_p, elig_r, elig_f1 = token_prf1(
        word_tokens(pred_elig, eligibility=True),
        word_tokens(gold_elig, eligibility=True),
    )

    field_scores = [cond_f1, study_score, sex_score, min_age_score, max_age_score, elig_f1]
    return {
        "pmcid": pmcid,
        "conditions_precision": cond_p,
        "conditions_recall": cond_r,
        "conditions_f1": cond_f1,
        "study_type_exact": study_score,
        "sex_exact": sex_score,
        "minimum_age_overlap": min_age_score,
        "maximum_age_overlap": max_age_score,
        "eligibility_precision": elig_p,
        "eligibility_recall": elig_r,
        "eligibility_f1": elig_f1,
        "simple_six_field_mean": sum(field_scores) / len(field_scores),
        "predicted_study_type": pred_study,
        "gold_study_type": gold_study,
        "predicted_sex": pred_sex,
        "gold_sex": gold_sex,
        "predicted_minimum_age": str(field_value(pred_record, "minimum_age") or ""),
        "gold_minimum_age": str(gold.get("minimum_age", "") or ""),
        "predicted_maximum_age": str(field_value(pred_record, "maximum_age") or ""),
        "gold_maximum_age": str(gold.get("maximum_age", "") or ""),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Simple, dependency-light CohortX evaluator")
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--gold-xlsx", required=True, type=Path)
    parser.add_argument("--split", default="Train", help="Workbook sheet name (default: Train)")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    if not args.predictions.exists():
        parser.error(f"Predictions file not found: {args.predictions}")
    if not args.gold_xlsx.exists():
        parser.error(f"Gold workbook not found: {args.gold_xlsx}")

    pred_records = load_jsonl(args.predictions)
    gold_rows = read_xlsx_sheet(args.gold_xlsx, args.split)
    gold_by_id = {canonical_pmcid(row.get("pmcids")): row for row in gold_rows}

    matched: list[dict[str, Any]] = []
    missing_gold: list[str] = []
    for record in pred_records:
        pmcid = canonical_pmcid(record.get("pmcid") or (record.get("submission_row") or {}).get("pmcids"))
        gold = gold_by_id.get(pmcid)
        if gold is None:
            missing_gold.append(pmcid)
            continue
        matched.append(evaluate_one(record, gold))

    if not matched:
        raise SystemExit("No prediction PMCID matched a gold row. Check --split and the input files.")

    fields = [
        "conditions_f1", "study_type_exact", "sex_exact",
        "minimum_age_overlap", "maximum_age_overlap", "eligibility_f1",
        "simple_six_field_mean",
    ]
    summary = {
        "metric_name": "Simple diagnostic score (not official CohortX score)",
        "split": args.split,
        "prediction_records": len(pred_records),
        "matched_articles": len(matched),
        "unmatched_prediction_pmcids": missing_gold,
        "coverage_of_predictions": len(matched) / len(pred_records) if pred_records else 0.0,
        "field_means": {
            field: sum(float(row[field]) for row in matched) / len(matched)
            for field in fields
        },
        "simple_six_field_mean": sum(row["simple_six_field_mean"] for row in matched) / len(matched),
        "note": (
            "Conditions and eligibility use word-token F1; study type and sex use exact match; "
            "ages use the proposal's numeric-set overlap. This is a lightweight diagnostic, "
            "not the official competition scorer."
        ),
    }

    output_dir = args.output_dir or (args.predictions.parent / "simple_evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)
    per_article_path = output_dir / "per_article_scores.csv"
    with per_article_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(matched[0].keys()))
        writer.writeheader()
        writer.writerows(matched)
    summary_path = output_dir / "evaluation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nSIMPLE ARCHITECTURE B EVALUATION")
    print("-" * 48)
    print(f"Matched articles: {len(matched)} / {len(pred_records)} predictions")
    print("\nField averages:")
    labels = {
        "conditions_f1": "Conditions token F1",
        "study_type_exact": "Study type exact match",
        "sex_exact": "Sex exact match",
        "minimum_age_overlap": "Minimum age overlap",
        "maximum_age_overlap": "Maximum age overlap",
        "eligibility_f1": "Eligibility token F1",
    }
    for key, label in labels.items():
        print(f"  {label:28s} {summary['field_means'][key] * 100:6.1f}%")
    print("-" * 48)
    print(f"  {'SIX-FIELD SIMPLE MEAN':28s} {summary['simple_six_field_mean'] * 100:6.1f}%")
    print("\nThis is a simple diagnostic score, NOT the official competition score.")
    print(f"Per-article results: {per_article_path}")
    print(f"Summary:             {summary_path}")
    if missing_gold:
        print(f"Unmatched PMCID(s): {', '.join(missing_gold)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
