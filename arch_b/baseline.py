"""Architecture B baseline for CohortX Task 1.

Pipeline
--------
1. Load the already-prepared article and passage JSONL files.
2. Retrieve candidate passages with the shared hybrid retriever
   (shared/retrieve.py: BM25 + MedCPT encoders fused with RRF; BM25 statistics
   of the held-out fold are excluded on validation runs).
3. Round-robin merge the per-field rankings into 20 unique passages
   (so one field cannot consume the whole budget).
4. Concatenate the selected passages, preserving headings and passage IDs.
5. Ask Qwen2.5-1.5B-Instruct for all six CohortX fields in one JSON response.
6. Save predictions, retrieval details, and a submission-format CSV.

Run it from the repository root, e.g.:
    python arch_b/baseline.py --split Train --fold 0 --limit 5
    python arch_b/baseline.py --split Test --limit 5
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import torch
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.data import load_articles, load_folds, load_labels, load_passages  # noqa: E402
from shared.postprocess import to_submission_row  # noqa: E402
from shared.retrieve import FIELD_QUERIES as RETRIEVAL_QUERIES, Retriever  # noqa: E402
from shared.schema import Prediction  # noqa: E402


DEFAULT_QWEN_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# Retrieval uses the shared hybrid retriever (shared/retrieve.py):
# BM25 + MedCPT dense encoders fused with reciprocal rank fusion.  Its
# per-field query groups are: eligibility, age, sex, conditions, study_type.
RETRIEVAL_FIELDS = list(RETRIEVAL_QUERIES)

# The six competition fields, in submission order (for evidence parsing).
FIELD_ORDER = [
    "conditions", "study_type", "sex",
    "minimum_age", "maximum_age", "eligibility_criteria",
]

SYSTEM_PROMPT = """You are a careful biomedical research information-extraction assistant.
Extract the six CohortX study-cohort fields using ONLY the article title and
retrieved evidence passages supplied by the user. Do not use outside knowledge.
Prefer the most specific answer the supplied passages support; return
\"Not Specified\" (or an empty list for a list field) only when no passage
addresses the field.

Important distinctions:
- conditions: medical conditions/diseases defining the study cohort, not tests,
  procedures, outcomes, biomarkers, or imaging modalities. If the passages
  describe the study population, \"conditions\" MUST name the disease(s) studied.
- study_type: use exactly INTERVENTIONAL, OBSERVATIONAL, or Not Specified.
  Randomized or controlled trial, or explicit intervention assignment ->
  INTERVENTIONAL. Retrospective, prospective, cohort, case-control, or
  cross-sectional design -> OBSERVATIONAL.
- sex: use exactly ALL, MALE, FEMALE, or Not Specified. If the article enrols
  both sexes, or sets no sex restriction, answer ALL; do not infer sex solely
  from a disease name.
- minimum_age and maximum_age: report the explicit eligibility limits with units,
  e.g. \"18 Years\", \"6 Months\". Look for threshold patterns such as
  \"aged 18-65 years\", \">=18 years\", \"age > 50\", \"18 years or older\" and
  return the exact number and unit as the minimum or maximum. Do not mistake a
  participant's observed age, mean age, or results-table age for a limit.
- eligibility_criteria: separate explicit inclusion and exclusion requirements.
  Do not invent criteria. Return empty arrays when no relevant criteria are found.

Return exactly one valid JSON object, with no Markdown fences and no prose,
using this schema:
{
  \"conditions\": [\"condition 1\"],
  \"study_type\": \"INTERVENTIONAL | OBSERVATIONAL | Not Specified\",
  \"sex\": \"ALL | MALE | FEMALE | Not Specified\",
  \"minimum_age\": \"18 Years | Not Specified\",
  \"maximum_age\": \"65 Years | Not Specified\",
  \"eligibility_criteria\": {
    \"inclusion\": [\"criterion 1\"],
    \"exclusion\": [\"criterion 1\"]
  }
}
"""


def retrieve_top_passages(
    retriever: Retriever,
    passages: list[Any],
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """Round-robin merge of the per-field hybrid rankings -> <= top_k passages.

    The shared Retriever (BM25 + MedCPT, fused with RRF) ranks the passages for
    each retrieval field (eligibility, age, sex, conditions, study_type). We
    take the highest-ranked passage for each field, then the second-highest for
    each field, and so on until we have top_k unique passages, so no single
    field can consume the whole budget.
    """
    if not passages:
        return []

    per_field: dict[str, list[Any]] = {
        field: retriever.retrieve(passages, field=field, k=top_k)
        for field in RETRIEVAL_FIELDS
    }

    field_scores: dict[int, dict[str, float]] = {}
    rank_by_field: dict[int, dict[str, int]] = {}
    for field, hits in per_field.items():
        for rank, hit in enumerate(hits, start=1):
            pid = hit.passage.pid
            field_scores.setdefault(pid, {})[field] = float(hit.score)
            rank_by_field.setdefault(pid, {})[field] = rank

    selected: list[Any] = []
    seen: set[int] = set()
    depth = 0
    while len(selected) < top_k:
        progressed = False
        for field in RETRIEVAL_FIELDS:
            hits = per_field[field]
            if depth >= len(hits):
                continue
            progressed = True
            passage = hits[depth].passage
            if passage.pid not in seen:
                seen.add(passage.pid)
                selected.append(passage)
                if len(selected) >= top_k:
                    break
        if not progressed:
            break
        depth += 1

    results: list[dict[str, Any]] = []
    for passage in selected:
        scores = field_scores.get(passage.pid, {})
        results.append({
            "passage": passage,
            "similarity": max(scores.values()) if scores else 0.0,
            "field_scores": scores,
            "retrieved_for": [f for f in RETRIEVAL_FIELDS if f in scores],
            "rank_by_field": rank_by_field.get(passage.pid, {}),
        })

    # Present the chosen passages in original article order for readability.
    results.sort(key=lambda item: (item["passage"].position, item["passage"].pid))
    return results



def build_user_prompt(article: Any, retrieved: list[dict[str, Any]]) -> str:
    title = getattr(article, "title", "") or "Not available"
    chunks = []
    for item in retrieved:
        p = item["passage"]
        heading_path = getattr(p, "heading_path", None) or []
        heading = " / ".join(str(x) for x in heading_path if str(x).strip())
        if not heading:
            heading = getattr(p, "heading", "Unknown section")
        passage_id = f"P{p.pid}"
        chunks.append(
            f"[{passage_id}]\nSection: {heading}\n"
            f"Section type: {p.section_type}\n"
            f"Text: {p.text}"
        )

    passages_text = "\n\n---\n\n".join(chunks)
    return (
        f"ARTICLE TITLE (context only):\n{title}\n\n"
        "RETRIEVED EVIDENCE PASSAGES:\n"
        f"{passages_text}\n\n"
        "Extract the requested CohortX fields. Use only the evidence above. "
        "Return the JSON object in the exact schema from the system instructions."
    )


def build_user_prompt_full(article: Any, max_chars: int = 0) -> str:
    """Whole-article prompt: every section, formatted like passages (same headers as retrieved)."""
    title = getattr(article, "title", "") or "Not available"
    chunks = []
    for i, sec in enumerate(getattr(article, "sections", []) or [], 1):
        if getattr(sec, "section_type", "") == "title":
            continue
        heading_parts = [str(x) for x in (getattr(sec, "heading_path", None) or []) if str(x).strip()]
        heading = " / ".join(heading_parts) or (getattr(sec, "heading", "") or "Unknown section")
        text = getattr(sec, "text", "") or ""
        if not text.strip():
            continue
        chunks.append(
            f"[P{i}]\nSection: {heading}\n"
            f"Section type: {getattr(sec, 'section_type', 'unknown')}\n"
            f"Text: {text}"
        )
    full_text = "\n\n---\n\n".join(chunks)
    prompt = (
        f"ARTICLE TITLE (context only):\n{title}\n\n"
        "RETRIEVED EVIDENCE PASSAGES:\n"
        f"{full_text}\n\n"
        "Extract the requested CohortX fields. Use only the evidence above. "
        "Return the JSON object in the exact schema from the system instructions."
    )
    if max_chars and len(prompt) > max_chars:
        prompt = prompt[:max_chars] + "\n\n[TRUNCATED]"
    return prompt


def load_qwen(model_name: str, four_bit: bool = True):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if four_bit:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "4-bit Qwen loading requires a CUDA-enabled local PyTorch installation. "
                "Install a CUDA build of PyTorch and bitsandbytes, or use "
                "--no-4bit for CPU/full-precision loading (which needs much more RAM)."
            )
        from transformers import BitsAndBytesConfig
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,  # T4-compatible
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quant_config,
            device_map="auto",
            torch_dtype=torch.float16,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto" if torch.cuda.is_available() else None,
        )
    model.eval()
    return model, tokenizer


def _make_generated_no_repeat_processor(prompt_length: int, ngram_size: int):
    """Ban n-grams already seen in the *generated* part (not the prompt).

    HF's built-in no_repeat_ngram_size inspects prompt+generation, which would
    block quoting the retrieved passages. This variant only looks at tokens
    produced after the prompt, which is where degeneration loops live.
    """
    from transformers import LogitsProcessor

    class _GeneratedNoRepeatNGram(LogitsProcessor):
        def __init__(self) -> None:
            self.prompt_length = prompt_length
            self.ngram_size = ngram_size

        def __call__(self, input_ids, scores):
            n = self.ngram_size
            for b in range(input_ids.shape[0]):
                seq = input_ids[b]
                if seq.shape[0] < self.prompt_length + n:
                    continue
                gen = seq[self.prompt_length:]
                prefix = gen[-(n - 1):].tolist()
                for i in range(0, gen.shape[0] - n + 1):
                    if gen[i:i + n - 1].tolist() == prefix:
                        scores[b, int(gen[i + n - 1])] = -float("inf")
            return scores

    return _GeneratedNoRepeatNGram()


def generate_qwen(model: Any, tokenizer: Any, user_prompt: str,
                  max_new_tokens: int = 1024, repetition_penalty: float = 1.0,
                  no_repeat_ngram_size: int = 0) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        prompt = SYSTEM_PROMPT + "\n\n" + user_prompt

    model_device = model.get_input_embeddings().weight.device
    inputs = tokenizer(prompt, return_tensors="pt").to(model_device)
    logits_processor = None
    if no_repeat_ngram_size and no_repeat_ngram_size >= 2:
        from transformers import LogitsProcessorList
        logits_processor = LogitsProcessorList([
            _make_generated_no_repeat_processor(int(inputs["input_ids"].shape[1]),
                                                no_repeat_ngram_size)
        ])
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=repetition_penalty,
            logits_processor=logits_processor,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def parse_json_object(raw: str) -> dict[str, Any]:
    """Parse a JSON object, tolerating surrounding Markdown or explanatory text."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    decoder = json.JSONDecoder()
    for i, char in enumerate(text):
        if char == "{":
            try:
                value, _end = decoder.raw_decode(text[i:])
                if isinstance(value, dict):
                    return value
            except json.JSONDecodeError:
                continue
    raise ValueError(f"Qwen did not return a valid JSON object. Raw output: {raw[:1000]}")


def _as_string(value: Any, default: str = "Not Specified") -> str:
    if value is None:
        return default
    if isinstance(value, list):
        value = ", ".join(str(x) for x in value if x is not None)
    text = str(value).strip()
    return text if text else default


def _as_string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        value = [value]
    return [str(x).strip() for x in value if str(x).strip()]


def _evidence_pids(value: Any) -> list[int]:
    out: list[int] = []
    for item in _as_string_list(value):
        match = re.search(r"(\d+)", item)
        if match:
            pid = int(match.group(1))
            if pid not in out:
                out.append(pid)
    return out


def make_prediction(pmcid: str, data: dict[str, Any]) -> Prediction:
    eligibility = data.get("eligibility_criteria", {})
    if isinstance(eligibility, str):
        # The prompt requests the nested object; do not try to invent a split if
        # the model ignores the schema and returns an unstructured string.
        eligibility = {}
    if not isinstance(eligibility, dict):
        eligibility = {}

    evidence_data = data.get("evidence", {})
    if not isinstance(evidence_data, dict):
        evidence_data = {}

    return Prediction(
        pmcid=str(pmcid),
        conditions=_as_string_list(data.get("conditions")),
        study_type=_as_string(data.get("study_type")),
        sex=_as_string(data.get("sex")),
        minimum_age=_as_string(data.get("minimum_age")),
        maximum_age=_as_string(data.get("maximum_age")),
        inclusion=_as_string_list(eligibility.get("inclusion")),
        exclusion=_as_string_list(eligibility.get("exclusion")),
        evidence={
            field: _evidence_pids(evidence_data.get(field, []))
            for field in [*FIELD_ORDER, "eligibility_criteria"]
        },
    )


def serialise_retrieved(retrieved: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for item in retrieved:
        p = item["passage"]
        output.append({
            "pid": int(p.pid),
            "sentence_ids": [int(x) for x in p.sentence_ids],
            "text": p.text,
            "heading": p.heading,
            "heading_path": p.heading_path,
            "section_type": p.section_type,
            "position": float(p.position),
            "similarity": item["similarity"],
            "field_scores": item["field_scores"],
            "retrieved_for": item["retrieved_for"],
            "rank_by_field": item["rank_by_field"],
        })
    return output


def run(args: argparse.Namespace) -> None:
    print("Loading prepared project files...", flush=True)
    articles = load_articles()
    passages_by_article = load_passages()

    if args.split == "Train":
        labels = load_labels("Train")
        if args.fold is not None:
            folds = load_folds()
            selected_ids = [
                str(pmcid) for pmcid in labels["pmcids"].tolist()
                if folds.get(str(pmcid)) == args.fold
            ]
        else:
            selected_ids = [str(x) for x in labels["pmcids"].tolist()]
    else:
        labels = load_labels("Test")
        if args.fold is not None:
            raise ValueError("--fold is only valid with --split Train")
        selected_ids = [str(x) for x in labels["pmcids"].tolist()]

    if args.limit > 0:
        selected_ids = selected_ids[:args.limit]
    if args.only_pmcids:
        keep = {x.strip() for x in args.only_pmcids.split(",") if x.strip()}
        selected_ids = [p for p in selected_ids if p in keep]
    if not selected_ids:
        raise RuntimeError("No article IDs selected. Check Task_1.xlsx and data/folds.json.")

    print(f"Selected {len(selected_ids)} {args.split} articles", flush=True)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Shared hybrid retriever: BM25 + MedCPT, fused with RRF.  During
    # validation the BM25 statistics of the held-out fold are used, so no
    # passage of the validation fold contributes IDF.
    validation_fold = args.fold if args.split == "Train" else None
    if args.context_mode == "full":
        retriever = None
        print("Context mode: full article (retrieval skipped)", flush=True)
    else:
        retriever = Retriever.load(use_dense=True, device=device,
                                   validation_fold=validation_fold)
        print(f"Retriever: shared hybrid (BM25 + MedCPT + RRF) on {device}", flush=True)

    print(f"Loading Qwen: {args.qwen_model}", flush=True)
    if args.chunked_attention:
        sys.path.insert(0, str(ROOT / "arch_b"))
        from chunked_attn import install_chunked_sdpa
        install_chunked_sdpa(args.chunk_size)
        print(f"Attention: chunked sdpa (query blocks of {args.chunk_size})", flush=True)
    qwen_model, qwen_tokenizer = load_qwen(args.qwen_model, four_bit=not args.no_4bit)
    if args.adapter:
        from peft import PeftModel
        print(f"Loading LoRA adapter: {args.adapter}", flush=True)
        qwen_model = PeftModel.from_pretrained(qwen_model, args.adapter)
        qwen_model.eval()

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    predictions_jsonl = out_dir / "predictions.jsonl"
    retrieval_jsonl = out_dir / "retrieved_passages.jsonl"
    submission_csv = out_dir / "predictions.csv"
    run_config = {
        "split": args.split,
        "fold": args.fold,
        "n_articles": len(selected_ids),
        "retrieval": "shared Retriever: BM25 + MedCPT dense encoders, RRF k=60",
        "qwen_model": args.qwen_model,
        "adapter": args.adapter,
        "qwen_4bit": not args.no_4bit,
        "top_k_total": args.top_k,
        "context_mode": args.context_mode,
        "full_max_chars": args.full_max_chars,
        "full_max_tokens": args.full_max_tokens,
        "chunked_attention": args.chunked_attention,
        "chunk_size": args.chunk_size,
        "max_new_tokens": args.max_new_tokens,
        "repetition_penalty": args.repetition_penalty,
        "no_repeat_ngram_size": args.no_repeat_ngram_size,
        "retrieval_queries": RETRIEVAL_QUERIES,
        "selection": "round-robin merge of the per-field hybrid rankings",
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    csv_rows: list[dict[str, Any]] = []
    with predictions_jsonl.open("w", encoding="utf-8") as pred_file, \
            retrieval_jsonl.open("w", encoding="utf-8") as retrieval_file:
        for pmcid in tqdm(selected_ids, desc="Architecture B baseline"):
            if pmcid not in articles or pmcid not in passages_by_article:
                print(f"WARNING: missing prepared article/passages for PMC{pmcid}; skipped")
                continue

            article = articles[pmcid]
            article_passages = passages_by_article[pmcid]
            if not article_passages:
                print(f"WARNING: PMC{pmcid} has no passages; skipped")
                continue

            if retriever is None:
                retrieved = []
                user_prompt = build_user_prompt_full(article, args.full_max_chars)
                if args.full_max_tokens:
                    ids = qwen_tokenizer(user_prompt, add_special_tokens=False)["input_ids"]
                    if len(ids) > args.full_max_tokens:
                        user_prompt = (
                            qwen_tokenizer.decode(ids[: args.full_max_tokens], skip_special_tokens=True)
                            + "\n\n[TRUNCATED]"
                        )
            else:
                retrieved = retrieve_top_passages(
                    retriever=retriever,
                    passages=article_passages,
                    top_k=args.top_k,
                )
                user_prompt = build_user_prompt(article, retrieved)
            raw_output = generate_qwen(
                qwen_model,
                qwen_tokenizer,
                user_prompt,
                max_new_tokens=args.max_new_tokens,
                repetition_penalty=args.repetition_penalty,
                no_repeat_ngram_size=args.no_repeat_ngram_size,
            )

            parse_error = None
            try:
                generated_data = parse_json_object(raw_output)
                prediction = make_prediction(pmcid, generated_data)
            except Exception as exc:
                parse_error = str(exc)
                generated_data = {}
                prediction = Prediction(pmcid=pmcid)

            submission_row = to_submission_row(prediction)
            csv_rows.append(submission_row)

            pred_record = {
                "pmcid": pmcid,
                "prediction": prediction.to_dict(),
                "submission_row": submission_row,
                "raw_qwen_output": raw_output,
                "parse_error": parse_error,
                "n_retrieved_passages": len(retrieved),
            }
            pred_file.write(json.dumps(pred_record, ensure_ascii=False) + "\n")
            pred_file.flush()

            retrieval_record = {
                "pmcid": pmcid,
                "passages": serialise_retrieved(retrieved),
            }
            retrieval_file.write(json.dumps(retrieval_record, ensure_ascii=False) + "\n")
            retrieval_file.flush()

    import csv
    if csv_rows:
        with submission_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    print("\nBaseline finished.", flush=True)
    print(f"Predictions: {predictions_jsonl}")
    print(f"Retrieved passages: {retrieval_jsonl}")
    print(f"Submission CSV: {submission_csv}")
    print("Inspect raw_qwen_output and retrieved_passages.jsonl before changing the baseline.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Architecture B baseline (shared hybrid retrieval + Qwen)")
    parser.add_argument("--split", choices=["Train", "Test"], default="Train",
                        help="Run on Train (optionally one validation fold) or competition Test articles.")
    parser.add_argument("--fold", type=int, choices=range(5), default=None,
                        help="For --split Train, run only the selected validation fold (0-4).")
    parser.add_argument("--limit", type=int, default=5,
                        help="Maximum articles to run; 0 means all selected articles. Default: 5 smoke-test articles.")
    parser.add_argument("--only-pmcids", default=None,
                        help="Comma-separated PMCID whitelist applied after split/fold selection (subset debugging).")
    parser.add_argument("--top-k", type=int, default=20,
                        help="Total unique passages sent to Qwen per article. Default: 20.")
    parser.add_argument("--context-mode", choices=["retrieved", "full"], default="retrieved",
                        help="retrieved = top-k passages (default); full = every article section "
                             "formatted like passages (whole-article context experiment).")
    parser.add_argument("--full-max-chars", type=int, default=90000,
                        help="In --context-mode full, truncate the prompt beyond this many characters.")
    parser.add_argument("--full-max-tokens", type=int, default=0,
                        help="In --context-mode full, truncate the user prompt to this many tokens (0 = off).")
    parser.add_argument("--chunked-attention", action="store_true",
                        help="Replace sdpa with a query-blocked implementation (O(chunk*L) memory) "
                             "so long prompts fit on 15 GB T4s.")
    parser.add_argument("--chunk-size", type=int, default=256,
                        help="Query block size for --chunked-attention.")
    parser.add_argument("--qwen-model", default=DEFAULT_QWEN_NAME)
    parser.add_argument("--adapter", default=None,
                        help="Optional LoRA adapter directory (from arch_b/sft_train.py) to attach.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--repetition-penalty", type=float, default=1.0,
                        help="HF generate repetition_penalty; 1.0 disables (default).")
    parser.add_argument("--no-repeat-ngram-size", type=int, default=0,
                        help="HF generate no_repeat_ngram_size; 0 disables (default).")
    parser.add_argument("--no-4bit", action="store_true",
                        help="Load Qwen without 4-bit quantization; requires substantially more memory.")
    parser.add_argument("--output-dir", default="outputs/arch_b_baseline")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())