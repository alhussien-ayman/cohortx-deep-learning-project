"""Naive Architecture B baseline for CohortX Task 1.

Pipeline
--------
1. Load the already-prepared article and passage JSONL files.
2. Embed every passage with NeuML/pubmedbert-base-embeddings via SentenceTransformers.
3. Embed six field queries with the same sentence-embedding model.
4. Retrieve 20 unique passages per article using round-robin top-ranked
   results across the six fields (so one field cannot consume the whole budget).
5. Concatenate the selected passages, preserving headings and passage IDs.
6. Ask Qwen2.5-1.5B-Instruct for all six CohortX fields in one JSON response.
7. Save predictions, evidence/retrieval details, and a submission-format CSV.

This script intentionally does NOT import or use BM25 or MedCPT.
Run it from the repository root, e.g.:
    python arch_b/baseline.py --split Train --fold 0 --limit 5
    python arch_b/baseline.py --split Test --limit 5
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.data import load_articles, load_folds, load_labels, load_passages  # noqa: E402
from shared.postprocess import to_submission_row  # noqa: E402
from shared.schema import Prediction  # noqa: E402


# NeuML's PubMedBERT model fine-tuned for sentence/paragraph embeddings.
# Hugging Face model card: https://huggingface.co/NeuML/pubmedbert-base-embeddings
# The documented SentenceTransformer module uses mean-token pooling and
# max_seq_length=512.
EMBEDDING_MODEL_NAME = "NeuML/pubmedbert-base-embeddings"
DEFAULT_EMBEDDING_MAX_LENGTH = 512
DEFAULT_QWEN_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# Six separate questions, one for each competition output field.
# The passages are ranked independently for each query and then merged.
FIELD_QUERIES: dict[str, str] = {
    "conditions": (
        "Which disease, disorder, or medical condition defines the patient "
        "population or is being investigated in this study?"
    ),
    "study_type": (
        "What is the study design? Look for whether the research is an "
        "interventional clinical trial or an observational study, including "
        "randomization, treatment assignment, cohort, case-control, or "
        "cross-sectional design."
    ),
    "sex": (
        "What sex or sexes are eligible for participation? Look for explicit "
        "male, female, men, women, or both-sexes eligibility restrictions."
    ),
    "minimum_age": (
        "What is the minimum or lower age limit required for an eligible "
        "participant, including age thresholds expressed in years, months, "
        "weeks, or days?"
    ),
    "maximum_age": (
        "What is the maximum or upper age limit allowed for an eligible "
        "participant, including age thresholds expressed in years, months, "
        "weeks, or days?"
    ),
    "eligibility_criteria": (
        "What are the study participant inclusion criteria and exclusion "
        "criteria? Find explicit eligibility requirements and reasons for exclusion."
    ),
}
FIELD_ORDER = list(FIELD_QUERIES)

SYSTEM_PROMPT = """You are a careful biomedical research information-extraction assistant.
Extract the six CohortX study-cohort fields using ONLY the article title and
retrieved evidence passages supplied by the user. Do not use outside knowledge.
Do not guess. If a field is not supported by the supplied text, return
\"Not Specified\" (or an empty list for a list field).

Important distinctions:
- conditions: medical conditions/diseases defining the study cohort, not tests,
  procedures, outcomes, biomarkers, or imaging modalities.
- study_type: use exactly INTERVENTIONAL, OBSERVATIONAL, or Not Specified.
- sex: use exactly ALL, MALE, FEMALE, or Not Specified. Use ALL only when the
  text supports eligibility of both sexes or does not restrict sex; do not infer
  sex solely from a disease name.
- minimum_age and maximum_age: report the explicit eligibility limits with units,
  e.g. \"18 Years\", \"6 Months\". Do not mistake a participant's observed age,
  mean age, or results-table age for an eligibility limit.
- eligibility_criteria: separate explicit inclusion and exclusion requirements.
  Do not invent criteria. Return empty arrays when no relevant criteria are found.
- Evidence: for each field, list the IDs of the supplied passages that directly
  support the answer. Use only IDs that appear in the supplied passages.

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
  },
  \"evidence\": {
    \"conditions\": [\"P12\"],
    \"study_type\": [\"P4\"],
    \"sex\": [\"P8\"],
    \"minimum_age\": [\"P20\"],
    \"maximum_age\": [],
    \"eligibility_criteria\": [\"P20\"]
  }
}
"""


class NeuMLPubMedBERTEncoder:
    """NeuML PubMedBERT sentence embeddings, normalized for cosine search.

    This follows the Hugging Face model card's SentenceTransformers usage:
        model = SentenceTransformer("NeuML/pubmedbert-base-embeddings")
        embeddings = model.encode(texts)

    We additionally request normalized NumPy embeddings so dot products in
    retrieve_top_passages() are cosine similarities.
    """

    def __init__(self, model_name: str, device: str, batch_size: int,
                 max_length: int = DEFAULT_EMBEDDING_MAX_LENGTH):
        from sentence_transformers import SentenceTransformer

        if max_length < 1:
            raise ValueError("embedding max length must be a positive integer")
        self.model_name = model_name
        self.device = str(device)
        self.batch_size = batch_size
        self.max_length = max_length
        print(f"Loading NeuML sentence-embedding model: {model_name} on {self.device}", flush=True)
        self.model = SentenceTransformer(model_name, device=self.device)
        # The model card documents max_seq_length=512. Keep that as the default,
        # while allowing an explicit CLI override for controlled experiments.
        self.model.max_seq_length = max_length
        self.model.eval()
        self.embedding_dimension = int(self.model.get_sentence_embedding_dimension())
        if self.embedding_dimension != 768:
            print(
                f"WARNING: expected 768 dimensions from this model card, "
                f"but the loaded model reports {self.embedding_dimension}.",
                flush=True,
            )

    @staticmethod
    def passage_input(passage: Any) -> str:
        heading_path = getattr(passage, "heading_path", None) or []
        heading = " / ".join(str(x) for x in heading_path if str(x).strip())
        if not heading:
            heading = getattr(passage, "heading", "") or "Unknown section"
        return f"Section: {heading}\nPassage: {passage.text}"

    def encode(self, texts: list[str], desc: str = "Embedding") -> np.ndarray:
        if not texts:
            return np.zeros((0, self.embedding_dimension), dtype=np.float32)

        all_embeddings: list[np.ndarray] = []
        batches = range(0, len(texts), self.batch_size)
        for start in tqdm(batches, desc=desc, leave=False):
            batch_texts = texts[start:start + self.batch_size]
            # SentenceTransformers applies the model's configured Transformer
            # and mean-pooling modules. Do not manually pool token embeddings.
            batch_embeddings = self.model.encode(
                batch_texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            all_embeddings.append(np.asarray(batch_embeddings, dtype=np.float32))

        return np.concatenate(all_embeddings, axis=0).astype(np.float32, copy=False)

    def encode_queries(self) -> tuple[list[str], np.ndarray]:
        names = FIELD_ORDER.copy()
        queries = [FIELD_QUERIES[name] for name in names]
        return names, self.encode(queries, desc="Embedding field queries")

    def passage_embeddings(self, pmcid: str, passages: list[Any],
                           cache_dir: Path, use_cache: bool = True) -> np.ndarray:
        texts = [self.passage_input(p) for p in passages]
        # Include model and max length so vectors from another model/configuration
        # cannot accidentally be reused.
        signature = hashlib.sha256(
            json.dumps(
                {
                    "model": self.model_name,
                    "max_length": self.max_length,
                    "texts": texts,
                },
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:16]
        cache_path = cache_dir / f"PMC{pmcid}_{signature}.npy"

        if use_cache and cache_path.exists():
            cached = np.load(cache_path)
            expected_shape = (len(passages), self.embedding_dimension)
            if cached.shape == expected_shape:
                return cached.astype(np.float32, copy=False)

        embeddings = self.encode(texts, desc=f"PMC{pmcid}: passage embeddings")
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embeddings)
        return embeddings


def retrieve_top_passages(
    passages: list[Any],
    passage_embeddings: np.ndarray,
    query_names: list[str],
    query_embeddings: np.ndarray,
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """Round-robin merge of six field rankings, returning <= top_k unique passages.

    Each field ranks all passages by cosine similarity. We take the highest-ranked
    passage for each field, then the second-highest for each field, and so on until
    we have 20 unique passages. This gives all six fields a chance to contribute.
    """
    if not passages:
        return []
    if len(passages) != passage_embeddings.shape[0]:
        raise ValueError("Passage count does not match the number of embeddings")

    # Both passage and query vectors are L2-normalized, so dot product = cosine.
    similarities = query_embeddings @ passage_embeddings.T
    rankings = [np.argsort(-similarities[i], kind="stable") for i in range(len(query_names))]

    selected: list[int] = []
    selected_set: set[int] = set()
    selected_by: dict[int, list[str]] = {}
    rank_by_field: dict[int, dict[str, int]] = {}

    max_depth = max((len(r) for r in rankings), default=0)
    for depth in range(max_depth):
        for q_idx, field_name in enumerate(query_names):
            if depth >= len(rankings[q_idx]):
                continue
            passage_idx = int(rankings[q_idx][depth])
            rank_by_field.setdefault(passage_idx, {})[field_name] = depth + 1
            if passage_idx not in selected_set:
                selected.append(passage_idx)
                selected_set.add(passage_idx)
                selected_by[passage_idx] = [field_name]
            else:
                selected_by.setdefault(passage_idx, []).append(field_name)
            if len(selected) >= top_k:
                break
        if len(selected) >= top_k:
            break

    results: list[dict[str, Any]] = []
    for idx in selected:
        p = passages[idx]
        field_scores = {
            name: float(similarities[q_idx, idx])
            for q_idx, name in enumerate(query_names)
        }
        results.append({
            "passage": p,
            "similarity": float(max(field_scores.values())) if field_scores else 0.0,
            "field_scores": field_scores,
            "retrieved_for": selected_by.get(idx, []),
            "rank_by_field": rank_by_field.get(idx, {}),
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


def generate_qwen(model: Any, tokenizer: Any, user_prompt: str,
                  max_new_tokens: int = 1024) -> str:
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
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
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
    if not selected_ids:
        raise RuntimeError("No article IDs selected. Check Task_1.xlsx and data/folds.json.")

    print(f"Selected {len(selected_ids)} {args.split} articles", flush=True)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    encoder = NeuMLPubMedBERTEncoder(
        model_name=args.embedding_model,
        device=device,
        batch_size=args.embedding_batch_size,
        max_length=args.embedding_max_length,
    )
    query_names, query_embeddings = encoder.encode_queries()

    print(f"Loading Qwen: {args.qwen_model}", flush=True)
    qwen_model, qwen_tokenizer = load_qwen(args.qwen_model, four_bit=not args.no_4bit)

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    if not cache_dir.is_absolute():
        cache_dir = ROOT / cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)

    predictions_jsonl = out_dir / "predictions.jsonl"
    retrieval_jsonl = out_dir / "retrieved_passages.jsonl"
    submission_csv = out_dir / "predictions.csv"
    run_config = {
        "split": args.split,
        "fold": args.fold,
        "n_articles": len(selected_ids),
        "embedding_model": args.embedding_model,
        "embedding_max_length": args.embedding_max_length,
        "qwen_model": args.qwen_model,
        "qwen_4bit": not args.no_4bit,
        "top_k_total": args.top_k,
        "retrieval_queries": FIELD_QUERIES,
        "selection": "round-robin merge of six cosine-similarity rankings",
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

            passage_embeddings = encoder.passage_embeddings(
                pmcid=pmcid,
                passages=article_passages,
                cache_dir=cache_dir,
                use_cache=not args.no_embedding_cache,
            )
            retrieved = retrieve_top_passages(
                passages=article_passages,
                passage_embeddings=passage_embeddings,
                query_names=query_names,
                query_embeddings=query_embeddings,
                top_k=args.top_k,
            )
            user_prompt = build_user_prompt(article, retrieved)
            raw_output = generate_qwen(
                qwen_model,
                qwen_tokenizer,
                user_prompt,
                max_new_tokens=args.max_new_tokens,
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
    parser = argparse.ArgumentParser(description="Naive NeuML PubMedBERT embeddings + Qwen Architecture B baseline")
    parser.add_argument("--split", choices=["Train", "Test"], default="Train",
                        help="Run on Train (optionally one validation fold) or competition Test articles.")
    parser.add_argument("--fold", type=int, choices=range(5), default=None,
                        help="For --split Train, run only the selected validation fold (0-4).")
    parser.add_argument("--limit", type=int, default=5,
                        help="Maximum articles to run; 0 means all selected articles. Default: 5 smoke-test articles.")
    parser.add_argument("--top-k", type=int, default=20,
                        help="Total unique passages sent to Qwen per article. Default: 20.")
    parser.add_argument("--embedding-model", default=EMBEDDING_MODEL_NAME,
                        help="SentenceTransformer model used for passage/query embeddings.")
    parser.add_argument("--qwen-model", default=DEFAULT_QWEN_NAME)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--embedding-batch-size", type=int, default=16)
    parser.add_argument("--embedding-max-length", type=int, default=DEFAULT_EMBEDDING_MAX_LENGTH,
                        help="Maximum input tokens; the NeuML model card documents 512.")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--no-4bit", action="store_true",
                        help="Load Qwen without 4-bit quantization; requires substantially more memory.")
    parser.add_argument("--no-embedding-cache", action="store_true",
                        help="Recompute all passage embeddings instead of loading cached vectors.")
    parser.add_argument("--cache-dir", default="data/neuml_pubmedbert_cache")
    parser.add_argument("--output-dir", default="outputs/arch_b_baseline")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
