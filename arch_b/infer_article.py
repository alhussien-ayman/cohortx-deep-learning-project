#!/usr/bin/env python3
"""Run CohortX Architecture B inference on one parsed and segmented article.

The input is the parser/segmenter article record (not an SFT record with gold
messages). The script uses the same article rendering, revised extraction
prompt, saved Unsloth adapter, Pydantic schema, Outlines generation, and
one-retry strategy as the CohortX training/inference notebook.

Example:
    python infer_article.py \\
        --input projects/articles.jsonl \\
        --pmcid 12345678 \\
        --adapter /path/to/fold_0/best_model \\
        --output predictions/article_12345678.json

Required packages must already be installed in the active Python environment.
This script does not install or upgrade PyTorch/CUDA dependencies.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Annotated, Any, Literal

# Set Unsloth environment options before importing Unsloth.
os.environ["UNSLOTH_RETURN_LOGITS"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["UNSLOTH_BLOCK_COMPILE"] = "0"
os.environ["UNSLOTH_BLOCK_COMPILE_LEGACY"] = "0"
os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"


# -----------------------------------------------------------------------------
# Same extraction instructions used in the notebook's revised inference run.
# -----------------------------------------------------------------------------

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

NEW_SYSTEM_PROMPT = """You are a biomedical research information extraction assistant.

Extract the six CohortX fields from the supplied complete research article.
Use only information supported by the article. Do not infer missing facts.

Return exactly one valid JSON object and no Markdown. The object must contain exactly these six keys:

- conditions: an array of distinct condition or clinical-topic labels relevant to the study and supported by the article. Include all separately represented conditions, relevant disease subtypes, and directly studied clinical topics at the annotation's level of detail. Include recognized synonyms or aliases only when they are supported and relevant. Do not collapse distinct labels into one, invent duplicate variants, or include unrelated background conditions.
- study_type: INTERVENTIONAL, OBSERVATIONAL, or Not Specified.
- sex: ALL, MALE, FEMALE, or Not Specified.
- minimum_age: age with unit, such as "18 Years", or Not Specified.
- maximum_age: age with unit, such as "75 Years", or Not Specified.
- eligibility_criteria: extract the inclusion and exclusion criteria actually stated in the article as one text string. Preserve all stated population restrictions, diagnoses, disease stages, ages, thresholds, units, treatment history, and other specific requirements. Do not summarize away important details, add generic assumptions, or invent criteria. Use Not Specified if eligibility criteria are unavailable.

Use valid JSON with double quotes. Do not add extra keys.
"""

NEW_USER_PREFIX = (
    "Extract the six CohortX fields from this complete article. "
    "Follow the system instructions and return only the required JSON object.\n\n<ARTICLE>\n"
)
USER_SUFFIX = "\n</ARTICLE>"

MAX_SEQ_LENGTH_DEFAULT = 32768
MAX_NEW_TOKENS_DEFAULT = 4096


# -----------------------------------------------------------------------------
# Exact Pydantic output schema used by the notebook.
# -----------------------------------------------------------------------------

try:
    from pydantic import BaseModel, ConfigDict, Field
except ImportError as exc:  # pragma: no cover - depends on user's environment
    raise RuntimeError(
        "Pydantic is required. Install the same Pydantic version used by the notebook."
    ) from exc

NonEmptyString = Annotated[str, Field(min_length=1)]


class CohortXOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    conditions: list[NonEmptyString] = Field(min_length=1)
    study_type: Literal["INTERVENTIONAL", "OBSERVATIONAL", "Not Specified"]
    sex: Literal["ALL", "MALE", "FEMALE", "Not Specified"]
    minimum_age: NonEmptyString
    maximum_age: NonEmptyString
    eligibility_criteria: NonEmptyString


# -----------------------------------------------------------------------------
# Article input: parser/segmenter JSON or JSONL -> notebook article text.
# -----------------------------------------------------------------------------


def article_to_text(article: dict[str, Any]) -> str:
    """Render title, keywords, abstract and body in source order.

    This is copied from the project SFT preparation code so the standalone
    inference prompt uses the same article layout as the fine-tuning examples.
    """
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


def _unwrap_article(record: dict[str, Any]) -> dict[str, Any]:
    """Accept either a direct parsed article or a record containing `article`."""
    nested = record.get("article")
    if isinstance(nested, dict):
        # Keep the outer PMCID if the nested article does not contain one.
        article = dict(nested)
        if not article.get("pmcid") and record.get("pmcid"):
            article["pmcid"] = record["pmcid"]
        return article
    return record


def read_input_records(path: Path) -> list[dict[str, Any]]:
    """Read a single JSON article, a JSON array, or a JSONL article file."""
    if not path.is_file():
        raise FileNotFoundError(f"Input article file does not exist: {path}")

    content = path.read_text(encoding="utf-8-sig")
    if not content.strip():
        raise ValueError(f"Input file is empty: {path}")

    # First support regular JSON (one object or an array of article objects).
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        payload = None

    if isinstance(payload, dict):
        if isinstance(payload.get("articles"), list):
            records = payload["articles"]
        else:
            records = [payload]
    elif isinstance(payload, list):
        records = payload
    else:
        # Otherwise parse JSONL, reporting the exact bad line.
        records = []
        for line_no, line in enumerate(content.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_no}: {exc}"
                ) from exc

    if not records:
        raise ValueError(f"No article records found in {path}")
    if not all(isinstance(record, dict) for record in records):
        raise ValueError("Each input record must be a JSON object.")
    return [_unwrap_article(record) for record in records]


def select_article(records: list[dict[str, Any]], requested_pmcid: str | None) -> dict[str, Any]:
    """Select by PMCID, or use the only article when the file has one record."""
    if requested_pmcid:
        matches = [r for r in records if str(r.get("pmcid", "")).strip() == requested_pmcid]
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one article with PMCID {requested_pmcid}; found {len(matches)}."
            )
        return matches[0]

    if len(records) != 1:
        raise ValueError(
            f"Input contains {len(records)} article records. Pass --pmcid to select one."
        )
    return records[0]


def build_messages(article: dict[str, Any]) -> list[dict[str, str]]:
    article_text = article_to_text(article)
    if not article_text:
        raise ValueError("The parsed article has no title, keywords, abstract, or body text.")

    return [
        {"role": "system", "content": NEW_SYSTEM_PROMPT},
        {"role": "user", "content": NEW_USER_PREFIX + article_text + USER_SUFFIX},
    ]


# -----------------------------------------------------------------------------
# Model loading and structured generation: copied from the notebook workflow.
# -----------------------------------------------------------------------------


def load_inference_model(adapter_dir: Path, max_seq_length: int):
    try:
        import torch
        import outlines
        from unsloth import FastLanguageModel
        from outlines.inputs import Chat
    except ImportError as exc:
        raise RuntimeError(
            "A required inference package is missing. Install the notebook's "
            "compatible PyTorch, Unsloth, Outlines, and Pydantic dependencies first."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. This inference script expects a GPU, as the notebook does.")
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Saved adapter directory not found: {adapter_dir}")

    print("Loading saved CohortX adapter:", adapter_dir, flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(adapter_dir),
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )

    FastLanguageModel.for_inference(model)
    model.config.use_cache = True
    model.eval()

    model_device = model.get_input_embeddings().weight.device
    if model_device.type != "cuda":
        raise RuntimeError(f"Model is not on GPU: {model_device}")
    print("Model loaded on:", model_device, flush=True)

    # Wrap the existing Unsloth model; this does not load a second model.
    structured_model = outlines.from_transformers(model, tokenizer)
    return torch, tokenizer, Chat, model, structured_model


def count_prompt_tokens(tokenizer, messages: list[dict[str, str]]) -> int:
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    return len(ids)


def validate_output(raw: Any) -> tuple[dict[str, Any], str]:
    """Validate Outlines output against the exact notebook schema."""
    if isinstance(raw, CohortXOutput):
        validated = raw
        raw_text = raw.model_dump_json()
    elif isinstance(raw, dict):
        validated = CohortXOutput.model_validate(raw)
        raw_text = json.dumps(raw, ensure_ascii=False)
    else:
        raw_text = str(raw)
        validated = CohortXOutput.model_validate_json(raw_text)

    prediction = validated.model_dump()
    if any(not item.strip() for item in prediction["conditions"]):
        raise ValueError("Empty condition name.")
    return prediction, raw_text


def run_inference(
    article: dict[str, Any],
    adapter_dir: Path,
    max_seq_length: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    torch, tokenizer, Chat, model, structured_model = load_inference_model(
        adapter_dir, max_seq_length
    )
    messages = build_messages(article)
    errors: list[dict[str, Any]] = []
    raw_outputs: list[str] = []
    prediction: dict[str, Any] | None = None
    attempts_used = 0
    generated_tokens = 0
    prompt_tokens = 0

    for attempt in range(2):
        attempt_messages = [dict(messages[0]), dict(messages[1])]
        if attempt:
            attempt_messages[1]["content"] += (
                "\nPlease finish the complete six-field JSON object. "
                "Preserve the article information faithfully."
            )

        prompt_tokens = count_prompt_tokens(tokenizer, attempt_messages)
        available = max_seq_length - prompt_tokens
        if available < 128:
            errors.append({
                "attempt": attempt + 1,
                "error": f"Insufficient context: {available} tokens.",
            })
            break

        # Same notebook retry policy: second attempt gets twice the output budget.
        token_limit = min(max_new_tokens * (2 ** attempt), available)
        raw = ""
        started = time.perf_counter()
        try:
            raw = structured_model(
                Chat(messages=attempt_messages),
                CohortXOutput,
                max_new_tokens=token_limit,
                do_sample=False,
                pad_token_id=(
                    tokenizer.pad_token_id
                    if tokenizer.pad_token_id is not None
                    else tokenizer.eos_token_id
                ),
            )
            raw_outputs.append(raw if isinstance(raw, str) else str(raw))
            prediction, raw_text = validate_output(raw)
            if raw_outputs:
                raw_outputs[-1] = raw_text
            generated_tokens = len(
                tokenizer(raw_text, add_special_tokens=False)["input_ids"]
            )
            attempts_used = attempt + 1
            break
        except Exception as exc:
            errors.append({
                "attempt": attempt + 1,
                "error": repr(exc),
                "elapsed_seconds": round(time.perf_counter() - started, 2),
            })
            if raw and not raw_outputs:
                raw_outputs.append(raw if isinstance(raw, str) else str(raw))
        finally:
            # Keep memory use predictable on shared cluster GPUs.
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    result: dict[str, Any] = {
        "pmcid": str(article.get("pmcid") or "").strip(),
        "status": "ok" if prediction is not None else "error",
        "prediction": prediction or {},
        "attempts_used": attempts_used if prediction is not None else len(errors),
        "retry_used": bool(prediction is not None and attempts_used > 1),
        "prompt_tokens": prompt_tokens,
        "max_seq_length": max_seq_length,
    }

    if prediction is not None:
        result["generated_tokens"] = generated_tokens
        result["raw_output"] = raw_outputs[-1] if raw_outputs else ""
    if errors:
        result["attempt_errors"] = errors
    if prediction is None and raw_outputs:
        result["all_raw_outputs"] = raw_outputs

    # Release model objects before process exit.
    del structured_model, model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


# -----------------------------------------------------------------------------
# Command-line interface.
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate CohortX six-field predictions for one parsed article."
    )
    parser.add_argument(
        "--input", required=True, type=Path,
        help="Parsed/segmented article JSON or JSONL file.",
    )
    parser.add_argument(
        "--adapter", required=True, type=Path,
        help="Path to the saved best_model LoRA adapter directory from training.",
    )
    parser.add_argument(
        "--pmcid", default=None,
        help="Article PMCID when --input contains multiple records. Optional for a single-record file.",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("prediction.json"),
        help="Output JSON path (default: prediction.json).",
    )
    parser.add_argument(
        "--max-seq-length", type=int, default=MAX_SEQ_LENGTH_DEFAULT,
        help=f"Model context limit (default: {MAX_SEQ_LENGTH_DEFAULT}).",
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=MAX_NEW_TOKENS_DEFAULT,
        help=f"First-attempt generation budget (default: {MAX_NEW_TOKENS_DEFAULT}). The retry may use twice this value.",
    )
    args = parser.parse_args()

    if args.max_seq_length < 256:
        parser.error("--max-seq-length must be at least 256.")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive.")
    return args


def main() -> int:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    adapter_dir = args.adapter.expanduser().resolve()
    output_path = args.output.expanduser().resolve()

    records = read_input_records(input_path)
    article = select_article(records, args.pmcid)
    pmcid = str(article.get("pmcid") or args.pmcid or "unknown").strip()

    # Keep the chosen PMCID available in the output even if the parsed record
    # omitted it and the caller supplied --pmcid.
    if not article.get("pmcid") and args.pmcid:
        article["pmcid"] = args.pmcid

    article_text = article_to_text(article)
    if not article_text:
        raise ValueError("Article text is empty after rendering title/keywords/abstract/body.")

    print("Input article:", input_path, flush=True)
    print("PMCID:", pmcid, flush=True)
    print("Article words:", len(article_text.split()), flush=True)
    print("Adapter:", adapter_dir, flush=True)

    started = time.perf_counter()
    result = run_inference(
        article=article,
        adapter_dir=adapter_dir,
        max_seq_length=args.max_seq_length,
        max_new_tokens=args.max_new_tokens,
    )
    result["input_file"] = str(input_path)
    result["adapter_dir"] = str(adapter_dir)
    result["inference_seconds"] = round(time.perf_counter() - started, 2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n========== ARTICLE INFERENCE ==========")
    print("Status:", result["status"])
    print("Attempts:", result["attempts_used"])
    print("Saved:", output_path)
    print(json.dumps(result.get("prediction", {}), ensure_ascii=False, indent=2))

    return 0 if result["status"] == "ok" else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
