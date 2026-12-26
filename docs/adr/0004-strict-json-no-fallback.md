# ADR 0004. Strict JSON parsing: no constrained decoding, no repair fallback

- Status: accepted, 2026-12-24
- Context: we discussed two ways to handle malformed model output: constrained decoding (outlines, llama.cpp grammar) and a JSON repair ladder that closes truncated strings and brackets and removes trailing commas.
- Decision: use neither. Keep `parse_json_object` as it is: strip fences, then `raw_decode` from the first `{`. On failure, record `parse_error` and emit an empty `Prediction` with all defaults. Add no fallback path.
- Consequences: the 84-article prompt-only fold-0 runs had zero parse errors. Any malformed output stays visible as `parse_error` in `predictions.jsonl` instead of being silently repaired. After the SFT iteration on 2026-12-25, degeneration loops occur: 21/84 rows without a decoding guard and 5/84 with one. Those rows stay `parse_error` with an empty Prediction and are not repaired.
