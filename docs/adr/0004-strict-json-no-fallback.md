# ADR 0004 — Strict JSON parsing: no constrained decoding, no repair fallback

- **Status**: Accepted (2026-12-24)
- **Context**: Options were discussed for handling malformed model output: constrained decoding (outlines / llama.cpp grammar) and a JSON repair ladder (close truncated strings/brackets, trailing commas, etc.).
- **Decision**: Neither is used. Keep `parse_json_object` as-is (strip fences, `raw_decode` from the first `{`); on failure record `parse_error` and emit an empty `Prediction` (all defaults). No fallback path of any kind.
- **Consequences**: Zero parse errors in the 84-article prompt-only fold-0 runs; any future malformed output is visible as `parse_error` in `predictions.jsonl` rather than silently repaired. After the SFT iteration (2026-12-25) degeneration loops do occur: 21/84 without a decoding guard, 5/84 with one — they stay `parse_error` rows (empty Prediction), not repaired.
