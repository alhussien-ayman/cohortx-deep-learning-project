# Next-step research: where the 63.6 loses points and what could raise it

- Date: 2026-12-25
- Basis: `outputs/arch_b_sft_epoch3_guard/`, fold 0, 84 articles, official composite 63.6
- Scope: same dataset, same shared pipeline, honest fold-0 holdout, no external data or APIs.

## 1. Error analysis of the 63.6 run

| field | mean | zeros | <0.5 | =1 | share of lost points |
|---|---|---|---|---|---|
| conditions | 0.458 | 0 | 52 | 4 | 25% |
| study_type | 0.786 | 0 | 10 | 46 | 10% |
| sex | 0.754 | 0 | 23 | 0 | 11% |
| minimum_age | 0.607 | 33 | 33 | 51 | 18% |
| maximum_age | 0.607 | 33 | 33 | 51 | 18% |
| eligibility_criteria | 0.604 | 3 | 27 | 1 | 18% |

Concrete failure shapes:

- 5 parse_error rows (`12680986, 11093470, 11561489, 8576630, 12695645`): semantic repetition loops. These rows score about 0. The other 79 average 65.9. Fixing the 5 to the row average would give about +2.3 composite.
- sex collapses to ALL. Gold on fold 0: 71 ALL, 8 FEMALE, 5 MALE. Predictions: 74 ALL, 10 Not Specified, and no MALE or FEMALE at all. All 13 special-sex rows became ALL; 10 gold-ALL rows became Not Specified. Training data has 44/332 special sex rows (25 MALE, 19 FEMALE), so the model did not learn the minority classes.
- maximum_age recall: gold is numeric in 38/84 and blank in 46; the model predicts a number in 13, so 27 rows score 0 for predicting Not Specified against a numeric gold. minimum_age: 10 Not Specified against numeric gold, 5 numeric against blank gold, 68 numeric on both with 50 exact matches.
- conditions: predicted list length mean 1.21 against gold 1.67; 10 predictions are `["Not Specified"]`; 52/84 are below 0.5. Typical misses are granularity ("Lung Cancer" against "Non-small Cell Lung Cancer") and a missing study population name.
- eligibility: predicted text is longer than gold, median 800 against 644 characters; 3 zeros.

Upper bound on the official composite if one field were perfect and the others unchanged: conditions +9.0, eligibility +6.6, minimum_age +6.6, maximum_age +6.6, sex +4.1, study_type +3.6.

## 2. Literature relevant to these losses

- Constrained decoding. Grammar-constrained decoding guarantees structural validity. OpenAI reported 100% schema compliance with Structured Outputs against under 40% from prompting (https://openai.com/index/introducing-structured-outputs-in-the-api/), and a benchmark compares JSON-schema adherence across 6 frameworks (https://arxiv.org/abs/2501.10868). Format restrictions can hurt reasoning: Tam et al., EMNLP 2024, "Let Me Speak Freely?" (https://aclanthology.org/2024.emnlp-industry.91/) reports a significant drop under format restrictions, a larger drop under stricter constraints, and mitigation by a two-step "NL-to-Format" pass that reasons first. This is a candidate for the 5 degenerate rows; watch quality.
- Self-consistency. Sampling N answers and voting beats greedy (Wang et al., ICLR 2023, https://arxiv.org/abs/2203.11171; GSM8K went from 60.6 to 74.4 with k=40 on PaLM-540B). Extraction fields can be voted per field. The cost is N times the decoding time.
- QLoRA hyperparameters. The QLoRA paper (https://arxiv.org/abs/2305.14314) used r=64, α=16 and lr 2e-4 on all linear layers. Guidance sets α=2r, as we did with r=16 and α=32, and says rank above 8 has little effect when LoRA covers all linear layers (Unsloth guide, https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide). Rank is probably not the bottleneck. Learning rate, epoch count and data balance are cheaper knobs.
- Class imbalance. Our 44/332 special-sex rows are about 13%, and predictions collapsed to the majority class. The standard remedy is oversampling or reweighting the minority examples.
- Eligibility extraction with LLMs. TrialGPT (Nature Communications 2024, https://www.nature.com/articles/s41467-024-53081-z) and AutoCriteria (JAMIA 2024, https://academic.oup.com/jamia/article/31/2/375/7413158) both split criteria into fine-grained items and use the LLM as the extractor. That matches our prompt and SFT setup.
- Cross-encoder reranking. Two-stage retrieve then rerank is the standard biomedical pipeline (BioASQ CLEF 2025 notebook, https://arxiv.org/html/2507.05577v1). It needs a new retrieval pass and an evaluation.

## 3. Ranked candidate experiments (cost / expected gain / risk)

| # | change | cost | expected | risk |
|---|---|---|---|---|
| A | decode sweep on the 5 parse-error PMCIDs only (guard 8 + repetition_penalty 1.05/1.1, guard 6, …); full eval if one fixes | ~15 min + 1 h | up to +2.3, about 65.9 | low (same model) |
| B | class-balanced SFT retrain: oversample the 44 sex-special rows (×3) or add class-weighted CE; retrain 3 epochs | ~2.5 h + 1 h eval | sex up to +4.1; realistically +1–3 | could hurt other fields |
| C | evaluate `sft_out/epoch2` with the guard (no retrain) | 1 h | unknown; free comparison | none |
| D | self-consistency: sample N=5, vote each field | ~4–5 h (N× eval) | moderate, unquantified | compute |
| E | bigger backbone (Qwen2.5-3B/7B) QLoRA | 5–8 h | likely large | time; offline CPU 16 GB constraint |
| F | cross-encoder rerank of top-20 and re-eval | 2 h | unknown | new deps |

Scope: all of A–F stay inside the course rules. They use the same Task_1 data, hold out fold 0, and make no external label or API calls. A–C are pure ablations for the report.

## 4. Recommended order, if there is time today

1. A: cheap and bounded, and it fires only on the 5 known-bad articles.
2. B: the sex collapse is the largest systematic error rather than a random one. Oversampling is a one-line change in `sft_build.py` that repeats records for MALE and FEMALE folds 1–4.
3. C: a free check whether epoch 2 generalises better than epoch 3.
4. Everything else goes to the future work section of the report.
