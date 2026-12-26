# 2026-12-25 — summary of combo3 + chunked attention for whole-article prompts

## combo3 (arch-b-combo3-full8k-bal-epoch2) — official composites

| run | composite | parse errors |
|---|---|---|
| full@8k, epoch3, guard 8 | **65.0** | 9 |
| balanced-sex adapter, retrieved | 64.4 | 11 |
| full@8k + rp1.05 | 61.2 | 11 |
| epoch2, retrieved | 59.6 | 9 |

Best stays **67.5** (combo_g8_rp105: retrieved + epoch3 + guard 8 + rp1.05).
Capped full article (65.0) beats retrieved guard-only (63.6) but not 67.5.
rp1.05 helps retrieved (+3.9) and hurts full-article (−3.8). Balanced-sex
adapter hurts (sex 74.3 vs 81.7). epoch2 < epoch3.

## Chunked attention (whole article without cap)

Problem: on the Kaggle T4 the SDPA math kernel materialises fp32 scores
(12 heads × L² × 4 B ≈ 117 B/token²) → 8k OK (10.8 GB), 10k OOM; 19.5k ≈ 31 GB.
Torch's sm75 build rejects EFFICIENT_ATTENTION ("No available kernel");
mem-efficient flag is already on; flash needs sm80; xformers not in
transformers 5.20; Colab T4 has the same limits.

Solution: `arch_b/chunked_attn.py` — registers a `sdpa` replacement in
`ALL_ATTENTION_FUNCTIONS["sdpa"]` that, for prefill with Lq > 8192, loops
over query blocks of 256 and calls F.scaled_dot_product_attention per block
with the matching slice of the causal mask (scores block = 12×256×L, 245 MB
at L=20k). Exact same math, no new deps. Flags: `--chunked-attention`,
`--chunk-size 256` (PLAIN_LIMIT 8192 is a constant in the module). run_config
records them.

Bug found after 5h of running (v1, commit 66b3b01): the function always
called repeat_kv, so decode steps copied ~1 GB of KV per token at 6k context
(≈1 h/article). Stock sdpa passes enable_gqa=True when the mask is None and
never copies. Fix (commit 0571e77): delegate q_length ≤ 8192 (decode + short
prompts) to `transformers.integrations.sdpa_attention.sdpa_attention_forward`
and only block the long prefills.

v1 (arch-b-full-chunked) ran ~5.7 h and produced 84/84 parse errors: it
also passed `is_causal=True` with q_length=1 (torch aligns causal masks
upper-left, so the single decode query saw only key 0). v2
(arch-b-full-chunked-v2, code7, commit 0571e77) fixed both.

v2 results (official composite):
- 20k forward: OK, peak 9.81 GB, 72.5 s
- uncapped whole article, epoch3, guard 8: **67.13** (parse err 6/84;
  conditions 51.9, study 80.4, sex 79.7, ages 69.0/63.1, elig 58.7)
- uncapped whole article + rp1.05: 62.93 (parse err 8)
- best stays 67.52 (retrieved + epoch3 + guard 8 + rp1.05); whole-article
  uncapped now ties it within 0.4 (was 65.0 capped).
