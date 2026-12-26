# 2026-12-25. Summary of combo3 and chunked attention for whole-article prompts

## combo3 (arch-b-combo3-full8k-bal-epoch2): official composites

| run | composite | parse errors |
|---|---|---|
| full@8k, epoch3, guard 8 | **65.0** | 9 |
| balanced-sex adapter, retrieved | 64.4 | 11 |
| full@8k + rp1.05 | 61.2 | 11 |
| epoch2, retrieved | 59.6 | 9 |

The best result remains 67.5 from combo_g8_rp105: retrieved context, epoch3, guard 8 and rp1.05.
The capped full article scores 65.0. It beats retrieved guard-only (63.6) but not 67.5.
rp1.05 adds 3.9 to retrieved context and removes 3.8 from the full article.
The balanced-sex adapter lowers sex from 81.7 to 74.3. epoch2 scores below epoch3.

## Chunked attention (whole article without cap)

Problem: on the Kaggle T4 the SDPA math kernel allocates the fp32 score matrix in full, 12 heads × L² × 4 bytes, about 117 bytes per token squared. 8k tokens fit at 10.8 GB, 10k run out of memory, and 19.5k needs about 31 GB. The sm75 torch build rejects EFFICIENT_ATTENTION with "No available kernel". The mem-efficient flag is already on. Flash attention needs sm80. transformers 5.20 has no xformers backend. Colab T4 has the same limits.

Solution: `arch_b/chunked_attn.py` registers a `sdpa` replacement in `ALL_ATTENTION_FUNCTIONS["sdpa"]`. For prefill with Lq above 8192 it loops over query blocks of 256 and calls F.scaled_dot_product_attention for each block with the matching slice of the causal mask. A score block is 12×256×L, which is 245 MB at L=20k. The math is the same and there are no new dependencies. Flags: `--chunked-attention` and `--chunk-size 256`. PLAIN_LIMIT 8192 is a module constant. run_config records both flags.

Bug found after 5 h of running, v1, commit 66b3b01: the function always called repeat_kv, so decode steps copied about 1 GB of KV per token at 6k context, roughly 1 h per article. Stock sdpa passes enable_gqa=True when the mask is None and copies nothing. Fix in commit 0571e77: delegate q_length ≤ 8192 (decode and short prompts) to `transformers.integrations.sdpa_attention.sdpa_attention_forward`, and block only the long prefills.

v1 (arch-b-full-chunked) ran for about 5.7 h and produced 84/84 parse errors. It also passed `is_causal=True` at q_length=1. Torch aligns causal masks upper-left, so the single decode query saw only key 0. v2 (arch-b-full-chunked-v2, code7, commit 0571e77) fixes both bugs.

v2 results, official composite:

- 20k forward: OK, 9.81 GB peak, 72.5 s
- uncapped whole article, epoch3, guard 8: 67.13 (parse errors 6/84; conditions 51.9, study_type 80.4, sex 79.7, ages 69.0/63.1, eligibility 58.7)
- uncapped whole article with rp1.05: 62.93 (parse errors 8)
- The best result remains 67.52 from retrieved context, epoch3, guard 8 and rp1.05. Uncapped whole article is 0.4 behind. The capped version scored 65.0.
