"""Query-blocked (chunked) SDPA attention for long prompts on memory-limited GPUs.

The default `sdpa` path materialises the full (L x L) score matrix: on a T4
(15.6 GB) an fp32 scores matrix for L=14.5k is ~9.4 GB, so prompts above ~8k
tokens OOM with the math kernel (torch builds without sm75 mem-efficient
kernels reject SDPBackend.EFFICIENT_ATTENTION with "No available kernel").

This keeps the stock implementation for everything that already fits
(decode steps and prompts <= PLAIN_LIMIT) -- those paths use torch's
`enable_gqa=True` and copy no KV -- and only blocks the queries for long
prefills:

    scores block = (heads x CHUNK x L) instead of (heads x L x L)

Peak scores memory for L=20k, CHUNK=256, 12 heads, fp32:
12 * 256 * 20000 * 4 B = 245 MB per block.

Do NOT call repeat_kv unconditionally: during decode the stock path passes
enable_gqa=True and copies nothing; repeating KV on every decode step costs
~1 GB of copies per token at a 6k context (hours per article).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers.integrations.sdpa_attention import sdpa_attention_forward as _orig_sdpa

CHUNK = 256
PLAIN_LIMIT = 8192


def _repeat_kv(x: torch.Tensor, n: int) -> torch.Tensor:
    if n == 1:
        return x
    b, h, l, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n, l, d).reshape(b, h * n, l, d)


def chunked_sdpa_attention_forward(
    module,
    query,
    key,
    value,
    attention_mask,
    dropout: float = 0.0,
    scaling=None,
    is_causal=None,
    **kwargs,
):
    """Drop-in replacement for transformers' sdpa_attention_forward."""
    if query.shape[2] <= PLAIN_LIMIT:
        # decode steps and short prompts: stock path (enable_gqa, no KV copies)
        return _orig_sdpa(module, query, key, value, attention_mask,
                          dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs)

    n_rep = getattr(module, "num_key_value_groups", 1)
    key = _repeat_kv(key, n_rep)
    value = _repeat_kv(value, n_rep)

    b, h, lq, d = query.shape
    lk = key.shape[2]

    outs = []
    dev = query.device
    for s in range(0, lq, CHUNK):
        e = min(s + CHUNK, lq)
        q = query[:, :, s:e]
        if attention_mask is not None:
            m = attention_mask
            if m.dim() == 4:
                m = m[..., s:e, :]
            elif m.dim() == 2:
                qpos = torch.arange(s, e, device=dev)[:, None]
                kpos = torch.arange(lk, device=dev)[None, :]
                m = m[:, None, None, :].to(torch.bool) & (kpos <= qpos)
            else:
                raise ValueError(f"unsupported attention_mask shape {tuple(m.shape)}")
            o = F.scaled_dot_product_attention(q, key, value, attn_mask=m, dropout_p=dropout,
                                               scale=scaling, is_causal=False)
        else:
            qpos = torch.arange(s, e, device=dev)[:, None]
            kpos = torch.arange(lk, device=dev)[None, :]
            o = F.scaled_dot_product_attention(q, key, value, attn_mask=(kpos <= qpos),
                                               dropout_p=dropout, scale=scaling, is_causal=False)
        outs.append(o)
    out = torch.cat(outs, dim=2)
    return out.transpose(1, 2).contiguous(), None


def install_chunked_sdpa(chunk: int = 256, plain_limit: int = 8192) -> None:
    """Register the chunked implementation as the `sdpa` attention backend."""
    global CHUNK, PLAIN_LIMIT
    CHUNK = int(chunk)
    PLAIN_LIMIT = int(plain_limit)
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS["sdpa"] = chunked_sdpa_attention_forward
