"""Query-blocked (chunked) SDPA attention for long prompts on memory-limited GPUs.

The default `sdpa` path materialises the full (L x L) score matrix: on a T4
(15.6 GB) an fp32 scores matrix for L=14.5k is ~9.4 GB, so prompts above ~8k
tokens OOM with the math kernel (torch builds without sm75 mem-efficient
kernels reject SDPBackend.EFFICIENT_ATTENTION with "No available kernel").

This implementation keeps exact attention math but processes queries in blocks
of CHUNK tokens, so the biggest tensor is (heads x CHUNK x L) instead of
(heads x L x L). Peak scores memory for L=20k, CHUNK=256, 12 heads, fp32:
12 * 256 * 20000 * 4 B = 245 MB per block.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

CHUNK = 256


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
    n_rep = getattr(module, "num_key_value_groups", 1)
    key = _repeat_kv(key, n_rep)
    value = _repeat_kv(value, n_rep)

    b, h, lq, d = query.shape
    lk = key.shape[2]
    causal_arg = is_causal if is_causal is not None else getattr(module, "is_causal", True)

    small = lq <= CHUNK
    if small or (attention_mask is None and not causal_arg):
        out = F.scaled_dot_product_attention(
            query, key, value,
            attn_mask=attention_mask,
            dropout_p=dropout,
            scale=scaling,
            is_causal=bool(causal_arg) if attention_mask is None else False,
        )
        return out.transpose(1, 2).contiguous(), None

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


def install_chunked_sdpa(chunk: int = 256) -> None:
    """Register the chunked implementation as the `sdpa` attention backend."""
    global CHUNK
    CHUNK = int(chunk)
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS["sdpa"] = chunked_sdpa_attention_forward
