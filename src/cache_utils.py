"""Extract / modify / reinject past_key_values.

Everything version-fragile about the cache (plan §2.3) is isolated here.
`describe_cache` prints the real shapes once so nothing is indexed on faith.
"""

from __future__ import annotations

import torch
from transformers import DynamicCache


def _layers(cache):
    """Return [(k, v), ...] per layer for either cache container type."""
    if isinstance(cache, tuple):
        return [(k, v) for k, v in cache]
    if hasattr(cache, "layers"):  # transformers >= 4.54
        return [(l.keys, l.values) for l in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))  # legacy DynamicCache


def cache_to_tensors(cache):
    """Detached copy of a cache as a list of (k, v) tensors [B, H_kv, T, D]."""
    return [(k.detach().clone(), v.detach().clone()) for k, v in _layers(cache)]


def tensors_to_cache(kv):
    """Rebuild a DynamicCache from a list of (k, v) tensors."""
    cache = DynamicCache()
    for layer_idx, (k, v) in enumerate(kv):
        cache.update(k.clone(), v.clone(), layer_idx)
    return cache


def patch_kv(kv_dst, kv_src, layer, span, mode):
    """Copy K and/or V from src into a *copy* of dst, at one layer and span.

    mode: "K_only" | "V_only" | "both"
    span: (start, end) token indices, half-open, in cache/sequence positions.
          Both caches must be position-aligned (plan §2.1) — K carries RoPE.
    """
    assert mode in ("K_only", "V_only", "both"), mode
    s, e = span
    out = [(k.clone(), v.clone()) for k, v in kv_dst]
    k_dst, v_dst = out[layer]
    k_src, v_src = kv_src[layer]
    assert k_dst.shape == k_src.shape, (k_dst.shape, k_src.shape)
    if mode in ("K_only", "both"):
        k_dst[:, :, s:e, :] = k_src[:, :, s:e, :]
    if mode in ("V_only", "both"):
        v_dst[:, :, s:e, :] = v_src[:, :, s:e, :]
    out[layer] = (k_dst, v_dst)
    return out


def patch_kv_all_layers(kv_dst, kv_src, span, mode):
    """Phase 1 sanity check: patch every layer at once."""
    out = kv_dst
    for layer in range(len(kv_dst)):
        out = patch_kv(out, kv_src, layer, span, mode)
    return out


@torch.no_grad()
def prefix_cache(model, input_ids):
    """Run all but the last token, returning (kv tensors, last_token_ids)."""
    prefix, last = input_ids[:, :-1], input_ids[:, -1:]
    out = model(prefix, use_cache=True)
    return cache_to_tensors(out.past_key_values), last


@torch.no_grad()
def logits_from_cache(model, kv, last_token_ids):
    """Next-token logits for the final token, reading a (possibly patched) cache."""
    cache = tensors_to_cache(kv)
    seq_len = kv[0][0].shape[2]
    pos = torch.arange(seq_len, seq_len + last_token_ids.shape[1])[None, :]
    out = model(last_token_ids, past_key_values=cache, use_cache=True,
                cache_position=pos[0])
    return out.logits[0, -1].float()


def describe_cache(kv, config):
    n_layers = len(kv)
    k, v = kv[0]
    return (
        f"cache: {n_layers} layers, K {tuple(k.shape)} V {tuple(v.shape)} "
        f"[B, H_kv, T, D] | config: n_heads={config.num_attention_heads} "
        f"n_kv_heads={config.num_key_value_heads} "
        f"group={config.num_attention_heads // config.num_key_value_heads} "
        f"(GQA, plan §2.2)"
    )
