"""A single patching run -> metrics. Also the residual-stream control (Phase 3).

Protocol (KV patching):
  1. cache_A  = prefix cache of prompt_a   (all but final token)
     cache_B  = prefix cache of prompt_b
  2. copy K and/or V from cache_B into cache_A at (layer, entity span)
  3. forward the final token against the patched cache -> next-token logits

The clean reference is the same forward against the *unpatched* cache_A, so
every metric isolates the patch.

Protocol (residual control):
  full forward of prompt_a with a hook at layer L that overwrites the hidden
  states at the entity span with prompt_b's. NOTE the asymmetry: a residual
  patch propagates to prompt_a's *later prompt tokens* too, whereas the KV
  patch only reaches the final token. This is logged in NOTES.md and must be
  stated when comparing the two curves.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import torch
import torch.nn.functional as F

from cache_utils import (cache_to_tensors, logits_from_cache, patch_kv,
                         patch_kv_all_layers, prefix_cache)

CONDITIONS = ("K_only", "V_only", "both")


@dataclass
class Metrics:
    kl: float           # KL(p_patched || p_clean), nats
    logit_diff: float   # logit(b) - logit(a) under the patch
    logit_diff_clean: float
    delta_logit_diff: float  # patched - clean; the primary effect size
    flipped: bool       # argmax == entity_b
    top1: str


def compute_metrics(logits_patched, logits_clean, tok_a, tok_b, tokenizer):
    p_patched = F.log_softmax(logits_patched, dim=-1)
    p_clean = F.log_softmax(logits_clean, dim=-1)
    kl = torch.sum(p_patched.exp() * (p_patched - p_clean)).item()
    ld = (logits_patched[tok_b] - logits_patched[tok_a]).item()
    ld_clean = (logits_clean[tok_b] - logits_clean[tok_a]).item()
    top1 = int(logits_patched.argmax())
    return Metrics(
        kl=kl, logit_diff=ld, logit_diff_clean=ld_clean,
        delta_logit_diff=ld - ld_clean, flipped=top1 == tok_b,
        top1=tokenizer.decode([top1]),
    )


class Patcher:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tok = tokenizer
        self.n_layers = model.config.num_hidden_layers

    # ---------- shared prep ----------

    def prepare(self, pair):
        """Tokenize a pair and cache both prefixes. Returns a context dict."""
        ids_a = self.tok(pair["prompt_a"], return_tensors="pt").input_ids
        ids_b = self.tok(pair["prompt_b"], return_tensors="pt").input_ids
        assert ids_a.shape == ids_b.shape, "pair not token-length matched"
        span = tuple(pair["entity_token_span"])
        # add_special_tokens can shift indices relative to build_pairs.py
        offset = ids_a.shape[1] - len(
            self.tok(pair["prompt_a"], add_special_tokens=False).input_ids)
        span = (span[0] + offset, span[1] + offset)
        assert span[1] <= ids_a.shape[1] - 1, "span must lie inside the prefix"
        assert (ids_a[0, span[0]:span[1]] != ids_b[0, span[0]:span[1]]).all()

        kv_a, last_a = prefix_cache(self.model, ids_a)
        kv_b, _ = prefix_cache(self.model, ids_b)
        tok_a = self.tok(pair["entity_a"], add_special_tokens=False).input_ids[0]
        tok_b = self.tok(pair["entity_b"], add_special_tokens=False).input_ids[0]
        clean = logits_from_cache(self.model, kv_a, last_a)
        return dict(ids_a=ids_a, ids_b=ids_b, span=span, kv_a=kv_a, kv_b=kv_b,
                    last_a=last_a, tok_a=tok_a, tok_b=tok_b, clean=clean)

    def _metrics(self, logits, ctx):
        return compute_metrics(logits, ctx["clean"], ctx["tok_a"], ctx["tok_b"],
                               self.tok)

    # ---------- Phase 1 ----------

    def patch_all_layers(self, ctx, mode="both"):
        kv = patch_kv_all_layers(ctx["kv_a"], ctx["kv_b"], ctx["span"], mode)
        return self._metrics(logits_from_cache(self.model, kv, ctx["last_a"]), ctx)

    # ---------- Phase 2 ----------

    def patch_layer(self, ctx, layer, mode):
        kv = patch_kv(ctx["kv_a"], ctx["kv_b"], layer, ctx["span"], mode)
        return self._metrics(logits_from_cache(self.model, kv, ctx["last_a"]), ctx)

    # ---------- Phase 3 ----------

    @torch.no_grad()
    def _hidden_states(self, ids):
        out = self.model(ids, output_hidden_states=True, use_cache=False)
        return out.hidden_states  # tuple len n_layers+1, [0] = embeddings

    @torch.no_grad()
    def patch_residual(self, ctx, layer):
        """Standard activation patching: replace the residual stream at the
        entity span, at the *output* of `layer`, with prompt_b's."""
        s, e = ctx["span"]
        if "hs_b" not in ctx:  # computed once per pair, reused across layers
            ctx["hs_b"] = self._hidden_states(ctx["ids_b"])
        hs_b = ctx["hs_b"][layer + 1]
        block = self.model.model.layers[layer]

        def hook(mod, args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            hidden = hidden.clone()
            hidden[:, s:e, :] = hs_b[:, s:e, :]
            return (hidden,) + output[1:] if isinstance(output, tuple) else hidden

        h = block.register_forward_hook(hook)
        try:
            logits = self.model(ctx["ids_a"], use_cache=False).logits[0, -1].float()
        finally:
            h.remove()
        # clean reference here is the full-forward clean, identical to the
        # cache-based one up to numerics; reuse ctx["clean"] for comparability
        return self._metrics(logits, ctx)


    @torch.no_grad()
    def patch_residual_scoped(self, ctx, layer):
        """Scope-matched residual control.

        The plain residual patch is not a fair comparison to a KV patch: it
        reaches every later prompt token, while the KV patch only reaches the
        final one. This version restricts the residual patch to the KV patch's
        causal reach, while keeping what makes it a *residual* patch (the
        perturbation propagates through all remaining layers at the patched
        position, rather than being confined to one layer's K/V).

        Procedure, for a patch at the output of block `layer`:
          1. take prompt_a's unpatched prefix cache, truncated to positions
             before the entity span
          2. re-run blocks layer+1..end for the entity position ALONE, starting
             from prompt_b's residual there, attending to that truncated cache
          3. splice the resulting K/V into prompt_a's cache at those layers
          4. forward the final token

        Prompt_a's intermediate tokens keep their original activations, exactly
        as under a KV patch, so only the final token is influenced.
        """
        s, e = ctx["span"]
        n_layers = self.n_layers
        if layer + 1 >= n_layers:
            # nothing left to recompute; the patch cannot reach the final token
            return self._metrics(ctx["clean"], ctx)

        if "hs_b" not in ctx:
            ctx["hs_b"] = self._hidden_states(ctx["ids_b"])
        kv_a = ctx["kv_a"]
        device = ctx["ids_a"].device

        # context for the entity position: everything strictly before it, which
        # is identical in both prompts and therefore unaffected by the patch
        trunc = [(k[:, :, :s, :].clone(), v[:, :, :s, :].clone()) for k, v in kv_a]
        from cache_utils import tensors_to_cache
        cache = tensors_to_cache(trunc)

        hidden = ctx["hs_b"][layer + 1][:, s:e, :].clone()
        pos_ids = torch.arange(s, e, device=device)[None, :]
        pos_emb = self.model.model.rotary_emb(hidden, pos_ids)

        for li in range(layer + 1, n_layers):
            hidden = self.model.model.layers[li](
                hidden, attention_mask=None, position_ids=pos_ids,
                past_key_values=cache, use_cache=True,
                cache_position=pos_ids[0], position_embeddings=pos_emb)
            if isinstance(hidden, tuple):
                hidden = hidden[0]

        # splice the recomputed entity-position K/V into prompt_a's cache
        from cache_utils import _layers
        new = _layers(cache)
        kv = [(k.clone(), v.clone()) for k, v in kv_a]
        for li in range(layer + 1, n_layers):
            k_new, v_new = new[li]
            kv[li][0][:, :, s:e, :] = k_new[:, :, s:e, :]
            kv[li][1][:, :, s:e, :] = v_new[:, :, s:e, :]

        from cache_utils import logits_from_cache
        return self._metrics(logits_from_cache(self.model, kv, ctx["last_a"]), ctx)


def metrics_dict(m: Metrics):
    return asdict(m)
