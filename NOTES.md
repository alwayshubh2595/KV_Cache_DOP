# NOTES

Log every surprise, including bugs. Newest at the bottom.

## Environment

- CPU only (no CUDA, no MPS), fp32, `attn_implementation="eager"`.
- transformers 4.57.1 / torch 2.12.1. Cache is a `DynamicCache` whose per-layer
  tensors live at `cache.layers[i].keys / .values` — the old
  `key_cache`/`value_cache` lists are still there but deprecated.
  `cache_utils._layers` handles all three shapes; nothing else in the repo
  touches the cache container directly.
- Real shapes, printed once before anything was indexed (plan §2.3):
  `K (1, 8, T, 128)`, i.e. `[batch, n_kv_heads, seq, head_dim]` — 8 KV heads,
  not 16. Qwen3-0.6B: 28 layers, 16 query heads, 8 KV heads, group size 2.

## Data

- Pairs are template-generated rather than CounterFact-derived. The fact is
  *stated in context*, so the model does not need to know it — it needs to read
  it back. This deliberately removes model-knowledge as a confound, at the cost
  of studying in-context retrieval rather than parametric recall. Worth stating
  plainly in any writeup: **this is not the same phenomenon ROME patches.**
- Objects are filtered to single-token (with leading space), so the differing
  span is exactly 1 token and the answer is one argmax. Token-length match
  (plan §2.1) is therefore trivially satisfied — the assertions still run.
- The plan predicted 40–60% loss to the token-length filter. That is not what
  happened here: the length filter dropped nothing (single-token objects by
  construction), and the loss came almost entirely from the *model-correctness*
  filter instead. 195 candidates -> 126 valid (65%).

## Bug / surprise log

1. **Determiner leakage killed 7 of 15 relations.** First pass kept only
   64/195 pairs. The failures were not knowledge failures — the model wanted to
   emit ` the` or ` a` where the query sentence ended. E.g. "Employees of X
   report to an office in" -> ` the`. Rewriting the query to end on "in the city
   of" moved company_hq from 0/13 to 11/13 and country_capital from 0/13 to
   13/13, taking the set to 126/195. **If a pair "fails", check whether the
   prompt has a determiner slot before concluding the model doesn't know it.**
2. **Position offset from special tokens.** `build_pairs.py` computes the entity
   span with `add_special_tokens=False`; `Patcher.prepare` tokenizes with
   specials on. The span is re-offset there and asserted to actually differ
   between the two prompts. Without that, patching silently hits the wrong
   position — and because a wrong-position patch still produces a plausible
   nonzero effect, it would never have looked like a bug.

## Protocol asymmetry — read before comparing KV to residual

The two interventions do not reach the same set of tokens:

- **KV patch**: prompt_a's prefix is cached, K and/or V at the entity span are
  overwritten with prompt_b's, then only the *final* token is forwarded. The
  patch therefore only influences the final token's attention. Prompt_a's
  intermediate tokens keep their original activations.
- **Residual patch**: a full forward of prompt_a with the hidden state at the
  entity span replaced at layer L. This propagates to *every later prompt
  token* as well as the final one.

So the residual control has strictly more causal reach. It is expected to look
stronger; that alone is not evidence that the KV decomposition is uninformative.
The question that matters (Phase 3) is whether the *shape* of the K and V curves
carries information the residual curve doesn't — peak location and the K/V split
— not whether the residual patch has a bigger effect.

## Phase 1 result

All-layer patch at the single-token entity span flips the argmax on some pairs
and produces large positive Δlogit-diff on all three shown. Immediately visible
and not predicted by the plan: **V_only ≈ both >> K_only**, with K_only
sometimes slightly *negative*. If that survives the full sweep it is the
headline, and it is a partial answer to H1 before the layer sweep even runs.

## Phase 2 + 3 result (126 pairs × 28 layers × 4 conditions = 14,112 patches)

| condition | peak layer | peak Δlogit-diff | flip rate at peak |
|---|---|---|---|
| K_only | 24 | +0.11 ± 0.06 | 0.00 |
| V_only | 20 | +2.44 ± 0.32 | 0.03 |
| both | 25 | +3.20 ± 0.27 | 0.02 |
| residual (control) | 1 | +13.59 ± 0.72 | 0.98 |

**The Phase 1 observation held.** V-only recovers ~22x more of the
counterfactual fact than K-only, at every layer where anything happens at all.

**Do not lead with the peak-layer result.** The bootstrap says
peak(V) − peak(K) = −4 layers with a 95% CI of [−4, −4], which formally rejects
H0. That CI is false precision: the K-only curve is essentially flat (peak
+0.113 with a CI of ±0.056 — mean/CI ≈ 2, versus 7.8 for V), so its "peak
layer" is an argmax over noise. Bootstrapping an argmax of a flat curve gives a
tight CI on a meaningless quantity. `analysis/hypothesis_test.py` now prints an
amplitude check next to the timing test for exactly this reason.

The honest statement: **K and V dissociate by magnitude, not by timing.** The
addressing pathway, patched alone at the entity position, barely moves the
output at any layer; the payload pathway carries nearly all of it. That is a
real dissociation and it is the finding — it just isn't the one H1 was written
to detect.

Two structural features worth noting:

- **KV effects are confined to layers 19–27** and zero before that. Nothing
  happens in the first two-thirds of the network. This makes sense given the
  protocol: only the final token is forwarded, so an early-layer cache patch has
  to survive many layers of the *unpatched* prefix representation to matter.
- **The KV effects switch on exactly where the residual control switches off.**
  Residual patching sits at ceiling (~+13.6, 98% flip) from layer 0 to 19, then
  collapses to zero by layer 26. The KV curves are flat until 19 and peak at
  20–25. The correlations are negative for V_only (r = −0.44) and both
  (r = −0.66) — the KV decomposition is *not* tracking the residual curve.

### The scope-matched control (run after the caveat below was raised)

`Patcher.patch_residual_scoped` restricts the residual patch to exactly the KV
patch's causal reach, while keeping what makes it a residual patch:

1. take prompt_a's unpatched prefix cache, truncated to positions before the span
2. re-run blocks L+1..end **for the entity position alone**, starting from
   prompt_b's residual there, attending to that truncated cache
3. splice the resulting K/V back into prompt_a's cache at those layers
4. forward the final token

Prompt_a's intermediate tokens keep their original activations, so only the
final token is influenced — same as under a KV patch.

**Correctness check that made this trustworthy:** feeding prompt_a's *own*
hidden states through the same recomputation path must be an exact no-op. It
is — max |Δlogit-diff| = 5.7e-6 across layers, i.e. fp32 rounding. Without that
test there would be no way to tell a real effect from a bug in the manual
block-by-block re-run (rotary embeddings, cache_position, and the truncated
attention context are all easy to get subtly wrong here).

**Result: the caveat does not hold.**

| | peak Δlogit-diff | flip rate |
|---|---|---|
| residual, full reach | +13.59 ± 0.72 | 0.98 |
| residual, scope-matched | +11.97 ± 0.71 | 0.87 |

Removing the extra reach costs ~12% of the effect, and the two curves are
correlated at **r = +1.000** — same shape, same peak, same collapse at layers
19–26. So the residual control's dominance over KV patching was *not* an
artifact of it touching more tokens. That conclusion is now on solid ground
rather than resting on an unfair comparison.

What this relocates the explanation to: the remaining ~4x gap between the
residual control (+12) and the best KV patch (+3.2) is **multi-layer
propagation at the patched position**. A residual patch at layer L perturbs
that position's representation for every layer above L; a KV patch at layer L
touches one layer's cache. The natural next control is a *cumulative* KV patch
(layers L..end at once), which would make the two comparable on that axis too.
That is a better use of time than Phase 4.

### Phase 3 call: proceed, with a caveat

The residual control does not explain the KV result — the curves are
anticorrelated, peak 19–24 layers apart, and the K/V split is invisible to
residual patching by construction. That clears the plan's stated bar.

**The caveat was raised, then tested, and it did not survive** — see the
scope-matched control section above. Restricting the residual patch to the KV
patch's causal reach changes the effect by ~12% and the curve shape not at all
(r = +1.000). The Phase 3 verdict stands without that asterisk.

The live question it left behind is different: the residual/KV gap is about
multi-layer propagation, not reach, so a cumulative KV patch (layers L..end)
is the next control to run.

### Other things that would strengthen this before Phase 4

- Single-token entity spans only. Multi-token facts may behave differently —
  K might matter more when the span has internal structure to address into.
- Facts are in-context, not parametric. Whether the K/V asymmetry survives on
  CounterFact-style parametric recall is untested and is the obvious next study.
- Flip rates for KV patching are near zero (0.02–0.03) even at peak. The effect
  is real in logit terms but rarely large enough to change the argmax. Report
  Δlogit-diff, not flip rate, as the headline for this model.
