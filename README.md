# KV Patching — does K/V separation dissociate retrieval from content?

Implementation of `kv_patching_experiment_plan_1.md`.

**H1**: K-only and V-only patching effect curves peak at different layers.
**H0**: they overlap, and K/V separation carries no information over patching both.

Model `Qwen/Qwen3-0.6B`, fp32, CPU. 28 layers, 16 query heads, 8 KV heads.

## Run it

```bash
python3 -m venv --system-site-packages .venv     # torch comes from the system
.venv/bin/pip install -r requirements.txt

python data/build_pairs.py                       # -> data/pairs.json      (~195)
python src/validate_pairs.py                     # -> data/pairs_valid.json (~126)
python src/phase1_sanity.py                      # Phase 1: must flip
python src/sweep.py --conditions K_only V_only both residual   # ~30 min on CPU
python src/sweep.py --conditions residual_scoped --out results/sweep_scoped.json
python analysis/merge_summary.py                 # combine the shards
python analysis/plot_layer_sweep.py              # -> results/layer_sweep.png
python analysis/hypothesis_test.py               # -> the H1/H0 and Phase 3 calls
```

Phase 4 exists but is gated on Phase 3 clearing:

```bash
python src/phase4_heads.py --layer <peak layer> --condition V_only
```

## What each piece does

| File | Role |
|---|---|
| `data/build_pairs.py` | template-generated counterfactual pairs; token-length + prefix-identity filters (plan §2.1) |
| `src/validate_pairs.py` | model-correctness filter — A must predict entity_a, B entity_b, with margin |
| `src/cache_utils.py` | the only code that touches `past_key_values`; version-fragility isolated here (plan §2.3) |
| `src/patch.py` | one patching run -> metrics; also the residual-stream control |
| `src/phase1_sanity.py` | all-layer patch on a few pairs; prints real cache shapes |
| `src/sweep.py` | Phase 2 layer × condition loop, plus the Phase 3 residual arm |
| `analysis/merge_summary.py` | rebuild summary.json from all sweep shards (sweep.py overwrites it per run) |
| `src/phase4_heads.py` | per-KV-head patching, GQA mapping made explicit (plan §2.2) |
| `analysis/plot_layer_sweep.py` | **the deliverable plot** + a CSV table view |
| `analysis/hypothesis_test.py` | bootstrap over pairs; peak-layer CIs; H0 reject/hold; residual correlation |

## Metrics

Per patch: `KL(patched ‖ clean)`, `logit(entity_b) − logit(entity_a)`, and flip
rate. **Primary effect size is `delta_logit_diff`** — the logit difference under
the patch minus the same quantity in the unpatched run, so it starts at 0 and a
positive value means the counterfactual fact was recovered. Error bars are 95%
CIs over pairs everywhere; there are no single-example claims in this repo.

## Two things a reader must know before trusting the numbers

1. The facts are **stated in context**, not recalled from weights. This isolates
   in-context retrieval and removes model knowledge as a confound, but it is not
   the phenomenon ROME/CounterFact patch.
2. The KV and residual interventions do not have equal causal reach — the KV
   patch only reaches the final token, the residual patch reaches every later
   token too. `residual_scoped` is the scope-matched control that removes this
   asymmetry; it changes the result by ~12% (r = +1.000 with the full-reach
   curve), so the comparison holds. See NOTES.md.

**New here? Read `EXPLAINER.md`** — a full plain-language walkthrough of every
choice and every number. `NOTES.md` has the terse bug log; read it before
extending anything.
