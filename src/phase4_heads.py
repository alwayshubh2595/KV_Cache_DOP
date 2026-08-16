"""Phase 4 — per-head patching, GQA handled explicitly (plan §2.2).

DO NOT RUN THIS BEFORE PHASE 3 CLEARS. It is here so the tooling exists, not
so it gets used early.

The cache has `num_key_value_heads` entries, not `num_attention_heads`. Query
head q reads KV head q // group, where group = n_heads // n_kv_heads. So a
patch to KV head h intervenes on the whole group of query heads
[h*group, (h+1)*group). Head indices in the two spaces are NOT interchangeable.

    python src/phase4_heads.py --layer 20 --condition V_only
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_utils import DEFAULT_MODEL, load  # noqa: E402
from patch import Patcher, metrics_dict  # noqa: E402


def patch_one_head(kv_dst, kv_src, layer, kv_head, span, mode):
    s, e = span
    out = [(k.clone(), v.clone()) for k, v in kv_dst]
    k_dst, v_dst = out[layer]
    k_src, v_src = kv_src[layer]
    if mode in ("K_only", "both"):
        k_dst[:, kv_head, s:e, :] = k_src[:, kv_head, s:e, :]
    if mode in ("V_only", "both"):
        v_dst[:, kv_head, s:e, :] = v_src[:, kv_head, s:e, :]
    out[layer] = (k_dst, v_dst)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--pairs", default="data/pairs_valid.json")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--condition", default="V_only",
                    choices=["K_only", "V_only", "both"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model, tok = load(args.model)
    from cache_utils import logits_from_cache

    cfg = model.config
    n_kv, n_q = cfg.num_key_value_heads, cfg.num_attention_heads
    group = n_q // n_kv
    print(f"GQA: {n_q} query heads, {n_kv} KV heads, group size {group}. "
          f"KV head h serves query heads [h*{group}, (h+1)*{group}).")

    patcher = Patcher(model, tok)
    pairs = json.loads(Path(args.pairs).read_text())[: args.limit]

    records = []
    for i, pair in enumerate(pairs):
        ctx = patcher.prepare(pair)
        for h in range(n_kv):
            kv = patch_one_head(ctx["kv_a"], ctx["kv_b"], args.layer, h,
                                ctx["span"], args.condition)
            m = patcher._metrics(
                logits_from_cache(model, kv, ctx["last_a"]), ctx)
            records.append(dict(pair_idx=i, kv_head=h,
                                query_heads=[h * group, (h + 1) * group],
                                layer=args.layer, condition=args.condition,
                                **metrics_dict(m)))
        print(f"pair {i + 1}/{len(pairs)}", flush=True)

    means = {h: sum(r["delta_logit_diff"] for r in records if r["kv_head"] == h)
                / len(pairs) for h in range(n_kv)}
    print(f"\nmean Δlogit-diff by KV head (layer {args.layer}, {args.condition}):")
    for h, v in sorted(means.items(), key=lambda kv: -kv[1]):
        print(f"  KV head {h} (q heads {h * group}-{(h + 1) * group - 1}): {v:+7.3f}")

    out = args.out or f"results/heads_L{args.layer}_{args.condition}.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(records))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
