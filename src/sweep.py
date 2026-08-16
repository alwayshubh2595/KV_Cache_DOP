"""Phase 2 layer sweep + Phase 3 residual-stream control (plan §4).

For every valid pair, every layer, every condition:
    K_only / V_only / both   -> KV-cache patch at the entity span
    residual                 -> standard activation patch at the same span

Writes one long-format record per (pair, layer, condition) to
results/sweep.json, plus results/summary.json with per-condition means and
95% CIs over pairs.

    python src/sweep.py --pairs data/pairs_valid.json --out results/sweep.json
"""

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_utils import DEFAULT_MODEL, load  # noqa: E402
from patch import CONDITIONS, Patcher, metrics_dict  # noqa: E402

ALL_CONDITIONS = CONDITIONS + ("residual", "residual_scoped")


def summarize(records):
    """Mean and 95% CI over pairs, per (condition, layer, metric)."""
    buckets = defaultdict(list)
    for r in records:
        buckets[(r["condition"], r["layer"])].append(r)

    out = []
    for (cond, layer), rs in sorted(buckets.items()):
        row = dict(condition=cond, layer=layer, n=len(rs))
        for metric in ("delta_logit_diff", "logit_diff", "kl"):
            xs = [r[metric] for r in rs]
            mean = sum(xs) / len(xs)
            if len(xs) > 1:
                var = sum((x - mean) ** 2 for x in xs) / (len(xs) - 1)
                ci = 1.96 * math.sqrt(var / len(xs))
            else:
                ci = 0.0
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci95"] = ci
        row["flip_rate"] = sum(r["flipped"] for r in rs) / len(rs)
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--pairs", default="data/pairs_valid.json")
    ap.add_argument("--out", default="results/sweep.json")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--conditions", nargs="+", default=list(ALL_CONDITIONS))
    args = ap.parse_args()

    model, tok = load(args.model)
    patcher = Patcher(model, tok)
    pairs = json.loads(Path(args.pairs).read_text())[: args.limit]
    n_layers = model.config.num_hidden_layers

    records, t0 = [], time.time()
    for i, pair in enumerate(pairs):
        ctx = patcher.prepare(pair)
        for layer in range(n_layers):
            for cond in args.conditions:
                if cond == "residual":
                    m = patcher.patch_residual(ctx, layer)
                elif cond == "residual_scoped":
                    m = patcher.patch_residual_scoped(ctx, layer)
                else:
                    m = patcher.patch_layer(ctx, layer, cond)
                records.append(dict(pair_idx=i, relation=pair["relation"],
                                    layer=layer, condition=cond,
                                    **metrics_dict(m)))
        done = i + 1
        rate = (time.time() - t0) / done
        print(f"pair {done}/{len(pairs)}  {rate:.1f}s/pair  "
              f"eta {rate * (len(pairs) - done) / 60:.1f}min", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records))
    summary = summarize(records)
    Path(out.parent / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {len(records)} records -> {out}")
    print(f"wrote summary -> {out.parent / 'summary.json'}")

    for cond in args.conditions:
        rows = [r for r in summary if r["condition"] == cond]
        peak = max(rows, key=lambda r: r["delta_logit_diff_mean"])
        print(f"  {cond:9s} peak layer {peak['layer']:2d}  "
              f"dLD {peak['delta_logit_diff_mean']:+6.2f} "
              f"± {peak['delta_logit_diff_ci95']:.2f}  "
              f"flip {peak['flip_rate']:.2f}")


if __name__ == "__main__":
    main()
