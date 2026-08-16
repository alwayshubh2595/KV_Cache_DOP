"""Turn the sweep into the two decisions the plan asks for.

H1 vs H0 (plan §0): do the K-only and V-only effect curves peak at different
layers? Tested by bootstrapping over *pairs* — resample pairs with replacement,
recompute each condition's mean curve, take the argmax layer, and report the
distribution of (peak_V - peak_K). H0 is rejected if the 95% bootstrap CI of
that difference excludes 0.

Phase 3 (plan §4): does the K/V decomposition say anything the residual patch
does not? Reported as the correlation between each KV curve and the residual
curve, plus the peak-layer offsets.

    python analysis/hypothesis_test.py --sweep results/sweep.json
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def curve(records, cond, n_layers, metric="delta_logit_diff", pair_subset=None):
    sums = [0.0] * n_layers
    counts = [0] * n_layers
    for r in records:
        if r["condition"] != cond:
            continue
        if pair_subset is not None and r["pair_idx"] not in pair_subset:
            continue
        w = 1 if pair_subset is None else pair_subset[r["pair_idx"]]
        sums[r["layer"]] += r[metric] * w
        counts[r["layer"]] += w
    return [s / c if c else 0.0 for s, c in zip(sums, counts)]


def pearson(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = sum((x - ma) ** 2 for x in a) ** 0.5
    db = sum((y - mb) ** 2 for y in b) ** 0.5
    return num / (da * db) if da and db else 0.0


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(q * len(xs))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", nargs="+",
                    default=["results/sweep.json", "results/sweep_scoped.json"])
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default="results/decision.json")
    args = ap.parse_args()

    recs = []
    for f in args.sweep:
        if Path(f).exists():
            recs += json.loads(Path(f).read_text())
    n_layers = max(r["layer"] for r in recs) + 1
    pair_ids = sorted({r["pair_idx"] for r in recs})
    conds = sorted({r["condition"] for r in recs})

    curves = {c: curve(recs, c, n_layers) for c in conds}
    peaks = {c: max(range(n_layers), key=lambda l: curves[c][l]) for c in conds}

    # bootstrap over pairs
    by_cond_pair = defaultdict(lambda: defaultdict(dict))
    for r in recs:
        by_cond_pair[r["condition"]][r["pair_idx"]][r["layer"]] = \
            r["delta_logit_diff"]

    rng = random.Random(0)
    boot = defaultdict(list)
    diffs = []
    for _ in range(args.boot):
        sample = [rng.choice(pair_ids) for _ in pair_ids]
        bpeaks = {}
        for c in conds:
            m = [0.0] * n_layers
            for p in sample:
                d = by_cond_pair[c][p]
                for l in range(n_layers):
                    m[l] += d[l]
            bpeaks[c] = max(range(n_layers), key=lambda l: m[l])
            boot[c].append(bpeaks[c])
        if "K_only" in bpeaks and "V_only" in bpeaks:
            diffs.append(bpeaks["V_only"] - bpeaks["K_only"])

    out = dict(n_pairs=len(pair_ids), n_layers=n_layers, peaks=peaks,
               peak_ci95={c: [pct(boot[c], 0.025), pct(boot[c], 0.975)]
                          for c in conds},
               max_effect={c: max(curves[c]) for c in conds})

    print(f"{len(pair_ids)} pairs, {n_layers} layers, {args.boot} bootstraps\n")
    print("peak layer of the Δlogit-diff curve (95% bootstrap CI over pairs):")
    for c in conds:
        lo, hi = out["peak_ci95"][c]
        print(f"  {c:9s} layer {peaks[c]:2d}  CI [{lo}, {hi}]   "
              f"max effect {max(curves[c]):+6.2f}")

    if diffs:
        lo, hi = pct(diffs, 0.025), pct(diffs, 0.975)
        rejected = not (lo <= 0 <= hi)
        out["peak_diff_V_minus_K"] = dict(
            point=peaks["V_only"] - peaks["K_only"], ci95=[lo, hi],
            h0_rejected=rejected)
        print(f"\nH1 test — peak(V_only) - peak(K_only) = "
              f"{peaks['V_only'] - peaks['K_only']:+d} layers, "
              f"95% CI [{lo:+d}, {hi:+d}]")
        print("  -> " + ("H0 REJECTED: K and V peak at different layers."
                         if rejected else
                         "H0 HOLDS: peaks overlap; K/V separation adds nothing."))

        # An argmax test is only meaningful if the curve has a real peak to
        # find. If one condition is flat within noise, its "peak layer" is the
        # argmax of noise and the CI above is false precision. Check amplitude
        # before believing the timing result.
        print("\nAmplitude check — is each curve distinguishable from flat?")
        out["amplitude"] = {}
        for c in conds:
            if c.startswith("residual"):
                continue
            xs_by_layer = [[by_cond_pair[c][p][l] for p in pair_ids]
                           for l in range(n_layers)]
            peak_vals = xs_by_layer[peaks[c]]
            m = sum(peak_vals) / len(peak_vals)
            var = sum((x - m) ** 2 for x in peak_vals) / (len(peak_vals) - 1)
            ci = 1.96 * (var / len(peak_vals)) ** 0.5
            snr = m / ci if ci else float("inf")
            out["amplitude"][c] = dict(peak_mean=m, ci95=ci, snr=snr)
            print(f"  {c:9s} peak effect {m:+6.3f} ± {ci:.3f}  "
                  f"(mean/CI = {snr:5.1f})")
        amps = out["amplitude"]
        if "K_only" in amps and "V_only" in amps:
            ratio = amps["V_only"]["peak_mean"] / max(
                abs(amps["K_only"]["peak_mean"]), 1e-9)
            print(f"\n  V_only peak is {ratio:.1f}x the K_only peak.")
            if ratio > 5:
                print("  -> The dissociation here is one of MAGNITUDE, not "
                      "timing. Report it that way:\n     V carries the "
                      "counterfactual content; K barely moves the output at "
                      "any layer.\n     The peak-layer difference above is an "
                      "argmax over a near-flat K curve — do\n     not lead "
                      "with it.")

    if "residual" in conds:
        print("\nPhase 3 control — similarity to the residual-stream curve:")
        res = curves["residual"]
        out["corr_with_residual"] = {}
        for c in ("K_only", "V_only", "both", "residual_scoped"):
            if c not in curves:
                continue
            r = pearson(curves[c], res)
            out["corr_with_residual"][c] = r
            print(f"  {c:9s} r = {r:+.3f}   peak offset = "
                  f"{peaks[c] - peaks['residual']:+d} layers")
        print("\n  Read this honestly (plan §4): if every KV curve tracks the "
              "residual\n  curve closely and peaks in the same place, the "
              "decomposition adds nothing.")

    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
