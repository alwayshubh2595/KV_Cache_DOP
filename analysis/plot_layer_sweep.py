"""The Phase 2 deliverable: effect size vs layer, one curve per condition.

    python analysis/plot_layer_sweep.py --summary results/summary.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# categorical slots 1,2,3,7 of the validated reference palette (light mode)
COLORS = {
    "K_only":   "#2a78d6",
    "V_only":   "#eb6834",
    "both":     "#1baf7a",
    "residual": "#4a3aa7",
    "residual_scoped": "#e34948",
}
LABELS = {
    "K_only": "K only (addressing)",
    "V_only": "V only (payload)",
    "both": "K and V",
    "residual": "residual stream (full reach)",
    "residual_scoped": "residual stream (scope-matched)",
}
ORDER = ["K_only", "V_only", "both", "residual", "residual_scoped"]

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e3e2df"


def _panel(ax, rows_by_cond, metric, ylabel, title, conds=None, label_dy=6):
    ax.set_facecolor(SURFACE)
    ax.axhline(0, color=GRID, lw=1, zorder=1)
    for cond in (conds or ORDER):
        rows = rows_by_cond.get(cond)
        if not rows:
            continue
        xs = [r["layer"] for r in rows]
        ys = [r[f"{metric}_mean"] for r in rows]
        cis = [r[f"{metric}_ci95"] for r in rows]
        c = COLORS[cond]
        ax.fill_between(xs, [y - e for y, e in zip(ys, cis)],
                        [y + e for y, e in zip(ys, cis)],
                        color=c, alpha=0.15, lw=0, zorder=2)
        ax.plot(xs, ys, color=c, lw=2, zorder=3, solid_capstyle="round")
        # direct label at the peak (relief for low-contrast slots)
        pk = max(range(len(ys)), key=lambda i: ys[i])
        ha = "right" if xs[pk] > 0.7 * max(xs) else "left"
        ax.annotate(LABELS[cond], (xs[pk], ys[pk]),
                    textcoords="offset points",
                    xytext=(-6 if ha == "right" else 6, label_dy), ha=ha,
                    color=INK, fontsize=8.5, zorder=4)
        ax.plot([xs[pk]], [ys[pk]], "o", ms=5, color=c,
                mec=SURFACE, mew=2, zorder=5)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=11, loc="left", pad=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/summary.json")
    ap.add_argument("--out", default="results/layer_sweep.png")
    args = ap.parse_args()

    summary = json.loads(Path(args.summary).read_text())
    rows_by_cond = defaultdict(list)
    for r in summary:
        rows_by_cond[r["condition"]].append(r)
    for rows in rows_by_cond.values():
        rows.sort(key=lambda r: r["layer"])
    n = summary[0]["n"]

    # The residual control operates on a ~5x larger scale and has strictly more
    # causal reach (see NOTES.md), so it gets its own panel rather than a second
    # y-axis. Panels are stacked and share x, so peak positions stay comparable.
    kv = ["K_only", "V_only", "both"]
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 9), sharex=True,
                             gridspec_kw=dict(height_ratios=[2, 1.1, 1.3],
                                              hspace=0.3))
    fig.patch.set_facecolor(SURFACE)

    _panel(axes[0], rows_by_cond, "delta_logit_diff",
           "Δ logit diff  (patched − clean)",
           "KV-cache patch — effect of patching one layer's entity-span cache",
           conds=kv)
    _panel(axes[1], rows_by_cond, "kl", "KL(patched ‖ clean), nats", "",
           conds=kv)
    _panel(axes[2], rows_by_cond, "delta_logit_diff",
           "Δ logit diff  (patched − clean)",
           "Residual-stream control, full vs scope-matched reach — note the y-scale",
           conds=["residual", "residual_scoped"], label_dy=-16)
    axes[2].set_xlabel("layer patched", color=INK_2, fontsize=9)

    fig.text(0.5, 0.045,
             f"mean over {n} counterfactual pairs, shaded band = 95% CI. "
             "Qwen3-0.6B, fp32. Higher = more of the counterfactual fact recovered.\n"
             "The scope-matched control restricts the residual patch to the KV "
             "patch's causal reach (final token only); it costs ~12% of the "
             "effect, so reach\nis not what separates the two. The remaining gap "
             "is multi-layer propagation at the patched position.",
             ha="center", color=INK_2, fontsize=8)

    fig.savefig(args.out, dpi=180, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {args.out}")

    # a table view is required alongside the low-contrast slots
    csv = Path(args.out).with_suffix(".csv")
    with csv.open("w") as f:
        f.write("condition,layer,n,delta_logit_diff_mean,delta_logit_diff_ci95,"
                "kl_mean,kl_ci95,flip_rate\n")
        for cond in ORDER:
            for r in rows_by_cond.get(cond, []):
                f.write(f"{cond},{r['layer']},{r['n']},"
                        f"{r['delta_logit_diff_mean']:.4f},"
                        f"{r['delta_logit_diff_ci95']:.4f},"
                        f"{r['kl_mean']:.4f},{r['kl_ci95']:.4f},"
                        f"{r['flip_rate']:.4f}\n")
    print(f"wrote {csv}")


if __name__ == "__main__":
    main()
