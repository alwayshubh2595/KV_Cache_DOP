"""Rebuild results/summary.json from every sweep shard.

sweep.py writes summary.json for whatever conditions it was asked to run, so a
follow-up run with --conditions overwrites it. This merges the shards back.

    python analysis/merge_summary.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sweep import summarize  # noqa: E402

SHARDS = ["results/sweep.json", "results/sweep_scoped.json"]


def main():
    recs = []
    for f in SHARDS:
        if Path(f).exists():
            recs += json.loads(Path(f).read_text())
            print(f"  + {f}")
    summary = summarize(recs)
    Path("results/summary.json").write_text(json.dumps(summary, indent=2))
    conds = sorted({r["condition"] for r in summary})
    print(f"wrote results/summary.json with conditions: {', '.join(conds)}")


if __name__ == "__main__":
    main()
