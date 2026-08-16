"""Model-correctness filter (plan §3).

Keep a pair only if run A predicts entity_a and run B predicts entity_b, both
as argmax and with a margin over the *other* entity.

    python src/validate_pairs.py --in data/pairs.json --out data/pairs_valid.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_utils import DEFAULT_MODEL, load  # noqa: E402


@torch.no_grad()
def next_logits(model, tok, prompt, device):
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    return model(ids).logits[0, -1].float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--in", dest="inp", default="data/pairs.json")
    ap.add_argument("--out", default="data/pairs_valid.json")
    ap.add_argument("--margin", type=float, default=1.0,
                    help="required logit margin of the correct entity over the other")
    args = ap.parse_args()

    model, tok = load(args.model)
    device = next(model.parameters()).device
    pairs = json.loads(Path(args.inp).read_text())

    kept, report = [], []
    for p in pairs:
        ta = tok(p["entity_a"], add_special_tokens=False).input_ids[0]
        tb = tok(p["entity_b"], add_special_tokens=False).input_ids[0]
        la = next_logits(model, tok, p["prompt_a"], device)
        lb = next_logits(model, tok, p["prompt_b"], device)
        ok_a = int(la.argmax()) == ta and (la[ta] - la[tb]).item() >= args.margin
        ok_b = int(lb.argmax()) == tb and (lb[tb] - lb[ta]).item() >= args.margin
        if ok_a and ok_b:
            p = dict(p, margin_a=(la[ta] - la[tb]).item(),
                     margin_b=(lb[tb] - lb[ta]).item())
            kept.append(p)
        report.append(dict(relation=p["relation"], ok_a=ok_a, ok_b=ok_b))

    Path(args.out).write_text(json.dumps(kept, indent=2))
    by_rel = {}
    for r in report:
        d = by_rel.setdefault(r["relation"], [0, 0])
        d[1] += 1
        d[0] += int(r["ok_a"] and r["ok_b"])
    print(f"kept {len(kept)}/{len(pairs)} pairs -> {args.out}")
    for rel, (k, n) in sorted(by_rel.items()):
        print(f"  {rel:20s} {k:3d}/{n:3d}")


if __name__ == "__main__":
    main()
