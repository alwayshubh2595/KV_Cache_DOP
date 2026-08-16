"""Phase 1 sanity check (plan §4).

One pair, patch ALL K and V at the entity span across ALL layers.
Success = the next-token argmax flips from entity_a to entity_b.

Also prints the real cache shapes once (plan §2.3) before anything is indexed.

    python src/phase1_sanity.py
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cache_utils import describe_cache  # noqa: E402
from model_utils import DEFAULT_MODEL, load  # noqa: E402
from patch import Patcher  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--pairs", default="data/pairs_valid.json")
    ap.add_argument("--n", type=int, default=3, help="how many pairs to show")
    args = ap.parse_args()

    model, tok = load(args.model)
    p = Patcher(model, tok)
    pairs = json.loads(Path(args.pairs).read_text())[: args.n]

    flips = 0
    for i, pair in enumerate(pairs):
        ctx = p.prepare(pair)
        if i == 0:
            print(describe_cache(ctx["kv_a"], model.config))
            print(f"span (with special tokens) = {ctx['span']}, "
                  f"patched tokens = "
                  f"{tok.decode(ctx['ids_a'][0, ctx['span'][0]:ctx['span'][1]])!r}"
                  f" -> "
                  f"{tok.decode(ctx['ids_b'][0, ctx['span'][0]:ctx['span'][1]])!r}\n")
        print(f"[{i}] {pair['prompt_a']}")
        print(f"    clean top1 = {tok.decode([int(ctx['clean'].argmax())])!r} "
              f"(want {pair['entity_a']!r}), target = {pair['entity_b']!r}")
        for mode in ("both", "K_only", "V_only"):
            m = p.patch_all_layers(ctx, mode)
            print(f"    all-layer {mode:7s} top1={m.top1!r:12s} "
                  f"flip={m.flipped} dLD={m.delta_logit_diff:+7.3f} KL={m.kl:7.3f}")
            if mode == "both":
                flips += int(m.flipped)
        print()

    print(f"PHASE 1: all-layer both-K-and-V flipped {flips}/{len(pairs)} pairs")
    if flips == 0:
        print("FAIL — debug cache indexing (plan §2.3) before going further.")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
