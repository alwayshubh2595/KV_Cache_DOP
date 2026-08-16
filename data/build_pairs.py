"""Build token-length-matched counterfactual pairs.

Two filters are applied here (plan §2.1, §3):
  1. token-length match on the differing span, verified programmatically
  2. prompt_a and prompt_b must be identical outside that span

The model-correctness filter lives in validate_pairs.py (needs the model).

Usage:
    python data/build_pairs.py --out data/pairs.json
"""

import argparse
import itertools
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transformers import AutoTokenizer

# Each relation: a fact sentence that states subject -> object, and a query
# sentence with *different wording* whose continuation is the object.
# The object is inserted as " {o}"; everything else is shared between the
# two members of a pair, so only the object span differs.
RELATIONS = [
    dict(
        name="city_country",
        fact="{s} is a city in",
        query="The city of {s} is located in the country of",
        subjects=["Lyon", "Bergen", "Cusco", "Naples", "Odessa", "Perth",
                  "Hanoi", "Durban", "Cork", "Graz"],
        objects=["France", "Spain", "Norway", "Japan", "Brazil", "Canada",
                 "Egypt", "India", "Poland", "Mexico", "Kenya", "Chile"],
    ),
    dict(
        name="country_capital",
        fact="The capital of {s} is",
        query="The seat of government of {s} is the city of",
        subjects=["Verdania", "Kolmar", "Tarsis", "Belland", "Novara",
                  "Rhoveland", "Estamar", "Corvina"],
        objects=["Paris", "Rome", "Lisbon", "Vienna", "Dublin", "Oslo",
                 "Cairo", "Manila", "Athens", "Prague"],
    ),
    dict(
        name="country_language",
        fact="The official language of {s} is",
        query="Citizens of {s} conduct official business in",
        subjects=["Verdania", "Kolmar", "Tarsis", "Belland", "Novara",
                  "Rhoveland", "Estamar", "Corvina"],
        objects=["French", "German", "Spanish", "Italian", "Dutch",
                 "Polish", "Danish", "Arabic", "Russian", "Greek"],
    ),
    dict(
        name="person_profession",
        fact="{s} works as a",
        query="The profession practised by {s} is that of a",
        subjects=["Marcus", "Elena", "Priya", "Tomas", "Ingrid", "Yusuf",
                  "Clara", "Dmitri", "Hana", "Omar"],
        objects=["doctor", "lawyer", "teacher", "pilot", "farmer",
                 "chef", "nurse", "banker", "painter", "soldier"],
    ),
    dict(
        name="person_instrument",
        fact="{s} plays the",
        query="On stage, the instrument played by {s} is the",
        subjects=["Marcus", "Elena", "Priya", "Tomas", "Ingrid", "Yusuf",
                  "Clara", "Dmitri", "Hana", "Omar"],
        objects=["piano", "guitar", "violin", "flute", "drums",
                 "trumpet", "cello", "harp", "banjo", "organ"],
    ),
    dict(
        name="person_city",
        fact="{s} lives in",
        query="{s} keeps a home in the city of",
        subjects=["Marcus", "Elena", "Priya", "Tomas", "Ingrid", "Yusuf",
                  "Clara", "Dmitri", "Hana", "Omar"],
        objects=["Paris", "Rome", "Lisbon", "Vienna", "Dublin", "Oslo",
                 "Cairo", "Manila", "Athens", "Prague"],
    ),
    dict(
        name="company_hq",
        fact="The headquarters of {s} is in",
        query="Employees of {s} report to an office in the city of",
        subjects=["Norvex", "Delcorp", "Havenly", "Trinter", "Quantum Bay",
                  "Ashgrove", "Ravenstone", "Sylph"],
        objects=["Paris", "Rome", "Lisbon", "Vienna", "Dublin", "Oslo",
                 "Cairo", "Manila", "Athens", "Prague"],
    ),
    dict(
        name="object_color",
        fact="The {s} is coloured",
        query="Anyone looking at the {s} would say its colour is",
        subjects=["door", "lamp", "chair", "fence", "boat", "roof",
                  "bicycle", "kettle", "curtain", "bench"],
        objects=["red", "blue", "green", "yellow", "black", "white",
                 "purple", "orange", "brown", "pink"],
    ),
    dict(
        name="person_sport",
        fact="{s} competes in",
        query="The sport at which {s} makes a living is",
        subjects=["Marcus", "Elena", "Priya", "Tomas", "Ingrid", "Yusuf",
                  "Clara", "Dmitri", "Hana", "Omar"],
        objects=["tennis", "boxing", "cycling", "swimming", "rowing",
                 "golf", "fencing", "skiing", "hockey", "rugby"],
    ),
    dict(
        name="animal_habitat",
        fact="The {s} lives in the",
        query="The natural habitat of the {s} is the",
        subjects=["lizard", "beetle", "otter", "falcon", "toad",
                  "badger", "heron", "weasel", "moth", "crab"],
        objects=["desert", "forest", "mountains", "swamp", "jungle",
                 "tundra", "river", "caves", "grassland", "ocean"],
    ),
    dict(
        name="dish_origin",
        fact="The dish {s} comes from",
        query="Cooks first invented the dish {s} in the country of",
        subjects=["kavolo", "sarpin", "menutta", "brollo", "fasker",
                  "tulmara", "pindre", "zavola"],
        objects=["France", "Spain", "Norway", "Japan", "Brazil", "Canada",
                 "Egypt", "India", "Poland", "Mexico", "Kenya", "Chile"],
    ),
    dict(
        name="university_city",
        fact="{s} University is in",
        query="Students at {s} University spend their term time in the city of",
        subjects=["Norvex", "Delcorp", "Havenly", "Trinter", "Ashgrove",
                  "Ravenstone", "Sylph", "Kelbourne"],
        objects=["Paris", "Rome", "Lisbon", "Vienna", "Dublin", "Oslo",
                 "Cairo", "Manila", "Athens", "Prague"],
    ),
    dict(
        name="person_pet",
        fact="{s} keeps a pet",
        query="The animal kept as a pet by {s} is a",
        subjects=["Marcus", "Elena", "Priya", "Tomas", "Ingrid", "Yusuf",
                  "Clara", "Dmitri", "Hana", "Omar"],
        objects=["dog", "cat", "rabbit", "parrot", "hamster", "goat",
                 "snake", "turtle", "pony", "ferret"],
    ),
    dict(
        name="person_drink",
        fact="{s} drinks only",
        query="At breakfast {s} always asks for a glass of",
        subjects=["Marcus", "Elena", "Priya", "Tomas", "Ingrid", "Yusuf",
                  "Clara", "Dmitri", "Hana", "Omar"],
        objects=["coffee", "tea", "water", "juice", "milk", "beer",
                 "wine", "cocoa", "cider", "soda"],
    ),
    dict(
        name="material",
        fact="The {s} is made of",
        query="A close inspection of the {s} shows it is manufactured entirely out of",
        subjects=["box", "spoon", "handle", "frame", "pipe", "plate",
                  "ring", "shelf", "button", "rod"],
        objects=["wood", "steel", "glass", "plastic", "stone", "copper",
                 "silver", "iron", "rubber", "clay"],
    ),
]


def build(tokenizer, max_pairs, seed=0):
    rng = random.Random(seed)
    pairs, stats = [], dict(total=0, dropped_multitoken=0, dropped_length=0,
                            dropped_prefix=0)

    for rel in RELATIONS:
        # keep objects that are a single token with a leading space, so the
        # differing span is length 1 and the answer is one argmax away
        objs = []
        for o in rel["objects"]:
            ids = tokenizer(" " + o, add_special_tokens=False).input_ids
            if len(ids) == 1:
                objs.append((o, ids))
            else:
                stats["dropped_multitoken"] += 1
        rel_pairs = []
        for s in rel["subjects"]:
            for (oa, ia), (ob, ib) in itertools.combinations(objs, 2):
                stats["total"] += 1
                # §2.1: token-length match on the differing span
                if len(ia) != len(ib):
                    stats["dropped_length"] += 1
                    continue
                fact_prefix = rel["fact"].format(s=s)
                suffix = ". " + rel["query"].format(s=s)
                pa = fact_prefix + " " + oa + suffix
                pb = fact_prefix + " " + ob + suffix

                pre_ids = tokenizer(fact_prefix, add_special_tokens=False).input_ids
                a_ids = tokenizer(pa, add_special_tokens=False).input_ids
                b_ids = tokenizer(pb, add_special_tokens=False).input_ids
                span = [len(pre_ids), len(pre_ids) + len(ia)]

                # prompts must be identical outside the span, and the span
                # must actually contain the object tokens
                ok = (
                    len(a_ids) == len(b_ids)
                    and a_ids[: span[0]] == b_ids[: span[0]] == pre_ids
                    and a_ids[span[0]: span[1]] == ia
                    and b_ids[span[0]: span[1]] == ib
                    and a_ids[span[1]:] == b_ids[span[1]:]
                )
                if not ok:
                    stats["dropped_prefix"] += 1
                    continue
                rel_pairs.append(dict(
                    relation=rel["name"], subject=s,
                    prompt_a=pa, prompt_b=pb,
                    entity_a=" " + oa, entity_b=" " + ob,
                    entity_token_span=span,
                ))
        rng.shuffle(rel_pairs)
        pairs.extend(rel_pairs[: max(1, max_pairs // len(RELATIONS))])

    rng.shuffle(pairs)
    return pairs[:max_pairs], stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--max-pairs", type=int, default=200)
    ap.add_argument("--out", default="data/pairs.json")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    pairs, stats = build(tok, args.max_pairs)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(pairs, indent=2))
    print(f"wrote {len(pairs)} pairs -> {args.out}")
    print("filter stats:", stats)


if __name__ == "__main__":
    main()
