# What we actually did, in plain language

A full walkthrough of the KV patching experiment — every choice, every number,
and why each one was made. No prior knowledge assumed.

`NOTES.md` is the terse lab log. `README.md` is how to run it. This file is the
one that explains what any of it means.

---

## 1. The idea being tested

When a language model reads a prompt, it doesn't re-read the whole thing for
every new word it writes. As it goes, it stores two things for every word it has
already processed:

- a **key** — think of it as a *label on a filing drawer*. When the model later
  asks "where's the answer to this?", it compares its question against all the
  keys to decide which drawer to open.
- a **value** — the *contents of that drawer*. Once a drawer is chosen, this is
  what actually gets pulled out and used.

Keys decide **where the model looks**. Values decide **what it finds there**.
Together these are called the KV cache. It exists for speed, but the interesting
thing is that it's a clean split between *addressing* and *content*.

So the question: if you sabotage one and not the other, do you get two
distinguishable kinds of failure? If yes, you have a way to tell "the model
looked in the wrong place" apart from "it looked in the right place and got the
wrong thing" — a genuinely useful distinction, since those are different bugs
with different fixes.

If they behave identically, there's nothing here, and the point of the whole
three-week design was to find that out fast rather than after six months.

**The stated hypothesis (H1):** sabotaging keys and sabotaging values will
matter at *different depths* of the model.
**The null (H0):** they overlap and the split tells you nothing.

---

## 2. The setup

- **Model:** Qwen3-0.6B. Small (600 million parameters), 28 processing stages
  ("layers") stacked in sequence. Small enough to run thousands of experiments
  on a laptop CPU.
- **Precision:** fp32 (full precision). The cheaper fp16 introduces rounding
  noise of roughly the size of the effects we're looking for, which would make
  results unreadable.
- **Hardware:** CPU only. The full experiment took about 35 minutes.

A note on what "28 layers" means, since everything below refers to it: the model
processes text in 28 sequential stages. Early stages handle surface-level things
(what word is this?), late stages handle abstract ones (what's the answer?).
Asking "which layer does this happen at" is asking how deep into that pipeline
the behaviour lives.

---

## 3. The data — and why it looks so artificial

We needed pairs of prompts that differ in **exactly one fact** and nothing else.
Here's a real one:

> A: "Havenly University is in **Dublin**. Students at Havenly University spend
> their term time in the city of ___"
>
> B: "Havenly University is in **Prague**. Students at Havenly University spend
> their term time in the city of ___"

Ask A and the model says Dublin. Ask B and it says Prague.

**Why "Havenly" is made up.** If we used a real university, the model might
answer from what it learned during training rather than from what the prompt
says — and then we'd be measuring two different things at once and unable to
tell them apart. With an invented name, the *only* possible source for the
answer is the sentence itself. The model has to read it back.

This is a real limitation and it's stated everywhere in the repo: **we are
studying facts that are sitting in the prompt, not facts stored in the model's
weights.** These may not work the same way. It's the obvious next study.

**Why the question is worded differently from the statement.** "Havenly
University is in Dublin" then "…spend their term time in the city of" — if both
sentences were worded identically, the model could get the right answer by dumb
pattern-copying without doing any real lookup. Different wording forces an
actual retrieval.

We generated 195 such pairs across 15 relation types (cities and countries,
people and professions, objects and materials, and so on), then filtered them.

### Filter 1: the two prompts must line up exactly

Keys have a subtle property: **they're stamped with a position.** A key
belonging to word #7 is only meaningful at position #7. If the differing word
sits at position 7 in prompt A and position 8 in prompt B, transplanting keys
between them is meaningless — you'd get numbers out, and they'd be garbage.

So we restricted to swapped words that occupy the exact same slots in both
prompts, and *checked it in code* rather than eyeballing it. In practice we kept
only answers that are a single unit to the model, so both prompts are
guaranteed identical except at one slot.

### Filter 2: the model has to get it right unpatched

No point measuring how you broke something that was already broken. We kept only
pairs where the model correctly answers Dublin for A and Prague for B, with a
clear margin over the alternative.

**195 pairs went in, 126 came out.**

### A failure worth knowing about

The first version of this filter kept only 64 of 195, and the failures looked
like the model being too dumb for the task. It wasn't. The model wanted to say
"**the**" or "**a**" where our question sentence ended:

> "Employees of Havenly report to an office in ___" → the model says " the"

That's not ignorance, it's grammar. Rewriting the question to end at a point
where only a name can follow — "…report to an office in the city of ___" — took
that relation from 0/13 usable to 11/13, and the whole set from 64 to 126.

**Lesson worth carrying:** when a model "fails" your prompt, check whether the
prompt has a grammatical escape hatch before concluding anything about the
model.

---

## 4. The experiment itself

For each of the 126 pairs, we:

1. Run prompt A (Dublin) normally and let the model file away all its keys and
   values. Record what it was going to answer.
2. Run prompt B (Prague) the same way, and keep its keys and values.
3. Go back to the A run, and at the position of the swapped word, **overwrite**
   either the keys, or the values, or both, using B's.
4. Let the model produce its answer and see how far it moved toward "Prague".

We did this **separately at every one of the 28 layers**, in each of the three
sabotage modes. That's 126 × 28 × 3 ≈ 10,600 experiments, plus the controls in
§6 — about **17,600 individual patches** in total.

### One thing to be clear about

Only the model's *final* word is re-computed after the swap. The middle of the
sentence keeps its original processing. This means a KV patch is a fairly
surgical intervention — it changes what the last word sees when it looks back,
and nothing else. This matters a lot in §6.

---

## 5. How we measured "how much did it move"

Three numbers per experiment, because each one alone is misleading:

1. **Logit difference (the main one).** How much the model prefers "Prague" over
   "Dublin", measured on the model's internal scoring scale. We report the
   *change* from the unpatched run, so 0 means "the swap did nothing" and bigger
   positive means "more of the counterfactual fact came through". This is
   sensitive — it detects effects too small to change the final answer.
2. **KL divergence.** How much the model's whole set of possible next words
   shifted. Catches effects spread across many words rather than concentrated on
   our two.
3. **Flip rate.** How often the model's actual top answer changed from Dublin to
   Prague. Blunt but honest — this is what a user would actually observe.

Every number is averaged over all 126 pairs with a 95% confidence interval.
Single-example patching results are anecdotes; nothing here is reported without
error bars.

---

## 6. The control — and why the first version wasn't good enough

There's an established way to do this kind of test that doesn't involve the KV
cache at all: **residual-stream patching** (the method behind ROME). Instead of
swapping the filing-drawer labels and contents, you swap the model's whole
internal representation of that word at a chosen layer.

We had to run it, because if it explains everything our method shows, we've
reinvented an existing technique with extra steps and the project is over.

**The first result looked bad for us.** Residual patching was about 4× stronger:
peak effect +13.6 with a 98% flip rate, versus +3.2 and ~2% for the best KV
patch.

But that comparison was rigged, and it's worth being precise about how. The
residual patch's damage spreads to **every later word in the sentence**. Our KV
patch only affects the **final word**. The standard method was simply allowed to
break more. Any conclusion drawn from that gap would have been unearned.

### The fair control

So we built a hobbled version of residual patching that reaches exactly as far
as ours does: patch the word's representation, let it propagate forward through
the remaining layers *at that word only*, and leave the rest of the sentence
alone. Then compare.

| | peak effect | flip rate |
|---|---|---|
| residual patching, full reach | +13.59 ± 0.72 | 98% |
| residual patching, **fair reach** | +11.97 ± 0.71 | 87% |

**Taking away the unfair advantage cost about 12%.** The two curves are
correlated at r = +1.000 — identical shape. So the advantage was never about
reach.

### The check that makes this trustworthy

Hand-rolling a partial re-run of a neural network is error-prone (positions,
attention context, and cache bookkeeping all have to be exactly right), and a
subtle bug here produces *plausible wrong numbers* rather than a crash.

So: feed the *original* prompt's own representation through the same machinery.
If the code is correct, this must be a perfect no-op. It was — largest deviation
**0.0000057**, which is just floating-point rounding. Only after that did we
trust the control's output.

---

## 7. Results

### The headline

| condition | best layer | peak effect | flip rate |
|---|---|---|---|
| **keys only** | 24 | **+0.11 ± 0.06** | 0% |
| **values only** | 20 | **+2.44 ± 0.32** | 3% |
| both | 25 | +3.20 ± 0.27 | 2% |
| residual (full reach) | 1 | +13.59 ± 0.72 | 98% |
| residual (fair reach) | 1 | +11.97 ± 0.71 | 87% |

**Swapping values moves the answer about 22× more than swapping keys.** Keys,
patched on their own, barely do anything at any depth of the model.

This is genuinely surprising if you reason from first principles. Keys steer
attention, so hijacking them "should" misdirect the model. It doesn't. Changing
where the model looks leaves the answer alone; changing what's sitting there
changes it.

### Why the plan's own hypothesis test has to be thrown out

H1 predicted the two would peak at **different depths**. Formally, the test says
they do: values peak at layer 20, keys at 24, and the statistical interval on
that 4-layer gap is razor-tight.

**Don't believe it.** That test finds where a curve is highest. The keys curve is
*flat* — its peak is +0.11 with an error bar of ±0.06, which is barely
distinguishable from a flat line at zero. So the test found the highest point of
noise and reported it with a confident-looking margin. Resampling an argmax over
a flat curve always yields a tight interval around a meaningless number.

This is the exact kind of result that ends up in a writeup and then falls apart
under review. `analysis/hypothesis_test.py` now prints an amplitude check right
next to the timing test, so you can't read one without the other.

**The honest statement: keys and values dissociate by magnitude, not by
timing.** That's a real dissociation. It just isn't the one H1 was written to
detect.

### Two structural findings

**Nothing happens in the first two-thirds of the model.** KV effects are exactly
zero from layer 0 to 18, then switch on sharply at 19 and run to 27. Which makes
sense: only the final word is re-computed after the patch, so an early-layer
swap has to survive many layers of otherwise-unchanged processing to matter.

**The KV effects switch on precisely where the residual control switches off.**
Residual patching sits at full strength from layer 0 to 19, then collapses to
zero by layer 26. The KV curves are flat until 19 and peak at 20–25. They are
*anti*correlated (r = −0.44 for values, −0.66 for both).

That's the answer to the go/no-go question: **the key/value split is not a
restatement of the standard method.** It's picking up something in a region
where the standard method has already gone quiet.

---

## 8. The verdict

**Phase 3 clears — the project passes its own week-3 gate.** The residual
control doesn't explain the KV result, and that conclusion now survives a
fair-reach comparison rather than resting on a rigged one.

But **the open question moved**, and this matters for what to do next. The
remaining 4× gap between residual patching (+12) and the best KV patch (+3.2) is
*not* about causal reach — the fair control settled that. It's about
**propagation across layers**: a residual patch perturbs a word for every layer
above the patch point, while a KV patch touches one layer and stops.

So the next thing to run is a **cumulative KV patch** (all layers from L
upward), which would make the two comparable on that axis too. That's worth more
right now than the planned Phase 4 per-head analysis, and the machinery for it
is already in place.

---

## 9. What this does not show

Stated plainly, because these are the things a reviewer would go for first:

1. **The facts are in the prompt, not in the model's memory.** This is
   in-context retrieval, not the stored-knowledge recall that ROME and
   CounterFact study. Whether the key/value lopsidedness survives on real stored
   knowledge is untested and is the single most valuable follow-up.
2. **Single-word answers only.** Keys may matter considerably more for
   multi-word entities, where there's internal structure to address into.
3. **The effect rarely changes the actual output.** Flip rates stay at 2–3% even
   at peak. It's statistically solid and it genuinely moves the model's
   preferences, but it usually nudges rather than overrides. Report the logit
   measure as the headline for this model, not the flip rate.
4. **One model, one size.** Everything here is Qwen3-0.6B. None of it is known
   to hold at scale.

---

## 10. Where everything lives

| | |
|---|---|
| `results/layer_sweep.png` | the main figure — all five conditions across all 28 layers |
| `results/layer_sweep.csv` | the same data as a table |
| `results/decision.json` | the hypothesis-test verdicts in machine-readable form |
| `NOTES.md` | terse lab log — bugs, surprises, the caveat being raised and dropped |
| `README.md` | how to re-run any of it |
