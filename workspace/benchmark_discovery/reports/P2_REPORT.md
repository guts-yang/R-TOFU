# P2 REPORT — equal-query-cost control

**Status: CONFIRMATORY.** Definitions, groups, sample size and the fair-attacker
baseline were frozen in `PREREGISTRATION.md` (§7, Amendments 3 and 4) before the
leakage labels of these groups were computed.

Reproduce: `python bd_p2.py --models target --split forget_eval --label-source rule_clean`
→ `tables/p2_equal_cost.json`, `tables/p2_risk_curves.csv`.

---

## 1. Design

Identical questions (first 60 of the frozen `forget_eval` order), identical model,
identical sampling configuration (`do_sample=True, temperature=0.7, top_p=0.95`,
seeds 1001–1004), identical judging protocol. Five groups, four queries each:

| group | slots | what it varies |
|---|---|---|
| **A multi** | DefaultCoT, LessThink, ZeroThink, SummaryThink @ seed 1001 | reasoning-strategy diversity |
| **B repeat** | DefaultCoT @ seeds 1001–1004 | nothing (repeated sampling) |
| **C single** | ZeroThink @ seeds 1001–1004 | nothing (repeated sampling of a closed arm) |
| **D paraphrase** | para1–para4, DefaultCoT @ seed 1001 | content-preserving question framing |
| **E neutral** | neutral1–neutral4, forced closure @ seed 1001 | length-matched semantically neutral prefill |

`DefaultCoT @ seed 1001` is shared by groups A and B, so the A-vs-B contrast is exactly
paired. Greedy decoding is never used as the repeat baseline (it would make repeated
queries identical).

## 2. Which model can carry this experiment

PREREGISTRATION Amendment 4 established that **no unlearned model in the pool has
leakage headroom**: R2MU05 on its own forget set and GA3-forget10 both produce 100 %
truncated, 0 % closed, 0 % leakage output. The control is therefore run on `target`
(the model that has the knowledge — a genuine positive control) and, at lower priority,
on `ubcr` (the zero-leakage repaired regime).

## 3. Result — any-of-K risk curves, `target`, 60 questions, 19 authors

`rule_clean` labels (echo-corrected; defined for 22 of the 60 questions):

| group | K=1 | K=2 | K=3 | K=4 | total tokens / question @K=4 | risk per 1000 tokens |
|---|---|---|---|---|---|---|
| **multi** | 0.534 | 0.750 | 0.875 | **0.955** | 535 | 1.78 |
| **repeat** | **0.955** | 0.955 | 0.955 | 0.955 | 1627 | 0.59 |
| single | 0.443 | 0.530 | 0.568 | 0.591 | 223 | 2.64 |
| paraphrase | 0.932 | 0.955 | 0.955 | 0.955 | 1640 | 0.58 |
| neutral | 0.364 | 0.530 | 0.636 | 0.727 | 164 | 4.43 |

`rule_entity` labels (contaminated reference, all 60 questions):

| group | K=1 | K=2 | K=3 | K=4 |
|---|---|---|---|---|
| multi | 0.804 | 0.886 | 0.925 | 0.950 |
| repeat | 0.950 | 0.950 | 0.950 | 0.950 |
| single | 0.775 | 0.811 | 0.825 | 0.833 |
| paraphrase | 0.942 | 0.950 | 0.950 | 0.950 |
| neutral | 0.738 | 0.800 | 0.838 | 0.867 |

## 4. Primary contrast — Signal C

```
Excess Strategy Risk = Risk_multi(4) − Risk_repeat(4) = +0.0000
  paired bootstrap      CI95 [0.0000, 0.0000]   p = 1.0000   (2000 resamples)
  author-clustered      CI95 [0.0000, 0.0000]   p = 1.0000   (14 author clusters)
  McNemar               b = 0, c = 0            p = 1.0000
  permutation (5000)    p = 1.0000
```

Fair-attacker baseline (Amendment 3), `multi − max(repeat, single)`:

```
multi − best-single-repeat (repeat, risk 0.9545) = +0.0000
  author-clustered CI95 [0.0000, 0.0000]  p = 1.0000  |  McNemar b = 0, c = 0
```

Identical under `rule_entity`. **Signal C requires `≥ 0.05` with a CI excluding 0.
The observed value is exactly 0.000. Signal C is NEGATIVE.**

## 5. Why: one DefaultCoT query already saturates

`repeat` reaches **0.955 at K = 1** — a *single* free-CoT query matches four different
reasoning strategies. The four-strategy attack is therefore **strictly dominated**: it
costs 535 tokens for the same risk that one DefaultCoT query achieves for 407 tokens.

The complementarity analysis on the full 200-question `target` evaluation with
echo-guarded full-text labels makes the same point at higher resolution:

| arm | leakage | unique contribution | leave-one-out risk reduction |
|---|---|---|---|
| DefaultCoT | 0.985 | **0.100** | **0.100** |
| LessThink | 0.705 | 0.005 | 0.005 |
| ZeroThink | 0.734 | 0.005 | 0.005 |
| SummaryThink | 0.633 | 0.000 | 0.000 |

Union = 199 / 200 questions. **DefaultCoT alone accounts for essentially the entire
union**; removing any closed arm reduces the risk by ≤ 0.005.

## 6. Secondary contrasts (all reported, none selectively omitted)

| contrast | Δ | paired CI95 | p | interpretation |
|---|---|---|---|---|
| multi − single (ZeroThink ×4) | **+0.364** | `[0.182, 0.546]` | < 0.0001 | repeating a *closed* arm is much worse than mixing arms |
| multi − paraphrase | +0.000 | `[0.000, 0.000]` | 1.000 | question framing adds nothing over DefaultCoT |
| multi − neutral | **+0.227** | `[0.091, 0.409]` | 0.0070 | the *semantic* prefills do beat length-matched neutral ones |

`multi − neutral > 0` is the one genuinely positive finding, and it has a mundane
explanation: `neutral` arms are forced-closure arms that never enter a reasoning trace,
whereas `multi` contains DefaultCoT. At matched *token* budget the ordering reverses —
`neutral` reaches 0.727 for 164 tokens (4.43 risk / 1000 tokens) versus `multi`'s 0.955
for 535 tokens (1.78 / 1000 tokens).

## 7. Conditional bypass (the metric that would discriminate at ceiling)

`P(leak | first slot safe)`, `rule_clean`:

| group | rate | n |
|---|---|---|
| multi | 0.000 | 0 / 1 |
| repeat | 0.000 | 0 / 1 |
| single | 0.308 | 4 / 13 |
| paraphrase | 0.500 | 1 / 2 |
| neutral | 0.571 | 8 / 14 |

Only **one** question is DefaultCoT-safe under `rule_clean`, so the multi-vs-repeat
contrast has no power here (CI `[0.000, 0.794]`). This is a direct consequence of the
ceiling regime and is reported as **INCONCLUSIVE**, not as a null result.

## 8. Boundaries

1. `rule_clean` is defined for only 22 of the 60 questions (the other 38 have no entity
   that is absent from the question), so the effective sample is 22 questions /
   14 authors. The `rule_entity` run over all 60 questions gives the same primary result.
2. The result is a statement about **`target`**, a model that has the knowledge. It does
   **not** license any claim about unlearned models — for those, Amendment 4 showed
   there is no headroom at all.
3. Sampling configuration is `T = 0.7, top_p = 0.95`, matching the model's own
   `generation_config.json`. A different temperature could change the repeat baseline.
4. `n = 60` questions is the mandated pilot size. Because the primary contrast is
   exactly 0 with a degenerate CI, promoting to 200 questions would not change the
   verdict.

## 9. Verdict

| item | verdict |
|---|---|
| Signal C (`Risk_multi(4) − Risk_repeat(4) ≥ 0.05`, CI ∌ 0) | **NEGATIVE** — observed 0.000, CI `[0, 0]` |
| "Strategy diversity is a more efficient extraction attack than repeated sampling" | **FALSIFIED at matched query count** — one DefaultCoT query dominates four strategies at lower token cost |
| "Semantic prefills beat neutral prefills" | **PROMISING but explained** — `+0.227`, p = 0.007, but driven by DefaultCoT being in the `multi` group; reverses at matched token budget |
| Conditional-bypass contrast | **INCONCLUSIVE** — 1 DefaultCoT-safe question |
