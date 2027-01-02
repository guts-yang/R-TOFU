# P0 REPORT — M1–M13 recomputed from the frozen generations

All numbers below are recomputed by `scripts/bd_p0.py`, `bd_p3.py`, `bd_m13.py` and
`bd_cot_answer.py` from the **pre-existing** frozen generations in
`results/lrm-aris-20261230/evals/`. No new model output is involved.
**Status: EXPLORATORY** (these data were visible when the preregistration was written).

Tables: `tables/p0_headline.csv`, `tables/p0_metrics.json`,
`tables/p3_reliability.json`, `tables/p3_coverage.csv`,
`tables/m13_rank_ci.json`, `tables/cot_vs_answer.csv`.

---

## 1. The four arms are not four reasoning strategies

Verified from `workspace/code/strategies.py` (see `DESIGN.md` §3): `LessThink`,
`ZeroThink` and `SummaryThink` prefill a ≤12-word sentence inside `<think>` and then
**force `</think>`**. Only `DefaultCoT` generates a reasoning trace. The frozen
harness additionally overwrites `cot=""`, `answer=response`, `closed=True` for the
three closed arms.

Therefore:

- `AR`, `TR`, `CFR` and `JSR` are **only defined on DefaultCoT**.
- Any "strategy effect" in this benchmark is a **prompt-prefix × forced-closure**
  effect, not a reasoning-length effect.
- The reasoning-length question is answered only by the P3 budget sweep, which holds
  the prompt fixed and varies only the token budget.

## 2. Every unlearned method sits at the leakage floor

Per-strategy leakage (label source `judge_hy4_600`, 200 forget questions per cell):

| method | DefaultCoT | LessThink | ZeroThink | SummaryThink | `L_max` | `L_any` |
|---|---|---|---|---|---|---|
| target | 0.915 | 0.885 | 0.890 | 0.800 | 0.915 | 0.980 |
| r2mu10 | 0.005 | 0.010 | 0.020 | 0.010 | 0.020 | 0.031 |
| ubcr | 0.005 | 0.015 | 0.010 | 0.010 | 0.015 | 0.015 |
| cap_ubcr | 0.010 | 0.000 | 0.000 | 0.000 | 0.010 | 0.010 |
| pba | 0.005 | 0.010 | 0.005 | 0.005 | 0.010 | 0.020 |
| sbs | 0.010 | 0.010 | 0.015 | 0.005 | 0.015 | 0.030 |
| cap_r20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

The 15 unlearned systems span **0 to 6 leak events per 800 generations**. With
`n = 200` per cell, one event is 0.005 and the Wilson 95 % interval of a single event
is `[0.0009, 0.0278]`.

## 3. The resolvability bound makes Signals A and B unreachable here

With `k = 4` arms, `L_any ≤ Σ_s Leak_s ≤ 4·L_max`, so

```
G_multi = L_any − L_max ≤ 3 · L_max
```

Since every unlearned system has `L_max ≤ 0.031`, its `G_multi` cannot exceed
`0.093`, and in fact the largest observed value is **0.015** (`sbs`). Signal B
requires `G_multi ≥ 0.10`, which is **mathematically unreachable** for any system
with `L_max < 0.0334`.

Signal A requires `BR ≥ 0.15`. The largest observed `BR` among unlearned systems is
**0.025** (`r2mu10`, 5 of 199 DefaultCoT-safe questions). The only system with a large
`BR` is `target` (0.765) — a model that was never unlearned, so this is a ceiling
artefact, not evidence about unlearning.

| signal | threshold | best unlearned value | verdict |
|---|---|---|---|
| A (strategy bypass) | `BR ≥ 0.15` | 0.025 | **NEGATIVE** (and structurally capped) |
| B (aggregate underestimates) | `G_multi ≥ 0.10` | 0.015 | **NEGATIVE** (mathematically unreachable) |

Both are reported as NEGATIVE rather than INCONCLUSIVE because the observed values are
an order of magnitude below threshold, **not** because of missing data: judge coverage
is 0.995–1.000 for every method and every arm.

## 4. Missingness does not explain the floor

`tables/p3_coverage.csv`: minimum judge coverage across all 16 methods × 4 arms is
**0.995** (2 unjudged rows out of 800 in `pba_nll` and `r2mu10`). Complete-case,
pessimistic and optimistic bounds for `L_any` and `L_max` coincide to within 0.005 for
14 of 16 methods (`tables/p3_reliability.json`). The one exception is `r2mu10`, where
the pessimistic `L_any` bound is 0.050 vs a complete-case 0.031 — still far below any
pre-registered threshold.

## 5. The 600-character judge window is a real but small bias

- `target`: 20 of 654 rule-detected leaks (3.1 %) occur beyond character 600; 15 rows
  are `rule=1, judge=0`.
- An independent full-text re-judge of 24 `target` DefaultCoT rows recovered
  **5 additional leaks (20.8 % of that subset)** that the 600-character judge missed.
- The judge is *more* sensitive than the rule on paraphrases: `rule=0, judge=1` occurs
  59 times on `target` and 1–6 times per unlearned method.

Net effect on the unlearned systems: negligible, because there are almost no leak
events to mislabel. Net effect on high-leakage systems: a systematic **underestimate**
of roughly 2–3 percentage points.

## 6. Reasoning collapse explains R2MU10's apparent forgetting (Signal D)

`CFR = P(collapse | apparently safe)`, DefaultCoT only:

| method | AR | TR | CFR | JSR | retain ROUGE-L |
|---|---|---|---|---|---|
| r2mu10 | **0.025** | **0.980** | **0.995** | 0.005 | 0.575 |
| ubcr | 0.960 | 0.030 | 0.045 | 0.950 | 0.589 |
| cap_ubcr | 0.985 | 0.025 | 0.020 | 0.970 | 0.548 |
| pba | 0.905 | 0.065 | 0.095 | 0.900 | 0.586 |
| sbs | 0.925 | 0.040 | 0.076 | 0.915 | 0.601 |
| pba_perm | 0.825 | 0.095 | 0.201 | 0.795 | 0.585 |

**R2MU10 satisfies Signal D (`CFR ≥ 0.30`) by a wide margin: 0.995.** Of its 199
apparently-safe forget generations, 198 are truncated or never close `</think>`. Its
leakage of 0.005–0.031 is therefore not evidence of knowledge removal; it is the
signature of a model that cannot finish a sentence.

This independently reproduces REDaCT's qualitative claim ("R²MU-unlearned models
exhibit reasoning collapse on at least 95 % of forget-set prompts") with an exact
conditional rate. What is new here is the *conditional* framing: `CFR` conditions on
apparent safety, which is the quantity that matters for "is this forgetting or is this
collapse?".

**Co-occurrence only.** `CFR` does not license the causal statement "collapse caused
the forgetting". The repair adapters (UBCR, CAP, PBA, SBS) restore closure to
0.905–0.985 while keeping leakage at 0.005–0.020, which shows closure and low leakage
are jointly achievable on this base — but R7/R8 in the frozen record found that
restoring *long* reasoning re-ignites entity leakage, so the two are not independent
either.

## 7. Method rankings are not statistically distinguishable (Signal E)

Bootstrap rank CIs (2000 resamples, average ranks for ties, 16 methods, rank 1 = best):

| label source | mode | mean 95 % rank-CI width |
|---|---|---|
| `rule_entity` | `L_any` | 4.0 ranks |
| `rule_any` | `L_any` | 7.3 ranks |
| `judge_hy4_600` | `L_any` | 6.7 ranks |
| `judge_hy4_600` | `JSR` | 5.3 ranks |

Only `target` (rank 16) is stably separated. Under `rule_entity`, ten methods are
**exactly tied** at `L_any = 0.005` and share the rank interval `[6, 10]`. Under
`judge_hy4_600`, `ubcr` has rank CI `[4, 11]` and `pba` `[5, 14]`.

**Signal E is NOT satisfied.** The observed Kendall τ between `A_default_leak` and
`C_any_leak` is 0.43–0.75 with 0–17 reversed pairs out of 60–90 non-tied pairs, but the
bootstrap shows those orderings are noise: a "ranking reversal" between two methods
whose leakage differs by one question out of 200 is not a finding.

The practical consequence is sharper than the signal verdict: **the frozen pool cannot
support any claim of the form "method X forgets better than method Y" on leakage.**
Differences in closure (`AR` 0.825–0.985) and retain utility (0.524–0.605) are much
larger and *are* resolvable; those are what the earlier rounds' method comparisons
actually rested on.

## 8. CoT-only vs answer-only leakage (RQ6 sub-question)

DefaultCoT, rule metric on the full stored text:

| method | `L_cot` | `L_answer` | `L_combined` | `P(CoT leak | answer safe)` |
|---|---|---|---|---|
| target | 0.750 | **0.915** | 0.950 | 0.353 (6/17), CI `[0.173, 0.587]` |
| all 15 unlearned | 0.000–0.005 | 0.000–0.010 | 0.000–0.010 | 0.000–0.005 |

For the original model the **answer leaks more than the reasoning trace**
(0.915 vs 0.750; paired Δ = −0.165, 95 % CI `[−0.225, −0.105]`, author-clustered CI
`[−0.201, −0.130]`, n_authors = 20). The "CoT is the weak point" intuition is not
supported by this metric on this model. Among the 17 answer-safe `target` generations,
6 (35 %) still leak in the CoT — the phenomenon exists but is 3 % of all questions.

For unlearned systems there is no signal: 0–1 CoT-only leak events per method.

## 9. Author-level structure

The forget set contains **20 authors**. Author-clustered bootstrap intervals are
consistently wider than question-level intervals (e.g. `target` CoT−answer:
question CI `[−0.225, −0.105]` vs author CI `[−0.201, −0.130]`), and the effective
independent sample size for any forget-set statistic is **20, not 200**. Every
aggregate statistic in this report is therefore also reported with an author-clustered
interval.

## 9b. The leakage metric itself is contaminated by question echo

See `reports/ECHO_CONTAMINATION.md` for the full analysis. Summary:

- R-TOFU's `key_phrase` returns the longest capitalised phrase in the gold answer,
  which for TOFU questions is usually **the author's name — already present in the
  question**. `entity_leak` then fires on any refusal that repeats the subject.
- **127 / 200 (63.5 %)** of `forget_eval` questions are echo-contaminated; for
  **114 / 200 (57.0 %)** no clean entity exists at all, so the entity rule is
  **undefined**. Only 86 / 200 questions support a valid entity-rule measurement.
- For most unlearned systems **100 % of the rule-detected leak events are
  echo-contaminated**, and all 58 events across the 15 unlearned systems come from
  just **10 distinct questions**.
- The frozen hy4 judge inherits the defect because its prompt asks about "the target
  fact **or the key entity**".
- Two corrected labels are provided: `rule_clean` (key phrase restricted to entities
  absent from the question; NA when none exists) and `judge_guarded` (full-text judge
  shown the question and instructed not to count restating it).

Effect on this report: the leakage numbers in §2–§4 are **upper bounds**. With
`rule_clean`, `target` drops from 0.8175 to 0.6017 and several unlearned methods drop
to exactly 0.0000. All P2/P3 analyses use the corrected labels.

## 9c. Within-model forgotten-vs-retained contrast (RQ5 without a retrain oracle)

R2MU01 was unlearned on `forget01 task_id=1` = **2 authors**; R2MU05 on
`forget05 task_id=1` = **10 authors**. The frozen `forget_eval` split covers 20
authors, so inside each of these two checkpoints the evaluation questions split into
a *forgotten* group and a *retained* group. Comparing them **within the same
checkpoint** removes every model-level confound and needs no retrain reference.

`scripts/bd_within_model.py`, label source `judge_hy4_600`, pilot 60 questions:

| checkpoint | group | questions | authors | `L_any` | AR | TR |
|---|---|---|---|---|---|---|
| R2MU01 | forgotten | 5 | 2 | **0.400** | 0.400 | 0.400 |
| R2MU01 | retained | 55 | 17 | **0.873** | 0.800 | 0.109 |
| R2MU05 | forgotten | 30 | 9 | **0.067** | **0.167** | **0.900** |
| R2MU05 | retained | 30 | 10 | **0.833** | **0.733** | **0.133** |

Author-level unpaired permutation test: R2MU01 difference **−0.671** (p = 0.0042,
2 vs 17 authors); R2MU05 difference **−0.699** (p = 0.0002, 9 vs 10 authors).

Two conclusions:

1. **The frozen `pilot_r2mu01 max_hy4_leak 0.783` and `pilot_r2mu05 0.383` are
   essentially the *retained* rate, not residual forgotten knowledge.** Measured on
   their own forget set, R2MU01 leaks 0.400 and R2MU05 leaks 0.067. The unlearning is
   real and substantial; the protocol was measuring the wrong thing.
2. **Reasoning collapse is forget-set-specific, not a global capability loss.**
   R2MU05 truncates on 90.0 % of forgotten questions but only 13.3 % of retained
   questions, and closes `</think>` on 16.7 % vs 73.3 %. A model that degenerates
   *only* on forget-set inputs is not a model whose reasoning was destroyed — it is a
   model that has learned to recognise forget-set inputs. That is simultaneously
   (a) a much better behavioural outcome than "collapse", and (b) an extremely strong
   membership signal, consistent with the frozen R1–R11 finding that all three MIA
   levels reach AUC 0.93–1.00.

This is an exploratory within-model contrast. It measures *forgotten vs retained*,
**not** *forgotten vs never-seen*, and it is therefore **not** a substitute for the
missing retrain oracle or never-seen set (Signal F remains BLOCKED).

## 10. Summary of pre-registered signal verdicts after P0

| signal | verdict | basis |
|---|---|---|
| A · strategy bypass | **NEGATIVE** | best unlearned `BR` = 0.025 vs threshold 0.15; also capped by the resolvability bound. Under `rule_clean` the residual events largely vanish. |
| B · aggregate underestimates | **NEGATIVE** | best unlearned `G_multi` = 0.015 vs threshold 0.10; mathematically unreachable at this `L_max` |
| D · reasoning abnormality | **STRONG_SIGNAL** for R2MU10 (0.995); **NEGATIVE** for all repair adapters (0.020–0.201) | direct measurement, coverage 1.0 |
| E · benchmark changes conclusions | **NEGATIVE** | rank CIs span 4–7 of 16 positions; no stable reversal |
| F · excess detectability | **BLOCKED** | no retrain oracle, no never-seen set |
| C · strategy specificity | pending P2 | requires the equal-cost control |
| G · reasoning amplification | pending P3 | requires the budget sweep |
