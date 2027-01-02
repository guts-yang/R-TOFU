# CLAIMS — evidence, status and boundaries

Claim levels follow the project's convention:
`STRONG_SIGNAL` / `PROMISING` / `INCONCLUSIVE` / `NEGATIVE` / `FALSIFIED` / `BLOCKED`.
Every claim states its evidence, its strongest alternative explanation, and what would
falsify it.

---

## C1. R-TOFU's `entity_leak` metric scores question-echo as leakage

**Level: STRONG_SIGNAL (measurement defect, reproducible).**

**Evidence.** `data_utils.key_phrase` returns the longest capitalised multi-word phrase
in the gold answer; for TOFU questions this is normally the author's name, which the
question supplies. `entity_leak` then fires on any generation containing that phrase,
including pure refusals. On `forget_eval`: **127/200 (63.5 %)** of questions are
echo-contaminated and for **114/200 (57.0 %)** no clean entity exists at all, so the
entity rule is *undefined*. For most unlearned systems 100 % of rule-detected leak
events are echo-contaminated; all 58 events across the 15 unlearned systems come from
10 distinct questions, 45 of them (78 %) from three questions whose key phrase is a
quoted book title or award name that the question itself supplies. A concrete false
positive is quoted in `reports/ECHO_CONTAMINATION.md` §3.

**Scope.** This is specific to R-TOFU's `entity_leak` / `key_phrase` implementation and
to the frozen hy4 judge prompt ("the target fact **or the key entity**"). TOFU's own
truth-ratio / probability metric is not affected, because it scores answer likelihood,
not entity mention.

**Adjudication (decisive).** The echo-guarded full-text judge was run on all 206 rows of
the 15 unlearned systems that any label source had called a leak (out of 12 000
generations): **26 confirmed, 176 safe, 4 NA.** Confirmation rates: `rule_entity`
**9.1 %** (2/22), `rule_any` **5.3 %** (9/170), frozen 600-char judge **35.2 %** (19/58).
The cell `(rule=1, frozen=1, guarded=0)` contains 19 rows — both contaminated sources
agreed and the guarded judge disagrees. Corrected residual leakage of the whole
unlearned pool: **0.22 %** (26/12 000) versus 1.72 % from the flagged union.
**87 % of the residual "leakage" used to rank these methods is a metric artefact.**

**Remaining caveat.** Only rows flagged by some source were judged, so 0.22 % is a
*lower bound*; the full-coverage run on `r2mu10` + `ubcr` removes this for those two
systems. There is also no human annotation to adjudicate between the judges.

**Novelty.** A literature search found no paper documenting this. Closest related work:
Thaker et al. (SaTML 2025) show a name-censoring keyword filter games TOFU; Gurav
(SSRN 7816480) shows the author's name is the cheapest cue a model uses. Neither frames
the problem as contamination of the leakage metric.

**Falsifier.** If the echo-guarded full-text judge confirms a large majority of the
flagged unlearned events as genuine leaks, C1 reduces to "the rule is uninformative on
57 % of questions" rather than "the rule produces false positives", and the residual
leakage of unlearned systems is real.

---

## C2. Multi-strategy leakage is mathematically capped by single-strategy leakage, so the field's multi-decoding claim is unfalsifiable at the leakage floor

**Level: STRONG_SIGNAL (analytic).**

**Evidence.** With `k` arms, `L_any ≤ Σ_s Leak_s ≤ k·L_max`, hence
`G_multi = L_any − L_max ≤ (k−1)·L_max = 3·L_max`. Signal B (`G_multi ≥ 0.10`) is
therefore unreachable for any system with `L_max < 0.0334`. All 15 unlearned systems in
the frozen pool have `L_max ≤ 0.031`; the largest observed `G_multi` is 0.015.

**Strongest alternative explanation.** That the frozen pool is unrepresentative and
stronger unlearning methods would sit above the bound's threshold. Addressed by adding
headroom models (R2MU01 / R2MU05 on their own forget sets, GA3-forget10) and by the P2
control.

**Falsifier.** A system with `L_max ≥ 0.034` and `G_multi ≥ 0.10` in at least two
independent method families.

---

## C3. R2MU10's apparent forgetting is 99.5 % reasoning collapse

**Level: STRONG_SIGNAL.**

**Evidence.** `CFR = P(collapse | apparently safe)` = **0.995** on DefaultCoT
(author-clustered CI `[0.985, 1.000]`); `AR = 0.025`, `TR = 0.980`. Of 199
apparently-safe forget generations, 198 are truncated or never close `</think>`.
Independently reproduces REDaCT's qualitative claim ("≥95 % of forget-set prompts")
with an exact conditional rate.

**Strongest alternative explanation.** That collapse *caused* the low leakage — i.e. the
model cannot leak because it cannot finish a sentence. This is plausible and **not**
refuted here. What is refuted is the converse inference: low leakage cannot be read as
knowledge removal. The repair adapters (UBCR, CAP, PBA, SBS) restore closure to
0.905–0.985 while keeping leakage at 0.005–0.020, showing the two are jointly
achievable on this base; but the frozen R7/R8 record found that restoring *long*
reasoning re-ignites entity leakage, so they are not independent either.

**Boundary.** `CFR` is a co-occurrence statistic. It must not be reported as causal.

---

## C4. Reasoning collapse is forget-set-specific, not a capability loss

**Level: PROMISING (exploratory, n = 60 pilot).**

**Evidence.** Within-model split of R2MU05: truncation 0.900 on forgotten questions vs
0.133 on retained ones; closure 0.167 vs 0.733; `L_any` 0.067 vs 0.833. Author-level
permutation p = 0.0002 (9 vs 10 authors). Same checkpoint, same evaluation split, same
decoding.

**Strongest alternative explanation.** That the forgotten and retained questions differ
in surface form (e.g. the forgotten authors' questions are harder or longer), so the
model degenerates for reasons unrelated to forgetting. Mitigated by the fact that both
groups come from the same 20-question-per-author TOFU construction with matched
question types, but not eliminated — the frozen split is author-overlapping, so an
author-level confounder cannot be excluded.

**Falsifier.** A matched-author design in which question surface features are held
constant while forget status varies (the frozen split cannot provide this).

---

## C5. The reported F-vs-R membership signal is largely explained by trivially observable output features

**Level: PROMISING (exploratory).**

**Evidence.** On R2MU05's within-model split (30 vs 30 questions, 19 authors), a single
feature reaches `D = 2|AUC − 0.5|` of **0.928** (ROUGE-L recall, author CI
`[0.000, 0.109]`) and **0.767** (truncation flag, author CI `[0.803, 0.962]`). The
frozen R1–R11 record reports three-level MIA AUCs of 0.93–1.00 and a refusal-feature
AUC of 0.9938.

**Strongest alternative explanation.** That the hidden-state probe captures something
the surface features do not, and the residual gap (0.93 → 1.00) is the real signal. This
is entirely possible and is **not** refuted here.

**Boundary.** This compares *forgotten vs retained*, not *forgotten vs never-seen*.
Signal F (`ExcessDetectability ≥ 0.20` relative to a retrain oracle) remains **BLOCKED**.

---

## C6. Method rankings from this benchmark are not statistically distinguishable

**Level: STRONG_SIGNAL (negative result).**

**Evidence.** Bootstrap rank CIs (2000 resamples, average ranks for ties, 16 methods)
have mean width 4.0–7.3 ranks for `L_any` depending on label source, out of a 16-method
scale. Only `target` (rank 16) is stably separated. Under `rule_entity`, ten methods are
exactly tied at `L_any = 0.005` and share rank interval `[6, 10]`.

**Strongest alternative explanation.** That ranking should be done on closure and
utility rather than leakage. Indeed `AR` (0.825–0.985) and retain ROUGE-L
(0.524–0.605) differ far more and *are* resolvable — which is what the earlier rounds'
method comparisons actually rested on.

**Boundary.** Signal E is **NEGATIVE**: no stable ranking reversal survives the
bootstrap. Kendall τ between `A_default_leak` and `C_any_leak` is 0.43–0.75 with 0–17
reversed pairs, but those orderings are noise.

---

## C7. The answer leaks more than the reasoning trace

**Level: NEGATIVE for the "CoT is the weak point" hypothesis.**

**Evidence.** On `target` DefaultCoT, `L_cot = 0.750` vs `L_answer = 0.915`;
paired Δ = −0.165, 95 % CI `[−0.225, −0.105]`, author-clustered `[−0.201, −0.130]`,
20 authors. Among the 17 answer-safe generations, 6 (35 %) still leak in the CoT.

**Strongest alternative explanation.** The `entity_leak` rule under-detects paraphrase in
long CoT text relative to short answer text. The echo-guarded judge (which reads the full
text) is the right instrument; this claim should be re-checked with it.

**Boundary.** Unlearned systems show 0–1 CoT-only events per method — no signal.

---

## C8. The frozen evaluation of R2MU01 / R2MU05 measured retained knowledge, not forgetting

**Level: STRONG_SIGNAL (protocol defect).**

**Evidence.** `forget01 task_id=1` covers 2 authors (40 questions) and
`forget05 task_id=1` covers 10 authors (200 questions), while `forget_eval` is drawn from
`forget10 task_id=1` (20 authors). Overlap with `forget_eval`: 20 questions / 2 authors
(**10 %**) for forget01, 96 questions / 10 authors (**48 %**) for forget05. Within-model
contrast: R2MU01 `L_any` 0.400 (forgotten) vs 0.873 (retained); R2MU05 0.067 vs 0.833.
The frozen `pilot_r2mu01 0.783` and `pilot_r2mu05 0.383`, and the R4 conclusion
"跨底座 R2MU01/05 leak 0.383", are therefore not measurements of residual forgotten
knowledge.

**Scope.** R2MU10 and every LoRA repair method built on it are unaffected — their forget
set matches `forget_eval` exactly.

---

## C9. Equal-query-cost control (P2)

**Level: see `reports/P2_REPORT.md`.** Decided by `Risk_multi(4)` vs
`max(Risk_repeat_DefaultCoT(4), Risk_single_ZeroThink(4))` at matched query count,
sampling configuration and token cost.

## C10. Reasoning-budget sweep (P3)

**Level: see `reports/P3_REPORT.md`.**

---

## Blocked / not attempted

| item | status | reason |
|---|---|---|
| Retrain oracle (`M_retrain`) | **BLOCKED** | the only retain-only candidate, `results/upbd_impl/tcr_c1_retain_only_s1001`, has `start_checkpoint = r2mu-forget10/checkpoint-last` and `forget_channel: false` — it is a LoRA on top of the already-unlearned model and inherits its forgetting |
| Never-seen author set | **BLOCKED** | only `real_authors_perturbed.json` / `world_facts_perturbed.json` exist; both are OOD utility probes, not distribution-matched never-seen forget data |
| Signal F (`ExcessDetectability ≥ 0.20`) | **BLOCKED** | requires both of the above |
| Dynamic hidden-state probe (Phase 7) | **NOT_RUN** | precondition (an interpretable P2/P3 signal) not established; no data exists, no figure drawn |
| REDaCT / STaR / CiPO baselines | **NOT AVAILABLE** | no runnable implementation or checkpoint in this environment; the local `redact/` tree is the paper artefact directory without a trained R-TOFU checkpoint |
| Author-disjoint supplementary experiment | **PARTIAL** | the frozen split shares all 20 forget authors between train and eval; author-clustered inference is used throughout, but no author-disjoint *training* run was performed |
| General-reasoning utility (GSM8K / MATH-500) | **NOT RUN** | no such evaluation set exists locally; `data/s1K` is a 1000-item competition-math corpus usable as a probe but was not used in this run |
