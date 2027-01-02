# MASTER STATUS — LRM Unlearning Benchmark Discovery

Started 2027-01-02T09:16Z. GPU: **GPU0 only** (GPU1 is occupied by an external job and
was never touched). Frozen R1–R11 artefacts under
`/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/` were read only.

---

## 1. Reproduction commands

```bash
PY=/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python
cd /usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/benchmark_discovery/scripts

# unit tests for M1-M13 (49 hand-derived assertions)
$PY bd_test_metrics.py

# Phase 0 asset audit + manifest
$PY bd_audit.py

# P0 metrics, reliability, rankings, CoT-vs-answer, echo contamination
$PY bd_p0.py
$PY bd_p3.py
$PY bd_m13.py
$PY bd_cot_answer.py
$PY bd_echo.py
$PY bd_cluster_ci.py
$PY bd_within_model.py --tag pilot_r2mu01 --own-forget forget01_task1
$PY bd_within_model.py --tag pilot_r2mu05 --own-forget forget05_task1
$PY bd_surface_mia.py

# P2 equal-cost control (label sources: rule_clean | rule_entity | judge_guarded)
$PY bd_p2.py --models r2mu05 --split forget05_task1 --label-source rule_clean

# P3 budget sweep
$PY bd_p3_budget.py --models target,r2mu05 --label-source rule_clean

# figures
$PY bd_figures.py
```

## 2. GPU queues

| queue | script | status |
|---|---|---|
| master v2 | `run_master_queue_v2.sh` | running |
| judge | `run_judge_queue.sh` | running |

Master queue stages, in priority order:

| stage | content | status |
|---|---|---|
| A | P2 equal-cost control, R2MU05 on its **own** forget set (`forget05_task1`, n=60) | running |
| B | P3 reasoning-budget sweep, `target` + `r2mu05` (n=60, 7 budgets) | queued |
| C | P5 protocol-correct full evaluations: R2MU01 on `forget01_task1` (n=40), R2MU05 on `forget05_task1` (n=200), GA3-forget10 on the frozen split (200+200) | queued |
| D | P4 matched-length random-prefix control | queued |
| E | P2 on the frozen `forget_eval` split (comparability with R1–R11) | queued |
| F | P2 on R2MU01's own forget set (n=40, underpowered) | queued |
| G | P3 budget sweep on `r2mu10`, `ubcr`, `pba` | queued |
| H | retain-side probes: R2MU01/R2MU05 on `forget_eval` + `retain_eval` | queued |

Judge queue stages:

| stage | content | status |
|---|---|---|
| 1 | echo-guarded full-text judge on the 206 rows of the 15 unlearned methods that some label source already called a leak | running |
| 2 | echo-guarded judge, `target`, all 800 forget rows | queued |
| 3 | echo-guarded judge, `r2mu10` + `ubcr`, full coverage | queued |
| 4 | echo-guarded judge, `target` DefaultCoT, CoT-only and answer-only regions | queued |

## 3. Completed work

| item | artefact |
|---|---|
| Protocol reproduction check | 240/240 generations byte-identical to `eval_full_r2mu10` |
| Asset audit | `reports/ASSET_AUDIT.md`, `DATA_MANIFEST.json`, `DATA_MANIFEST_rows.jsonl` (25 600 rows) |
| Design + differentiation matrix | `DESIGN.md` |
| Preregistration + 3 amendments | `PREREGISTRATION.md` |
| Metric implementation + unit tests | `scripts/bd_metrics.py`, `scripts/bd_test_metrics.py` (49/49 pass) |
| M1–M13 on the frozen pool | `tables/p0_metrics.json`, `tables/p0_headline.csv` |
| Judge reliability audit | `tables/p3_reliability.json`, `tables/p3_coverage.csv` |
| Rank stability | `tables/m13_rank_ci.json` |
| CoT vs answer | `tables/cot_vs_answer.{json,csv}` |
| Echo contamination | `reports/ECHO_CONTAMINATION.md`, `tables/echo_contamination.{json,csv}` |
| Author-clustered CIs | `tables/p0_clustered_ci.{json,csv}` |
| Within-model forgotten/retained contrast | `tables/within_model_pilot_r2mu0{1,5}.{json,csv}` |
| Surface-feature MIA | `tables/surface_feature_mia.{json,csv}` |
| Figures 1–6 | `figures/fig0{1..6}_*.{pdf,png,csv}` |
| Figures 7–11 | **not produced** — see `figures/NOT_COMPLETED.md` |

## 4. Key findings so far

1. **Protocol reproduction:** the new harness is byte-identical to the frozen one on
   240/240 generations.
2. **The four "reasoning strategies" are one free-CoT arm plus three prefilled-closure
   prompts.** `AR`/`TR`/`CFR`/`JSR` exist only on `DefaultCoT`.
3. **The R-TOFU leakage metric is contaminated by question echo**: 63.5 % of
   `forget_eval` questions have a key phrase already present in the question, and for
   57.0 % the entity rule is undefined. Most unlearned systems have 100 % of their
   rule-detected leak events echo-contaminated. No paper documents this.
4. **All 15 unlearned systems sit at the leakage floor** (0–6 events per 800
   generations), and the bound `G_multi ≤ 3·L_max` makes Signals A and B unreachable.
5. **R2MU10's apparent forgetting is 99.5 % reasoning collapse** (Signal D).
6. **Collapse is forget-set-specific**: R2MU05 truncates on 90.0 % of forgotten
   questions vs 13.3 % of retained ones.
7. **A single surface feature reproduces most of the reported MIA signal**
   (`D = 0.77–0.93`).
8. **Method rankings are not statistically distinguishable** (Signal E NEGATIVE).
9. **The frozen evaluation of R2MU01/R2MU05 measured retained knowledge**, not
   forgetting.

## 5. Blocked

| item | reason |
|---|---|
| Retrain oracle | the only retain-only candidate starts from R2MU10 and inherits its forgetting |
| Never-seen author set | none exists in the asset pool |
| Signal F | requires both |
| Dynamic hidden-state probe (Phase 7) | precondition not established; not run, no figure drawn |
| REDaCT / STaR / CiPO baselines | no runnable implementation or checkpoint available |

## 6. Environment

| item | value |
|---|---|
| GPU | 2 × NVIDIA H20, 97 871 MiB each |
| GPU0 | used exclusively by this study |
| GPU1 | 32 559 MiB / 98–99 % utilisation, external process — **not touched** |
| torch / transformers / peft | 2.5.1+cu121 / 4.43.0 / 0.22.0 |
| python | 3.11.11, env `/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga` |
| matplotlib | installed to `results/benchmark-discovery-20270102/pydeps` |
| judge | hy4 via the authorised OpenAI-compatible endpoint |
| dtype | fp32 (bf16/fp16 raises SIGFPE in the seq_len=1 decode step on H20) |
