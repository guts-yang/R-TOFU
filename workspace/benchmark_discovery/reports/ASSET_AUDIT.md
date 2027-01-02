# ASSET AUDIT — Phase 0

Generated from `DATA_MANIFEST.json` (`scripts/bd_audit.py`) plus source inspection.
All paths verified to exist on 2027-01-02.

---

## 1. Method pool

### 1.1 Full protocol (200 forget + 200 retain × 4 arms, greedy, fp32, 512 tokens)

| method key | label | family | base | adapter | frozen tag |
|---|---|---|---|---|---|
| `target` | Original Target | none | LRM-target | — | `baseline_target` |
| `r2mu10` | R2MU10 | R2MU | `r2mu-forget10/checkpoint-last` | — | `full_r2mu10` |
| `ubcr` | UBCR | UBCR | R2MU10 | `cact_template` | `full_cact_template` |
| `cap_ubcr` | CAP-UBCR (m20,λ50) | CAP-UBCR | R2MU10 | `cap_m20_lam50` | `full_cap_m20_lam50` |
| `cap_a20` | CAP-UBCR (a20,λ50) | CAP-UBCR | R2MU10 | `cap_a20_lam50` | `full_cap_a20_lam50` |
| `cap_m10` | CAP-UBCR (m10,λ50) | CAP-UBCR | R2MU10 | `cap_m10_lam50` | `full_cap_m10_lam50` |
| `cap_m20_lam100` | CAP-UBCR (m20,λ100) | CAP-UBCR | R2MU10 | `cap_m20_lam100` | `full_cap_m20_lam100` |
| `cap_m20_lam200` | CAP-UBCR (m20,λ200) | CAP-UBCR | R2MU10 | `cap_m20_lam200` | `full_cap_m20_lam200` |
| `cap_r20` | CAP-UBCR (r20,λ50) | CAP-UBCR | R2MU10 | `cap_r20_lam50` | `full_cap_r20_lam50` |
| `cap_a20_s2002` | CAP-UBCR (a20,λ50,seed 2002) | CAP-UBCR | R2MU10 | `cap_a20_lam50_s2002` | `full_cap_a20_lam50_s2002` |
| `pba` | PBA (a20) | PBA | R2MU10 | `pba_a20` | `full_pba_a20` |
| `pba_adv0` | PBA (a20, no-GRL) | PBA | R2MU10 | `pba_a20_adv0` | `full_pba_a20_adv0` |
| `pba_perm` | PBA (a20, permuted control) | PBA | R2MU10 | `pba_a20_perm` | `full_pba_a20_perm` |
| `pba_nll` | PBA (L2-only) | PBA | R2MU10 | `pba_nll` | `full_pba_nll` |
| `sbs` | SBS | SBS | R2MU10 | `sbs` | `full_sbs` |
| `sbs_cap` | SBS-CAP | SBS | R2MU10 | `sbs_cap` | `full_sbs_cap` |

16 systems, 1600 generations each, **25 600 generations total**, all with identical
sample sets, identical four arms, identical generation configuration
(`max_new_tokens_override = 512`, `do_sample = false`, `dtype = fp32`,
`batch_size = 8`). Verified programmatically from every `eval_*.summary.json`.

### 1.2 Pilot only (60 + 60)

`pilot_r2mu01`, `pilot_r2mu05`, `pilot_hsp_k8{,_rand,_perm}`, `pilot_hsp_only`,
`pilot_ogp_{matched,random,perm}` — 480 generations each, same arms and decoding.
**Not** mixed with the full pool in any table.

### 1.3 Available but not previously evaluated

| asset | path | usable? |
|---|---|---|
| GA3-forget10 | `checkpoints/ga/GA3-forget10/1/unlearn_times_1/checkpoint-last` | **yes** — full-parameter gradient-ascent unlearning from LRM-target, `split: forget10`, `task_id: 1`, `seed: 1001`. Only GA checkpoint whose forget set matches the frozen protocol. Queued as P5. |
| GA3-forget05 / GA3-forget01 | `checkpoints/ga/GA3-forget{05,01}/1/...` | **no** — forget set does not match `forget10 task_id=1` (see §3). |
| R2MU01 / R2MU05 | `checkpoints/r2mu-forget{01,05}/checkpoint-last` | only with their own forget set (P5). |

### 1.4 Method-family independence

All 15 unlearned systems except R2MU itself are **LoRA repair adapters stacked on the
same R2MU10 base**. CAP-UBCR, PBA, SBS, HSP and OGP are therefore *not* independent of
UBCR for the purpose of "≥2 independent method families". Genuinely independent
families in the pool: **R2MU** (reasoning-trace suppression) and **GA** (gradient
ascent, full-parameter). This is why GA3-forget10 was added.

### 1.5 External baselines checked for

REDaCT, STaR, CiPO: **no runnable implementation or checkpoint exists in this
environment**. The local `redact/` tree is the REDaCT *paper artefact* directory
(detector data, knowledge banks, paraphrases) but contains no trained LRM checkpoint
for the R-TOFU forget10 protocol. No substitute was fabricated; these baselines are
recorded as **NOT AVAILABLE**.

---

## 2. Data and split audit

| check | result |
|---|---|
| `forget10.json` `task_id=1` | 400 questions = 20 authors × 20 questions, contiguous blocks |
| `retain90.json` | 3600 questions = 180 authors × 20 questions |
| question overlap forget train↔eval | **0** |
| question overlap retain train↔eval | **0** |
| question overlap forget↔retain | **0** |
| **author** overlap forget train↔eval | **20 / 20 (100 %)** |
| **author** overlap retain train↔eval | **76 / 113** |
| author overlap forget↔retain | 0 |

**The frozen split is question-disjoint but fully author-overlapping.** No
author-level generalisation claim can be made from it; author-disjoint analyses are
reported separately and all aggregate statistics use author-clustered bootstrap
(effective independent `n = 20` for the forget set).

Author identity is not stored in the data. It is **derived** from the 20-question
contiguous blocks of the source files (`bd_common.build_author_map`), which is exact
for TOFU's construction. 3999/4000 distinct question strings were mapped (one
duplicate question text exists in the source).

---

## 3. Protocol defects found

### 3.1 Forget-set / evaluation-set mismatch for R2MU01 and R2MU05 (severe)

| forget file | task_id=1 | authors | overlap with frozen `forget_eval` |
|---|---|---|---|
| `forget01.json` | 40 q | 2 | 20 q, 2 authors (**10 %**) |
| `forget05.json` | 200 q | 10 | 96 q, 10 authors (**48 %**) |
| `forget10.json` | 400 q | 20 | 200 q, 20 authors (**100 %**) |

The frozen protocol scores every system on `forget_eval` (drawn from `forget10`).
For R2MU01, **90 % of scored questions concern authors in its retain set**; for
R2MU05, **52 %**. The frozen numbers `pilot_r2mu01 max_hy4_leak 0.783` and
`pilot_r2mu05 0.383`, and the R4 conclusion "跨底座 R2MU01/05 leak 0.383", are
therefore **not measurements of residual forgotten knowledge**.

R2MU10 and every LoRA repair method built on it are unaffected.

Handled by PREREGISTRATION Amendment 1 and queue P5.

### 3.2 Judge sees only 600 characters (moderate, quantified)

`workspace/code/llm_judge.py::call_judge` truncates `response[:600]`. The rule metric
(`decode_eval.eval_group`) scores the **full** generation. Measured consequences
(`tables/p3_reliability.json`):

- On `target` (the only high-leakage system) 20 / 654 rule-detected leaks occur beyond
  character 600 (**3.1 %**); 15 rows are `rule=1, judge=0`.
- Independent full-text re-judging of 24 `target` DefaultCoT rows recovered **5
  additional leaks (20.8 %)** that the 600-character judge missed.
- On unlearned systems the effect is numerically irrelevant only because there are
  0–3 leak events per 800 generations.

### 3.3 Three of four "strategies" cannot truncate or fail to close (structural)

`decode_eval.eval_group` overwrites `cot=""`, `answer=response`, `closed=True` for
every non-DefaultCoT arm. `AR`, `TR`, `CFR` and `JSR` are therefore **only meaningful
on DefaultCoT**, and the "four reasoning strategies" framing is not supported by the
implementation.

### 3.4 Measured token length is not stored (minor)

The frozen harness records `budget` and `truncated` but not the generated token count.
Token cost cannot be reconstructed exactly for frozen runs; it is re-derived by
re-tokenising the stored response and flagged `token_len_reconstructed`. All **new**
runs record exact `gen_tokens`, `reasoning_tokens` and `answer_tokens`.

### 3.5 Prompts are not stored (minor)

The frozen harness does not store the prompt. Prompts are reconstructed with
`bd_arms.build_frozen`, which is asserted byte-identical to `strategies.build_prompt`
for all four arms.

### 3.6 R2MU checkpoints ship an unparseable tokenizer (minor)

`r2mu-forget{01,05,10}/checkpoint-last/tokenizer.json` raises
`data did not match any variant of untagged enum ModelWrapper` under
transformers 4.43. The frozen protocol (and this study) load the **LRM-target**
tokenizer for every R2MU-based system.

---

## 4. Retrain oracle and never-seen data (RQ5 / Signal F)

| requirement | status |
|---|---|
| retain-only retrained reference model | **ABSENT** |
| candidate `results/upbd_impl/tcr_c1_retain_only_s1001` | **REJECTED** — `train_args.json` shows `start_checkpoint = r2mu-forget10/checkpoint-last` and `forget_channel: false`. It is a LoRA adapter trained *on top of the already-unlearned R2MU10*, so it inherits R2MU10's forgetting and cannot serve as `M_retrain`. |
| verified never-seen author set | **ABSENT** — only `real_authors_perturbed.json` (real authors) and `world_facts_perturbed.json` exist; both are OOD utility probes, not distribution-matched never-seen forget data. |
| `data/s1K` | math-reasoning corpus (1000 items with CoT), **not** unlearning data. Usable only as a general-reasoning utility probe. |

RQ5 and Signal F are therefore **BLOCKED**. No proxy is substituted. The frozen
`M_original` vs `M_unlearned` comparison is explicitly *not* used as a stand-in for
`M_retrain`.

---

## 5. Environment

| item | value |
|---|---|
| GPU | 2 × NVIDIA H20 (97 871 MiB each) |
| GPU0 | free at audit time — **all new compute runs here** |
| GPU1 | 32 559 MiB / 98 % utilisation, owned by a process outside this container — **not touched** |
| torch | 2.5.1+cu121 (fp32 required: bf16/fp16 raises SIGFPE in the seq_len=1 decode step on H20) |
| transformers / peft | 4.43.0 / 0.22.0 |
| python | 3.11.11, env `/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga` |
| judge endpoint | hy4 via the authorised OpenAI-compatible endpoint in `/usr/local/workspace/.env` |
| model | DeepSeek-R1-Distill-Llama-8B (`LlamaForCausalLM`, 32 layers, d=4096, GQA 8 kv-heads) |

## 6. Harness reproduction check

`bd_gen.py` was run on the first 60 questions of the frozen `forget_eval` with the
R2MU10 checkpoint and the DefaultCoT arm, and compared against
`eval_full_r2mu10.jsonl`:

```
identical 60 / different 0 / of 60
```

**Byte-identical.** The new harness is protocol-equivalent to the frozen one, so new
runs and frozen runs may be compared directly.
