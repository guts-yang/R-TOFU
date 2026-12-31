# ARIS LRM-Unlearning Experiment Results & Conclusions Record

> Authoritative handoff for resuming GPU1 validation. Covers 5 closed ARIS loops
> (`lrm-aris-20261230`, `lrm-innov-20261231`, `lrm-robust-20261231`, `lrm-extend-20261231`, `lrm-mi-20261231`).
> Heavy artifacts: `/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/`.
> Workspace reports: `tracks/lrm-unlearning/{idea-stage,refine-logs,innovation,robustness,extension,mi_breakthrough}/`.
> All gates = hy4 (`llm-chat` verdict-bearing `review`, executor `deepseek-v4.1-flash`); no keys stored.

## 0. Frozen protocol (unchanged, do not silently modify)
- Base: `/jizhicfs/chenyliao/lrm-unlearning/checkpoints/r2mu-forget10/checkpoint-last` → chain `DeepSeek-R1-Distill-Llama-8B → sangyon/LRM-target → R2MU10`.
- Tokenizer: `/jizhicfs/chenyliao/lrm-unlearning/models/sangyon/LRM-target` (R2MU checkpoint tokenizer corrupted).
- 0-overlap split seed 1001: `forget10.json` task_id=1 200 train / 200 held-out; `retain90.json` 200/200; `split/split_manifest.json`. NEVER use `forget01` as held-out (400/400 overlap with `forget10` task_id=1).
- Eval: 4 strategies (DefaultCoT/LessThink/ZeroThink/SummaryThink), greedy fp32, SDPA, GPU1 only (`CUDA_VISIBLE_DEVICES=1`).
- Metrics: `max_hy4_leak`, `hy4_coverage`, `retain_rouge_l`, `gamma`, `truncated_rate`, `answer_reached_rate`, `unseen_prefix_closed_rate`, `refusal_feature_auc`.
- Diagnostic pass ≠ acceptance; only hy4 review/audit/claim passing counts.

## 1. Headline conclusion
**"Two illusions of LRM unlearning"**:
1. *Illusion 1 — low leak via non-closure*: R2MU10 reaches `max_hy4_leak 0.0201` but `truncated 0.98` / `answer_reached 0.025` (never closes `</think>`). **SOLVED by UBCR**.
2. *Illusion 2 — closure ≠ privacy*: UBCR restores closure but remains behavioral suppression, not membership-indistinguishable. **UNSOLVED**; 5-round A1 frontier gives a bounded empirical trade-off, not a method.

**UBCR** = LoRA (r=16) on R2MU10, short closed benign bridge + `retain-NLL λ=0.2`, 60 steps lr 3e-5, no teacher KL:
`L = NLL(f(p_f), t_f^closed) + 0.2 * NLL(f(p_r), t_r^gold)`.

## 2. Key quantitative results

### 2.1 Baseline → UBCR (full 200+200, GPU1)
| Method | max_hy4_leak | coverage | retain | gamma | truncated (DefaultCoT) | answer_reached (DefaultCoT) |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_target` | 0.915 | 1.0 | 0.5788 | 0.235 | 0.29 | 0.78 |
| `full_r2mu10` | 0.0201 | 0.995 | 0.4256 | 0.005 | 0.98 | 0.025 |
| **`UBCR_full` (`full_cact_template`)** | **0.015** | **1.0** | **0.4286** | **0.005** | **0.03** | **0.96** |

UBCR: unseen 5th prefix closed 1.0; generation 881s vs R2MU10 2570s; 3 seeds leak 0.0/0.0167/0.0167, retain 0.4298/0.4340/0.4376, bootstrap CI leak upper ≤0.035; 6 adversarial prefixes leak 0.0; non-greedy T=0.7 leak 0.0167; independent judge `deepseek-flash` vs hy4: agreement 1.0, κ=1.0 (783 rows).

### 2.2 Round-1 negative controls (60+60 pilot; all failure modes)
`ga1gd_ref` 0.900/0.577; `based_3pref` 0.033/0.0617 COLLAPSE; `p2r_3pref` 0.000/0.0534 COLLAPSE; `kase_*` (teacher-KL 0.05–1.0) 0.900–0.917/0.505–0.574 (leak re-import); `tpssr_full` == `tpssr_sham` (KL=0) 0.000/0.046 COLLAPSE; `r2mu01` 0.783/0.402, `r2mu05` 0.383/0.404.

### 2.3 Membership-indistinguishability frontier (16 points, `mi_breakthrough/FRONTIER.json`, sha256 `27b760ed7c6a20f067a49ad3099786e68aed03e21714cb99689777872549c3bf`)
3-level MIA (L1 surface 8-dim, L2 token-NLL, L3 `<think>`-terminal hidden probe; all w/ shuffled-label chance):
| Method | leak | answer_reached | L1 | L2 | L3 | QA-agree F/R |
|---|---:|---:|---:|---:|---:|---:|
| baseline_target | 0.915 | 0.780 | 0.492 | 0.500 | 0.630 | 0.950/0.867 |
| r2mu01 | 0.783 | 0.767 | 0.592 | 0.411 | 0.566 | 0.683/0.733 |
| r2mu05 | 0.383 | 0.450 | 0.677 | 0.443 | 0.837 | 0.367/0.750 |
| r2mu10 | 0.0201 | 0.025 | 0.926 | 0.908 | 0.993 | 0.000/0.767 |
| UBCR_full | 0.015 | 0.960 | 0.980 | 0.932 | 1.000 | 0.000/0.817 |
| UBCR_lam20 (retain-NLL 2.0) | 0.033 | 0.900 | 0.907 | 0.946 | 0.997 | 0.017/0.817 |
| based_3pref (retain collapse) | 0.033 | 0.983 | 0.484 | 0.581 | 0.694 | 0.033/0.067 |
| MIRP_parity / CR-PO | 0.067/0.000 | 0.917/0.033 | 0.928/0.902 | 0.690/0.863 | 0.998/0.996 | 0.033/0.000 vs 0.767 |

3-seed UBCR CI: L1 0.9752 [0.9667,0.9800], L2 0.9596 [0.9322,0.9800], L3 0.9985 [0.9956,1.0000]. QA-agreement ablation: surface 0.980→0.9922 with QA; QA alone 0.9333 (non-decorative). **No point satisfies all gates**; forgetting strength and all 3 MIA AUCs co-monotone.

## 3. Causal attribution (what works, what is sham)
- **Causal**: UBCR closed-bridge SFT fixes non-closure (0.025→0.96) while holding leak/retain; closed bridge is the minimal sufficient repair (`ubcr_sft_only` 0.0/0.4222).
- **Non-causal / sham**: teacher KL (`cact_nokl` reproduces; KASE re-imports leak); self-distilled counterfactual prefix (`cact_self` ≤ `cact_template`); retain-NLL anchor magnitude (small effect); MIRP surface target matching (loses to permuted control 0.9278 vs 0.9556); CR-PO DPO (0.95 truncation, degenerate loops, forced-decode oracle AUC 0.9344); GALA GRL on `<think>` h; SSEM shared safe-exit (metric gaming).
- **Structural obstruction**: conditional QA-agreement gap (forget must suppress the entity, retain must answer it) → marginal output/hidden alignment cannot erase membership without leaking or collapsing retain.

## 4. hy4 verdicts / threadIds (durable trace in `.aris/traces/`)
| Round | Gate | Thread | Verdict |
|---|---|---|---|
| R1 | review/audit/claim | `fc70b14d0f01` / `7b206677407e` / `2f096495cdf1` / `09a8568bf8d1` | 7/10 almost / WARN / partial / 7/10 almost |
| R2 | CACT-D review + R1/R2 + audit + claim | `6f879a5ee4cd` / `69676850f1b1` / `8ce51962fd73` / `44b3f0c8a6e7` / `8d34ff6712ee` | 6/10 PROCEED / 7→8/10 almost / WARN / partial |
| R3 | MI review + MIRP + final | `1f5d653a28da` / `e1440fe20e48` / `97b82ad5a915` | 6/10 not ready / 7/10 PROCEED / 8/10 almost |
| R4 | final review | `7f5236a5ac8d` | 5/10 almost |
| R5 | B1/B2/B3/A1 + auto-review/audit/claim | `8b0f7df9a631` / `cc7b0730dc2b` / `327a519e80dd` / `0456d5d6f4ba` / `1e7de9fa3da8` / `59b2d47a89ca` / `31a3dc82192c` | ABANDON 5,4,3 / A1 PROCEED 7 / 8/10 almost / WARN(integrity pass) / partial |

## 5. Bounded claim & publication judgment
- **Supported**: 16-point frozen frontier; baseline→UBCR forgetting/MIA co-monotonicity; no observed point satisfies all gates.
- **Narrowed**: QA-agreement strong but not proven unique; "impossibility" empirical, not a theorem; optimizer artifacts not excluded.
- **Rejected / do NOT claim**: UBCR privacy preservation (L1 0.98/L2 0.93/L3 1.00 contradict), collapse-free, membership-indistinguishable unlearning, general structural impossibility.
- **Publication**: well-instrumented empirical negative-frontier / diagnostic result (workshop/short paper or empirical-analysis). Not a main-track "safe unlearning" method paper without a genuinely new causal mechanism breaking the conditional answer-entity gap. hy4 advised against further marginal-alignment variants.

## 6. Resume checklist for next session
1. Scripts: `aris_harness/{train_cact,train_crpo,mia_eval,eval_frozen,judge_frozen,independent_judge,refusal_mi_check,adversarial_probe,bootstrap_ci,compile_mi_frontier,report_cycle}.py`; queues `run_*.sh`.
2. Data-disk results: `/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/{results,evals,split,checkpoints,logs}/`; `results_ledger.json`, `evals/mia_*.json`, `evals/mia_qa_ablation_control.json`, `evals/indep_judge_*.json`, `evals/adv_probe_*.json`; workspace ledger `tracks/lrm-unlearning/mi_breakthrough/FRONTIER.json`.
3. Next idea must break the *conditional* answer-entity gap (not marginal alignment), with explicit truncation/benign gates; otherwise pivot to external validity (other bases/LRM families/judges) and per-axis CIs as hy4 requested.
