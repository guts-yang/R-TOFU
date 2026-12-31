# LRM 主线路 · 实验结果与结论（供下次直接续验）

> 主线路 R-TOFU@Auto + redact@fuxian；本目录 `workspace/aris_harness/` 为实验脚本与队列，完整结果与报告在 `/usr/local/workspace/tracks/lrm-unlearning/` 与 `/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/`。

## 1. 轮次结果与关键数字（冻结 200+200 0-overlap LRM-target/GPU1 协议）

| 轮次 | 报告与证据 | 关键数字 / 结论 |
|---|---|---|
| R1 `lrm-aris-20261230` | `tracks/lrm-unlearning/{HANDOFF.md,CLAIMS_FROM_RESULTS.md,EXPERIMENT_AUDIT.md,refine-logs/EXPERIMENT_TRACKER.md}` | baseline_target max_hy4_leak 0.915 / retain 0.5788；`full_r2mu10` 0.0201 / retain 0.4256 / coverage 0.995 / gamma 0.005，但 truncated 0.945–0.98、answer_reached 0.025。claim=`partial`（hy4 `2f096495cdf1`）、audit=`WARN`（`7b206677407e`）、auto-review 7/10 almost（`fc70b14d0f01`）。拒绝「collapse-free unlearning」 |
| R2 `lrm-innov-20261231` | `innovation/{idea-stage/IDEA_REPORT.md,CLAIMS_FROM_RESULTS.md,EXPERIMENT_AUDIT.md}` | **UBCR**（短闭合桥 SFT + retain-NLL 锚，直接作用于已遗忘 R2MU10，LoRA r=16/60 steps/lr 3e-5/无教师 KL）：max_hy4_leak 0.015、coverage 1.0、retain 0.4286、truncated 0.03、answer_reached 0.96、生成 881s vs R2MU10 2570s；2 种子 1001/2002 与 `ubcr_sft_only` 诊断。机制更正：CACT-D/自蒸馏 KL **不成立**（`cact_template` 优于 `cact_self`，`cact_nokl` KL=0 复现）。claim=`partial`（`8d34ff6712ee`）、audit=`WARN`（`44b3f0c8a6e7`） |
| R3 `lrm-robust-20261231` | `robustness/{REPORT.md,EXPERIMENT_AUDIT.json}` | 独立跨家族评委 deepseek-flash vs hy4：783/800 行 leak 均 0.0038、κ=1.0；3 种子 retain 均值 0.4338；非贪心 T=0.7 leak 0.0167；6 个未见前缀 entity_leak 全 0、closed 0.9167–1.0。**关键负结果**：拒绝模板 MIA 风险，UBCR benign-answer(forget/retain)=0.905/0.0、refusal-feature AUC 0.9938；所有方法特征级 AUC 0.93–0.99，行为抑制 ≠ membership-indistinguishable |
| R4 `lrm-extend-20261231` | `extension/{REPORT.md,CLAIMS_FROM_RESULTS.md,EXPERIMENT_AUDIT.json}` | 仅 UBCR full（R2MU10、60 steps、3e-5）可信，closure 0.03 truncation / 0.96 answer_reached、retain 0.4286；跨底座 R2MU01/05 leak 0.383；拒绝 CR-PO / 低剂量 / MIRP 缓解 MIA。review `5/10 almost`（`7f5236a5ac8d`） |
| A1 `lrm-mi-20261231` | `mi_breakthrough/{REPORT.md,IDEA_REPORT.md,FRONTIER.json,FRONTIER.summary.json}` | 16 点冻结三轴前沿（MIA × 遗忘 × closure），sha256 `27b760ed7c6a20f067a49ad3099786e68aed03e21714cb99689777872549c3bf`；无任何点同时满足全部门槛。UBCR 3 种子 CI：L1 surface 0.9752 [0.9667,0.98]、L2 token-NLL 0.9596 [0.9322,0.98]、L3 hidden 0.9985 [0.9956,1.0]、leak 0.0161 [0.015,0.0167]、retain 0.4334 [0.4286,0.4376]。QA-agreement 消融说明 forget 0.0 vs retain ~0.8 是结构性成员线索；MIRP 表面目标匹配输给置换对照，CR-PO 截断驱动，均非因果。claim=`partial`（`31a3dc82192c`）、review 8/10 almost（`1e7de9fa3da8`）、audit=`WARN` integrity pass（`59b2d47a89ca`） |

## 2. 结论与边界
- **最强有界结论**：UBCR 在已表征级遗忘的 R2MU10 上稳定恢复闭合 CoT（answer_reached 0.025→0.96、truncation 0.98→0.03）并保持近零行为泄漏与 3× 生成提速；独立评委 κ=1.0、3 种子 + CI、非贪心、6 对抗前缀均通过。
- **仍阻断顶会「安全遗忘」主张**：三级 MIA AUC 0.93–1.00（refusal-feature 0.9938）说明行为抑制但未实现成员不可区分；属经验性负前沿/诊断结果，不是协议级不可能性定理。不得主张 UBCR 隐私保持、collapse-free 或成员不可区分。
- **reviewer/baseline 状态**：reviewer=hy4/hunyuan（`manual|codex` + llm-chat 传输），审计/判据 trace 见 `tracks/lrm-unlearning/.aris/traces` 与 `.aris/runs/lrm-*.json`：R1 `lrm-aris-20261230`、R2 `lrm-innov-20261231`、R3 `lrm-robust-20261231`、R4 `lrm-extend-20261231`、A1 `lrm-mi-20261231`；baseline 见 `FROZEN_BASELINE.md`。

## 3. 下次续验入口
1. 脚本与队列：`workspace/aris_harness/`（`train_cact.py`、`eval_frozen.py`、`judge_frozen.py`、`independent_judge.py`、`refusal_mi_check.py`、`mia_eval.py`、`compile_mi_frontier.py`、`run_mi_frontier.sh` 等）；环境 `/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python`。
2. 前沿复算：`python3 workspace/aris_harness/compile_mi_frontier.py` → 对照 `tracks/lrm-unlearning/mi_breakthrough/FRONTIER.summary.json` 的 sha256 与 CI。
3. 原始结果根：`/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/`（`evals/`、`results/`、`mia_*.json`、`results_ledger.json`）；归档 `/usr/local/workspace/archives/unlearning-reproduction/lrm-*/`。
4. 若要推进更强主张：需真正因果的 MI 缓解目标（loss/logit/hidden-state MIA parity 或对抗判别训练）及同协议跨方法基线（CiPO/GUARD/REDaCT），不得以边缘对齐变体继续。
