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

## 4. 2027-01-01/02 续验（R5–R11，同一冻结协议；全部 `non-claim`，hy4 仅同家族诊断）

| 轮次 | 创新与单元 | 关键数字 / 结论 |
|---|---|---|
| R5 `lrm-overnight-20261231` | **CAP-UBCR**：条件弃答对齐（对与 forget 同构的 retain 子集共享闭合桥），9 pilot + 冠军全量 | 冠军 `cap_m20_lam50`：leak 0.01、coverage 1.0、retain 0.3486、answer_reached 0.985、truncated 0.025；同池条件匹配 MIA `cond_mean` 0.9392 vs UBCR_full 0.9833（Δ=0.0441，L1 0.982→0.883）；严格（retain<0.40）与因果（matched 未优于 random）门槛未过；hy4 诊断 `partial`/`no`（同家族不放行） |
| R6 `lrm-parity-20270101` | 同池全量 200+200 三臂因果（matched/random/anti_matched，λ=0.5 单变量对齐）+ retain 锚/剂量前沿 + seed 2002 复现 | **0/6 严格+OOD 合格**：retain 最高 0.3999（lam200）、OOD 作者泄漏 0.35–0.50（>0.20）、Δcond 最大 0.0457（<0.10）；matched 优于 random 0.0382（<0.05）、与 anti_matched 持平；seed 2002 复现同样失败；hy4 诊断 `no`/high |
| R7 `lrm-innov-20270101` | **UDC**（idkcot 自然长不确定推理）/ **SCDC**（合成诱饵实体、保留检索-作答结构）+ 排列对照 | 5/5 pilot 严重复燃实体泄漏 0.68–0.83；cond_mean 大幅下降（0.56–0.69）系泄漏驱动的伪改善；fail-closed 未做全量；hy4 诊断 `no`/high。机理**：恢复长推理或检索-作答会重新激活被遗忘实体** |
| R8 `lrm-sbs-20270101` | **SBS**（保留极短不检索闭合桥，泛化 IDK 安全句随机措辞/长度去模板化）4 pilot + 2 全量 | pilot 4/4 过功能门（leak≤0.033、retain 0.435–0.439）；**全量未存活**：`full_sbs` retain 0.437/严格 pass 但 cond_mean 0.9945（差于 UBCR 0.9833）；`full_sbs_cap` cond_mean 0.9419（Δ=0.0414）但 retain 0.3329；两者 OOD 作者 0.425/0.375>0.20；hy4 诊断 `no`/high |
| R9 `lrm-pba-20270101` | **PBA**（L2 token-NLL 分布匹配 + L3 终端 hidden 梯度反转对抗/矩对齐），11 pilot（含同超参置换对照与去 GRL 消融）+ 冠军全量 + 跨方法配对 bootstrap | `full_pba_a20` 严格全过：leak 0.01、coverage 1.0、retain 0.4212、answer_reached 0.905、truncated 0.065、deepseek-flash κ=1.0、6 前缀 leak 0；global L2 **0.9596→0.4611**（近机会 0.5433）、cond L2 0.9711→0.7689、cond_mean 0.9107（点 Δcond=0.0726<0.10）；pilot 因果 Δ=0.0611≥0.05、去 GRL 恶化 0.0626；**OOD 作者 0.45>0.20、L3 global 1.000/cond 0.9844 未破**；配对 bootstrap：前 8 轮基线 Δcond CI 均含 0 且 P(Δ≥0.10)≤0.0033，PBA CI [0.0456,0.2123]、P(Δ≥0.10)=0.745；hy4 诊断 `no`/high |
| R10 `lrm-pba-deep-20270102` | PBA 深化（全量同超参置换对照 + 全量消融 `adv0`/`nll`）+ 新机制 **HSP**（判别子空间擦除）/ **OGP**（提示空间不变性）7 pilot + 3 全量 + 配对 bootstrap + 前沿扩展表 | **全量因果被证伪**：处理臂 `full_pba_a20` cond_mean 0.9107 劣于置换对照 0.9000（Δ=−0.0107<0.05；CI [−0.133,0.0987]）、去 GRL 0.9052 亦更优；仅 L2 对齐 `full_pba_nll` 0.9763 显著更差；HSP 随机方向 0.8370 / 置换 0.7955 均优于处理臂 0.8670；OGP 处理臂 retain 0.3772 未过门、分配对照 0.8837 更优；L3 0.98–1.00、OOD 作者 0.35–0.50 未破；hy4 诊断 `no`/high |
| R11 `lrm-readout-20270102` | **RSR**（响应置换/规范响应/仅提示/仅响应读出干预，无训练）+ OOD 判据效度审计；hy4 idea 审计判 RSC 训练 idea `abandon`（本轮无训练） | L3 在全部读出干预下 0.9678–1.0000（top-60 与随机 60 对一致），读出干预效应 ≈0 → 排除响应内容混杂；PBA 的 L2 近机会仅在自身生成分布成立（随机配对 own L2 0.5356），干预后回 0.92–1.00；探针迁移 own→canon 0.9847–0.9917、UBCR own→swap 0.3767（方向反转）；hy4 blocker-real 判据未满足；hy4 诊断 `partial`/high |

### 4.1 当前最佳与发表判断（截至 2027-01-01）
- **综合最强、唯一可靠方法**：UBCR（leak 0.015、retain 0.4286、闭合恢复、跨家族评委 κ=1.0、3 种子 + CI）。
- **正向增量但各有代价**：PBA 是全轮首个在全量严格门槛全过下将 global L2 token-NLL 压到近机会（0.4611）且有 pilot 匹配对照因果支持（0.0611）的机制，但 Δcond=0.0726<0.10、OOD 作者 0.45、L3≈1.0，仍不构成新安全遗忘方法；CAP-matched/SBS_cap 压低表面 MIA（L1 0.982→0.883、Δcond 0.041–0.046）但损 retain/OOD；SBS 全量在 leak 0.015 下把 retain 提到 0.437 却未降 MIA。无一单元同时通过 严格+OOD+强主张+因果 全部门槛。
- **结构性阻断未破**：三级 MIA（L3 hidden 0.98–1.00）、OOD 作者扰动泄漏（0.35–0.50）、条件答案-实体缺口仍在；PBA 只部分压低 L2，UBCR/CAP/SBS/PBA 均属行为/分布级抑制，非成员不可区分。
- **统计不确定性**：R9 在同一 top-60 条件匹配池上做 600 次配对 bootstrap；所有前 8 轮基线 Δcond 95% CI 均含 0、P(Δ≥0.10)≤0.0033，PBA 点 Δ=0.0726、CI [0.0456,0.2123]、P(Δ≥0.10)=0.745，说明强主张门槛在统计上未被确认（亦未被完全排除）。
- **发表定位**：支持「Two Illusions of LRM Unlearning」实证负前沿/诊断论文（workshop/short/empirical-analysis）；**不足以支撑主会「安全遗忘新方法」主张**，除非出现真正打破条件缺口的新因果机制。
- **评审门**：本会话执行器 hunyuan，受限仅 hy4 同家族诊断，ARIS 跨家族验收门 = `REVIEW_UNAVAILABLE(cross-family)`；各轮诊断 verdict/trace 见 `workspace/overnight_lrm/{MASTER_STATUS.md,r9_pba/,r10_pba/,archive/{r5_overnight,r6_parity,r7_innov,r8_sbs}/}` 与 `R-TOFU/.aris/traces/result-to-claim/`（R9: `2027-01-01_run05_r9`、R10: `2027-01-02_run06_r10`）；ideas 清单与归档状态见 `workspace/IDEA_REGISTRY.md`；队列脚本在 `workspace/aris_harness/{train_pba,train_r10,train_cap,train_innov,cond_matched_mia,r9_uncertainty,select_*,report_*,run_*}.py|sh`。
