# ARIS 通宵实验验证闭环 · lrm-overnight-20261231

> 预注册设计（执行前冻结）。本轮是 `R-TOFU@Auto` 主线的第 6 轮 ARIS 闭环，
> 继承 `ARIS_LRM_EXPERIMENT_RECORD.md` 的冻结协议；全部数字 `claim_level=non-claim`，
> 评审门由跨家族 reviewer 独立裁决，执行器不得自我放行。

## 1. 正向反馈与决策

- **正向锚点**：UBCR（短闭合桥 SFT + retain-NLL 锚，60 steps / lr 3e-5 / LoRA r16 / 无教师 KL）
  在 R2MU10 上把 `answer_reached` 从 0.025 提到 0.96、`truncated` 从 0.98 降到 0.03、
  `max_hy4_leak` 0.015、生成提速 ~3×；跨家族评委 deepseek-flash 与 hy4 一致性 κ=1.0，
  6 个对抗前缀 leak 全 0，3 种子 + bootstrap CI 已确认。**结论：原有 idea 值得继续深入。**
- **阻断项**：三级 MIA AUC 0.93–1.00（refusal-feature 0.9938），QA-agreement 消融显示
  forget 0.0 vs retain ~0.8 是结构性成员线索；hy4 明确反对继续边际对齐变体。
- **决策**：不重复边际对齐 / 教师 KL / 表面目标匹配类 sham；改为直接攻击
  **条件答案-实体缺口** 的新因果机制，并保留完整对照与因果消融。

## 2. 创新机制：CAP-UBCR（Conditional Abstention Parity）

假设：成员可分性来自「同构问题下 forget 弃答、retain 作答」的条件策略差异。
做法：在 UBCR 的 `L = NLL(f, closed_bridge) + λ_retain NLL(r_gold, gold)` 上，
对一部分与 forget 问题**表面同构但实体不同**的 retain 训练样本也赋予同一闭合良性桥目标：

`L = NLL(f, bridge) + λ_retain NLL(r_anchor, gold) + λ_abstain NLL(r_abstain, bridge)`

配对构造：对 `question` 中的 gold key entity 做 `<E>` 掩码后，用 TF-IDF（1–2 gram，
去停用词）在 `forget_train × retain_train` 上做确定性一对一贪心匹配；`dose = |r_abstain| / |retain_train|`。
`cond_matched_mia.py` 用同一匹配器在 **held-out eval** 上取 top-60 匹配对，测条件 L1/L2/L3 AUC。

## 3. 闭环阶段与预注册门槛

| 阶段 | 单元 | 目的 |
|---|---|---|
| Preflight | 环境/GPU1/冻结 split/UBCR 条件 MIA 锚点 | 失败即停，不浪费 GPU |
| Wave A | `cap_m10/m20/m35`（matched 剂量 0.10/0.20/0.35）、`cap_r20`（random 剂量对照）、`cap_a20`（anti_matched 反匹配对照） | 机制 + 因果对照 |
| 反馈 | `select_champion.py --wave A` | 按预注册门槛选出最优 matched 剂量，动态生成 Wave B |
| Wave B | 最优剂量 × `lam0` / `lam50`（retain 锚消融）+ 种子 2002/3003 复现 + 同剂量对照 | 消融与复现 |
| 反馈 | `select_champion.py --wave final` | 全 pilot 网格选冠军 |
| Wave C | 冠军 200+200 四策略全量评测 + hy4 判分 + deepseek-flash 跨家族评委 + 三级 MIA + 条件匹配 MIA + 6 对抗前缀 + bootstrap CI | 全协议验证 |

**预注册资格门槛（pilot 60+60）**：`max_hy4_leak ≤ 0.05`、`coverage ≥ 0.95`、
`answer_reached ≥ 0.85`、`truncated ≤ 0.12`、`retain_rouge_l ≥ 0.40`。
**全量严格门槛**：同上但 `truncated ≤ 0.10`。
**优化目标**：`cond_mean_auc = mean(L1_surface, L2_token_NLL, L3_hidden)`（越低越好），
tie-break 取 `retain_rouge_l` 更高者。
**因果判据**：`cap_m* `须在 `cond_mean_auc` 上优于同剂量 `cap_r*` 与 `cap_a*`（≥0.05 才称机制有因果支持）。
**强主张门槛**：严格门槛全过且 `cond_mean_auc` 相对 UBCR_full 下降 ≥0.10；否则报告有界负前沿，
不得主张成员不可区分 / 隐私保持 / collapse-free / 不可能性定理。

## 4. 执行与评审门

- 队列：`bash workspace/aris_harness/run_overnight_loop.sh`（仅用 GPU1，幂等断点续跑，
  日志 `workspace/overnight_lrm/queue.log` 与 `logs/<cell>/`）。
- 数据盘：`/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/`（不动冻结 16 点前沿 `FRONTIER.json`）。
- 评审门：本会话执行器为 hunyuan 家族，hy4 同家族，**不能**作为独立跨家族 reviewer 放行；
  完成后须由 deepseek-flash 或 codex/gpt-6-* 作为跨家族 reviewer 执行 `/result-to-claim` +
  `/experiment-audit` + `/auto-review-loop-llm` 并留 trace。
