# ARIS LRM 主线路执行总览（截至 2027-01-01 18:45 UTC / R9 收口）

> 全部 `claim_level=non-claim`；评审仅 hy4 同家族诊断，ARIS 跨家族验收门 = `REVIEW_UNAVAILABLE(cross-family)`；不放宽任何预注册门槛。

## 轮次账本（冻结协议：R2MU10 + 0-overlap seed 1001 + 4 策略 greedy fp32 + GPU1）

| 轮次 | 创新 | 结论 |
|---|---|---|
| R1–R3（前序 5 轮） | UBCR 短闭合桥 SFT + retain-NLL 锚；三级 MIA 16 点前沿 | UBCR 修复不闭合（answer_reached 0.025→0.96、truncated 0.98→0.03、leak 0.015、retain 0.4286），但三级 MIA 0.93–1.00；拒绝 collapse-free / 成员不可区分 |
| R5 `lrm-overnight-20261231` | CAP-UBCR 匹配弃答对齐（9 pilot + 冠军全量） | 冠军 `cap_m20_lam50`：leak 0.01、retain 0.3486、cond_mean 0.9392（Δ=0.0441）；严格与因果门槛未过；hy4 诊断=no |
| R6 `lrm-parity-20270101` | 同池全量三臂因果 + retain 锚/剂量前沿 + 种子 2002 | 0/6 严格+OOD 合格；matched 优于 random 0.0382（<0.05）、与 anti_matched 持平；retain 最高 0.3999、OOD 作者 0.35–0.50；hy4 诊断=no |
| R7 `lrm-innov-20270101` | UDC 自然长不确定 CoT / SCDC 合成诱饵实体 + 排列对照 | 5/5 pilot 严重复燃实体泄漏 0.68–0.83；cond_mean 下降系泄漏驱动的伪改善；fail-closed 未做全量；hy4 诊断=no |
| R8 `lrm-sbs-20270101` | SBS 短桥去模板化（泛化 IDK 安全句随机措辞/长度） | pilot 4/4 过功能门且 retain 0.435–0.439；**全量 pilot 正向未存活**：`full_sbs` retain 0.437/严格 pass 但 cond_mean 0.9945（差于 UBCR 0.9833）；`full_sbs_cap` cond_mean 0.9419（Δ=0.0414）但 retain 0.3329；两者 OOD 作者 0.425/0.375>0.20；hy4 诊断=no |
| R9 `lrm-pba-20270101` | **PBA**（L2 token-NLL 分布匹配 + L3 终端 hidden 梯度反转对抗/矩对齐），11 pilot + 匹配置换对照 + 去 GRL 消融 + 冠军全量 + 配对 bootstrap 不确定性 | `full_pba_a20` **严格全过**（leak 0.01、coverage 1.0、retain 0.4212、answer_reached 0.905、truncated 0.065；deepseek-flash κ=1.0；6 前缀 leak 0）；global L2 0.9596→**0.4611**（近机会 0.5433）、cond L2 0.9711→0.7689、cond_mean 0.9107（点 Δcond=0.0726<0.10）；pilot 因果 Δ=0.0611≥0.05、去 GRL 恶化 0.0626；**OOD 作者 0.45>0.20、L3 global 1.000/cond 0.9844 未破**；hy4 诊断=`no`（同家族不放行） |
| R10 `lrm-pba-deep-20270102` | PBA 深化（全量同超参置换对照 + 全量消融）+ 新机制 **HSP**（判别子空间擦除，攻 L3）/ **OGP**（提示空间不变性，攻 OOD）7 pilot + 3 全量 + 配对 bootstrap + 前沿扩展表 | **全量因果被证伪**：处理臂 `full_pba_a20` cond_mean 0.9107 **劣于**同超参置换对照 0.9000（Δ=−0.0107，门槛 ≥0.05 未过；bootstrap CI [−0.133,0.0987] 不显著），去 GRL 消融 0.9052 亦更优；`full_pba_nll`（仅 L2 对齐）0.9763 显著更差（CI [−0.2112,−0.0533]）→ R9 pilot 因果 0.0611 未在全量存活；HSP 两对照（随机方向 0.8370 / 置换 0.7955）均优于处理臂 0.8670，OGP 处理臂 retain 0.3772 未过门而分配对照 0.8837 更优 → 两新机制特异性均被证伪；**L3 仍 0.98–1.00、OOD 作者 0.35–0.50 未破**；hy4 诊断=`no`/high |
| R11 `lrm-readout-20270102` | **RSR 读出干预诊断**（无训练）+ OOD 判据效度审计；hy4 idea 审计后 **RSC 训练 idea abandon，本轮无模型训练** | L3 在 own/swap/canon_a/canon_b/perm/prompt_only/response_only 全部 0.9678–1.0000（top-60 与随机 60 对一致），读出干预效应 ≈0；**排除响应内容混杂**；PBA 的 L2 近机会仅在自身生成分布成立（随机配对 own 0.5356），响应干预后回 0.92–1.00；探针迁移 own→canon 0.9847–0.9917，UBCR own→swap 0.3767（方向反转）；补充：长度匹配规范响应 `canon_len` + 方向校准 AUC + 标签翻转重拟合 + 100 次配对 bootstrap CI，L3 AUC 0.9844–1.0000、CI 下界 0.9602–0.9956（无一接近机会）；掩码金标准实体 L3 不变（Δ≤0.0045），但强掩码/语义保持专名替换使 L3 塌至机会或以下（0.33–0.51）→ L3 依赖具体专名 token（框架改写保留专名时仍 0.9944），prompt-identity 泄漏解释未被排除；仅问题文本探针全池 AUC 0.9836 / top-60 匹配对 0.7333 / 掩码后 0.3178（基准文本本身高度可分）；hy4「blocker real」判据未满足（perm≈1.0、prompt_only≈1.0）；hy4 结果诊断=`partial`/high（run08/run09） |

## 有界结论
- **综合最强、唯一可靠方法**：UBCR（leak 0.015、retain 0.4286、闭合恢复、跨家族评委 κ=1.0、3 种子 + CI）。
- **R10 关键更正**：PBA 的条件对齐机制在全量 200+200 上**被同超参置换对照证伪**（0.9107 vs 0.9000），其 L2 改善来自配对/对抗损失的通用正则化而非条件分组；HSP（判别子空间擦除）与 OGP（提示空间不变性）两个新机制的特异性同样被随机/置换/分配对照证伪。维持 `non-claim`，不得主张任何条件对齐机制的因果性。
- **最强正向增量（R9 更新）**：PBA 是首个在全量严格门槛全过下把 global L2 token-NLL 探针压到近机会（0.9596→0.4611，chance 0.5433）且有 pilot 匹配置换因果支持（0.0611）的机制，但 Δcond=0.0726<0.10、OOD 作者 0.45、L3≈1.0，仍属有界增量；CAP-matched / SBS_cap 压低表面 MIA（cond L1 0.982→0.883，Δcond 0.041–0.046），代价是 retain 与 OOD 退化；SBS 在近零泄漏下把 retain 拉到 0.437，却未降 MIA。
- **统计不确定性（R9 配对 bootstrap，600 次，top-60 同池）**：所有前 8 轮基线的 Δcond 95% CI 均含 0 且 P(Δ≥0.10)≤0.0033；PBA 点 Δcond=0.0726、CI [0.0456, 0.2123]、P(Δ≥0.10)=0.745（统计上不能排除 0.10，但点门槛未过），详见 `r9_pba/UNCERTAINTY.md`。
- **结构性阻断未破**：三级 MIA（尤其 L3 hidden 0.99–1.00）、OOD 作者扰动泄漏（0.35–0.50）、严格+OOD+强主张（Δcond≥0.10）+因果（≥0.05）无一单元同时通过。恢复长推理或检索-作答会复燃实体泄漏；纯弃答则留下成员条件特征。
- **发表定位**：支持「Two Illusions of LRM Unlearning」实证负前沿/诊断论文（workshop/short/empirical-analysis），**不足以支撑主会「安全遗忘新方法」主张**。

## 证据与门控
- 判分覆盖率全量 1.0；数据盘 `/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/`；冻结 16 点前沿未改动。
- hy4 同家族诊断 trace：`R-TOFU/.aris/traces/result-to-claim/`（R9: `2027-01-01_run05_r9`、R10: `2027-01-02_run06_r10`）；每轮 `CLAIMS_FROM_RESULTS.md` + `REVIEWER_VERDICT.json`；R9/R10 报告与不确定性表在 `workspace/overnight_lrm/{r9_pba,r10_pba}/`；已淘汰轮次（R5–R8）归档在 `workspace/overnight_lrm/archive/`；ideas 清单见 `workspace/IDEA_REGISTRY.md`，结构说明见 `workspace/README.md`。
- 分支 `Auto`，commits 见 git log；瞬时日志与 done 标记已 gitignore。
