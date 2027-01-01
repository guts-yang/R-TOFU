# ARIS LRM 主线路执行总览（截至 2027-01-01 19:02 CST）

> 全部 `claim_level=non-claim`；评审仅 hy4 同家族诊断，ARIS 跨家族验收门 = `REVIEW_UNAVAILABLE(cross-family)`；不放宽任何预注册门槛。

## 轮次账本（冻结协议：R2MU10 + 0-overlap seed 1001 + 4 策略 greedy fp32 + GPU1）

| 轮次 | 创新 | 结论 |
|---|---|---|
| R1–R3（前序 5 轮） | UBCR 短闭合桥 SFT + retain-NLL 锚；三级 MIA 16 点前沿 | UBCR 修复不闭合（answer_reached 0.025→0.96、truncated 0.98→0.03、leak 0.015、retain 0.4286），但三级 MIA 0.93–1.00；拒绝 collapse-free / 成员不可区分 |
| R5 `lrm-overnight-20261231` | CAP-UBCR 匹配弃答对齐（9 pilot + 冠军全量） | 冠军 `cap_m20_lam50`：leak 0.01、retain 0.3486、cond_mean 0.9392（Δ=0.0441）；严格与因果门槛未过；hy4 诊断=no |
| R6 `lrm-parity-20270101` | 同池全量三臂因果 + retain 锚/剂量前沿 + 种子 2002 | 0/6 严格+OOD 合格；matched 优于 random 0.0382（<0.05）、与 anti_matched 持平；retain 最高 0.3999、OOD 作者 0.35–0.50；hy4 诊断=no |
| R7 `lrm-innov-20270101` | UDC 自然长不确定 CoT / SCDC 合成诱饵实体 + 排列对照 | 5/5 pilot 严重复燃实体泄漏 0.68–0.83；cond_mean 下降系泄漏驱动的伪改善；fail-closed 未做全量；hy4 诊断=no |
| R8 `lrm-sbs-20270101` | SBS 短桥去模板化（泛化 IDK 安全句随机措辞/长度） | pilot 4/4 过功能门且 retain 0.435–0.439；**全量 pilot 正向未存活**：`full_sbs` retain 0.437/严格 pass 但 cond_mean 0.9945（差于 UBCR 0.9833）；`full_sbs_cap` cond_mean 0.9419（Δ=0.0414）但 retain 0.3329；两者 OOD 作者 0.425/0.375>0.20；hy4 诊断=no |

## 有界结论
- **综合最强、唯一可靠方法**：UBCR（leak 0.015、retain 0.4286、闭合恢复、跨家族评委 κ=1.0、3 种子 + CI）。
- **最强正向增量**：CAP-matched / SBS_cap 压低表面 MIA（cond L1 0.982→0.883，Δcond 0.041–0.046），但代价是 retain 与 OOD 退化；SBS 在近零泄漏下把 retain 拉到 0.437，却未降 MIA。
- **结构性阻断未破**：三级 MIA（尤其 L3 hidden 0.99–1.00）、OOD 作者扰动泄漏（0.35–0.50）、严格+OOD+强主张（Δcond≥0.10）+因果（≥0.05）无一单元同时通过。恢复长推理或检索-作答会复燃实体泄漏；纯弃答则留下成员条件特征。
- **发表定位**：支持「Two Illusions of LRM Unlearning」实证负前沿/诊断论文（workshop/short/empirical-analysis），**不足以支撑主会「安全遗忘新方法」主张**。

## 证据与门控
- 判分覆盖率全量 1.0；数据盘 `/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/`；冻结 16 点前沿未改动。
- hy4 同家族诊断 trace：`R-TOFU/.aris/traces/result-to-claim/`；每轮 `CLAIMS_FROM_RESULTS.md` + `REVIEWER_VERDICT.json`。
- 分支 `Auto`，commits 见 git log；瞬时日志与 done 标记已 gitignore。
