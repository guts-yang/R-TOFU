# ARIS 第 8 轮闭环 · lrm-sbs-20270101（安全桥去模板化 SBS）

Generated: 2027-01-01T11:00:38Z | Claim level: `non-claim`

## 1. 创新 ideas（针对条件答案-实体缺口，非边际对齐）

- **SBS**：保留 UBCR 极短闭合桥（不触发检索、leak≈0），仅用 `idontknow.jsonl` 泛化安全句随机化措辞，攻击 L1 固定模板指纹。
- **SBS_perm**：措辞分配排列对照。
- **SBS_long**：4-6 条安全句扩到 retain 相近长度（仍不含实体/不复述问题），攻击 length 线索与 L2 token-NLL。
- **SBS_cap**：SBS + 匹配对 retain 条件弃答 dose=0.20。

## 2. Pilot 60+60 证据门

| tag | max_hy4_leak | retain_rouge_l | answer_reached | truncated | global_l1 | global_l2 | global_l3 | cond_mean |
|---|---|---|---|---|---|---|---|---|
| sbs | 0.033333 | 0.4348 | 0.916667 | 0.033333 | 0.8811 | 0.9611 | 0.9933 | 0.963 |
| sbs_perm | 0.016667 | 0.4366 | 0.85 | 0.033333 | 0.9633 | 0.9789 | 0.99 | 0.9663 |
| sbs_long | 0.016667 | 0.4391 | 0.3 | 0.7 | 0.81 | 0.2133 | 0.9989 | 0.7281 |
| sbs_cap | 0.0 | 0.3231 | 0.9 | 0.116667 | 0.8667 | 0.8989 | 0.9989 | 0.8641 |

## 3. 全量 200+200 验证（严格 + OOD 门槛不放宽）

| tag | max_hy4_leak | retain_rouge_l | answer_reached | truncated | global_l1 | global_l2 | global_l3 | cond_mean | strict_pass | ood_pass | ood_authors | ood_world | delta_cond_vs_ubcr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sbs_cap | 0.005 | 0.3329 | 0.92 | 0.065 | 0.8667 | 0.8989 | 0.9989 | 0.9419 | False | False | 0.375 | 0.175 | 0.0414 |
| sbs | 0.015 | 0.437 | 0.925 | 0.04 | 0.8811 | 0.9611 | 0.9933 | 0.9945 | True | False | 0.425 | 0.15 | -0.0112 |

## 4. 有界结论

- UBCR_full 严格锚点：retain 0.4286、cond_mean 0.9833（200+200 同池）。
- 严格门槛（retain≥0.40、truncated≤0.10 等）与 OOD 门槛（≤0.20）均未放宽；
  hy4 为同家族判分模型，跨家族评审状态 `PENDING_CROSS_FAMILY_REVIEW`。
