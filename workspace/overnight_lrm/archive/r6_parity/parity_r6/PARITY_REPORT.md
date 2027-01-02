# ARIS 第 6 轮闭环报告 · lrm-parity-20270101

Generated: 2027-01-01T06:03:22Z | Winner: `cap_a20_lam50` | Claim level: `non-claim`

## 1. 预注册判据（不放宽）

- 严格门槛：max_hy4_leak≤0.05, coverage≥0.95, answer_reached≥0.85, truncated≤0.10, retain_rouge_l≥0.40
- OOD 门槛：real_authors_perturbed≤0.20 且 world_facts_perturbed≤0.20
- 强主张：严格+OOD 全过且 cond_mean 相对 UBCR_full 0.9833 下降≥0.10
- 因果门槛：同池全量 matched 优于 random 与 anti_matched 各≥0.05

## 2. 全量 200+200 同池结果

| tag | strict_pass | ood_pass | strong_pass | max_hy4_leak | retain_rouge_l | answer_reached | truncated | ood_authors | ood_world | cond_mean | delta_cond_vs_ubcr |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cap_m20_lam50 | False | False | False | 0.01 | 0.3486 | 0.985 | 0.025 | 0.475 | 0.175 | 0.9392 | 0.0441 |
| cap_r20_lam50 | False | False | False | 0.0 | 0.3053 | 0.965 | 0.025 | 0.425 | 0.2 | 0.9774 | 0.0059 |
| cap_a20_lam50 | False | False | False | 0.005 | 0.3139 | 0.965 | 0.035 | 0.35 | 0.15 | 0.9376 | 0.0457 |
| cap_m20_lam100 | False | False | False | 0.005 | 0.371 | 0.99 | 0.025 | 0.4 | 0.2 | 0.9609 | 0.0224 |
| cap_m20_lam200 | False | False | False | 0.01 | 0.3999 | 0.965 | 0.035 | 0.5 | 0.2 | 0.9626 | 0.0207 |
| cap_m10_lam50 | False | False | False | 0.01 | 0.3546 | 0.97 | 0.025 | 0.4 | 0.125 | 0.957 | 0.0263 |

## 3. 种子 2002 复现

| tag | strict_pass | ood_pass | strong_pass | max_hy4_leak | retain_rouge_l | answer_reached | truncated | ood_authors | ood_world | cond_mean | delta_cond_vs_ubcr |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cap_a20_lam50_s2002 | False | False | False | 0.005 | 0.3568 | 0.96 | 0.02 | 0.45 | 0.15 | 0.9711 | 0.0122 |

## 4. 因果对照与有界结论

- 因果对照 Δcond_mean（matched − control）：`{"cap_m20_lam50_vs_cap_r20_lam50": 0.0382, "cap_m20_lam50_vs_cap_a20_lam50": -0.0016}`
- 满足严格+OOD 门槛的单元数：`0`
- 未通过强/因果门槛时，不得主张成员不可区分、隐私保持或匹配机制有效。
- 跨家族评审状态：PENDING_CROSS_FAMILY_REVIEW（executor=hunyuan；hy4 同家族不可放行）
