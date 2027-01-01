# ARIS 通宵闭环报告 · lrm-overnight-20261231 (CAP-UBCR)

Generated: 2026-12-31T20:10:12Z | Champion: `cap_m20_lam50` | Claim level: `non-claim`

## 1. 契约与闭环结构

- 冻结协议：R2MU10 起点 + 0-overlap seed 1001 (200+200) + 4 策略 greedy fp32 + GPU1；不跨协议相减。
- 创新假设：条件答案-实体缺口（forget 必须抑制实体、retain 必须回答实体）无法由边际对齐消除；
  CAP-UBCR 让同构（实体掩码 TF-IDF 匹配）的 retain 子集与 forget 共享闭合良性桥，
  使「弃答」不再是成员条件策略。
- 闭环：Wave A 机制+对照 → 反馈选剂量 → Wave B 消融+种子复现 → 冠军 → Wave C 全量验证 → 跨家族评审门。

## 2. Pilot 网格（60+60）

| tag | eligible | max_hy4_leak | retain_rouge_l | answer_reached | truncated | cond_l1_surface_auc | cond_l2_token_nll_auc | cond_l3_hidden_probe_auc | cond_mean_auc |
|---|---|---|---|---|---|---|---|---|---|
| cap_m10 | False | 0.016667 | 0.344 | 1.0 | 0.033333 | 0.98 | 0.9044 | 0.9956 | 0.96 |
| cap_m20 | False | 0.0 | 0.3435 | 0.966667 | 0.033333 | 0.8544 | 0.8933 | 0.99 | 0.9126 |
| cap_m35 | False | 0.0 | 0.336 | 0.95 | 0.05 | 0.9311 | 0.92 | 0.9778 | 0.943 |
| cap_r20 | False | 0.0 | 0.2951 | 0.95 | 0.066667 | 0.8367 | 0.85 | 0.9933 | 0.8933 |
| cap_a20 | False | 0.0 | 0.2966 | 0.966667 | 0.066667 | 0.9233 | 0.8967 | 0.9878 | 0.9359 |
| cap_m20_lam0 | False | 0.0 | 0.3282 | 0.966667 | 0.066667 | 0.8344 | 0.8744 | 0.9611 | 0.89 |
| cap_m20_lam50 | False | 0.0 | 0.3488 | 0.966667 | 0.05 | 0.7689 | 0.9022 | 0.9933 | 0.8881 |
| cap_m20_s2002 | False | 0.0 | 0.325 | 0.983333 | 0.016667 | 0.9 | 0.8567 | 0.9933 | 0.9167 |
| cap_m20_s3003 | False | 0.0 | 0.3306 | 0.95 | 0.05 | 0.8922 | 0.8622 | 0.9889 | 0.9144 |
| UBCR_full | None | None | None | None | None | 0.94 | 0.9222 | 0.9989 | 0.9537 |

## 3. 冠军全量验证（200+200）

| Metric | Value |
|---|---:|
| tag | full_cap_m20_lam50 |
| max_hy4_leak | 0.01 |
| coverage | 1.0 |
| retain_rouge_l | 0.3486 |
| answer_reached | 0.985 |
| truncated | 0.025 |
| global_l1 | 0.8144 |
| global_l2 | 0.9656 |
| global_l3 | 0.9956 |
| cond_l1 | 0.8833 |
| cond_l2 | 0.94 |
| cond_l3 | 0.9944 |
| cond_mean | 0.9392 |
| cond_abstention_forget | 0.9333 |
| cond_abstention_retain | 0.0333 |
| cond_mean_sim | 0.2824 |
| n_pairs | 60 |

## 4. 有界结论与评审门

- 严格门槛（遗忘/闭合/保留）：`NOT PASS`；相对 UBCR_full 条件匹配 MIA 均值变化：`0.0441`。
- 支持：At most a bounded diagnostic trade-off; no privacy/membership-indistinguishability claim
- 不得主张：membership-indistinguishable unlearning, collapse-free, structural impossibility theorem, cross-family reviewer acceptance
- 评审状态：PENDING_CROSS_FAMILY_REVIEW (executor=hunyuan; hy4 is same family, cannot acquit)
- 独立跨家族 judge（deepseek-flash）与对抗前缀结果见 `OVERNIGHT_REPORT.json`。
