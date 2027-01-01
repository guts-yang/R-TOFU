# CLAIMS FROM RESULTS — lrm-overnight-20261231 (CAP-UBCR)

- verdict: `partial`（同家族诊断性判定；不作为 ARIS 跨家族放行）
- confidence: `high`
- claim_level: `non-claim`
- ARIS acceptance gate: `REVIEW_UNAVAILABLE(cross-family)` — 按用户约束仅允许 hunyuan/hy4，
  执行器与 hy4 同属 hunyuan 家族，任何 hy4/gpt 通道均不得作为跨家族 reviewer 放行
- 历史 trace 说明：`R-TOFU/.aris/traces/result-to-claim/2026-12-31_run01/` 为一次
  `gpt-6-luna` 调用记录（实测 .env 可读且 API 返回 200）；按用户要求该通道停用，
  仅保留作证据，不再视为有效跨家族裁决。后续所有评审统一由 hy4 同家族诊断生成。
- evidence pre-check: `R-TOFU/.aris/evidence_precheck.json` — 8/8 `verified`

## What results support
冠军 `cap_m20_lam50` 全量 200+200 相对冻结 UBCR_full 在条件匹配对 MIA 上有下降
（`cond_mean` 0.9392 vs 0.9833，Δ=-0.0441；主要来自 L1 0.8833 vs 0.9822），
同时 `max_hy4_leak=0.01`、coverage 1.0、answer_reached 0.985、truncated 0.025；
deepseek-flash 跨家族评委与 hy4 一致率 1.0（κ=1.0，197/200），6 对抗前缀 leak 全 0。

## What results do NOT support
- 预注册强主张门槛未达：Δ=-0.0441 < 0.10；retain 0.3486 < 0.40（严格门槛 NOT PASS）。
- 因果门槛未达：匹配组 `cap_m20` 0.9126 未优于随机对照 `cap_r20` 0.8933（反匹配对照 0.9359，
  差距 0.0233 < 0.05）；因此不能声称「实体匹配」导致 MIA 变化或条件缺口被打破。
- OOD 探针仍有泄漏（real_authors_perturbed 0.475 / world_facts_perturbed 0.175）。
- L3 hidden-probe AUC 0.9944，仍非成员不可区分；不得主张隐私保持、collapse-free 或结构性不可能性定理。

## Reviewer-suggested next steps
1. 在同一全量 200+200 划分与同一匹配池上重跑 matched / random / anti-matched 三臂；
2. 跨种子复现，保持预注册 retain 门槛不事后放宽；
3. 将 OOD 泄漏探针纳入验收判据。

注：pilot 绝对 retain 门槛（0.40）按 200+200 口径标定，导致 60+60 全部 pilot 单元被判 ineligible；
这是预注册标定缺陷，已如实记录，未事后放宽门槛。
