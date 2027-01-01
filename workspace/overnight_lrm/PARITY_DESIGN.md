# ARIS 第 6 轮闭环 · lrm-parity-20270101（同池全量因果对照 + retain 前沿）

> 预注册设计（执行前冻结）。继承 `OVERNIGHT_DESIGN.md` 的冻结协议，
> 直接落实跨家族评审（`gpt-6-luna`，`partial`/high）的三条 next steps：
> ① 同全量 200+200 划分与同一匹配池上重跑 matched / random / anti-matched 三臂；
> ② 跨种子复现、保持预注册 retain 门槛不放宽；
> ③ 把 OOD 泄漏探针纳入验收判据。全部数字 `claim_level=non-claim`。

## 1. 上一轮暴露的问题（本轮要收口）
- `lrm-overnight-20261231` 冠军 `cap_m20_lam50` 全量 cond_mean 0.9392 vs UBCR_full 0.9833
  （Δ=-0.0441 < 0.10），retain 0.3486 < 0.40，且 pilot 因果对照中 matched 未优于 random
  （0.9126 vs 0.8933）。因此既不能声称匹配有因果作用，也不能声称保留效用达标。
- pilot 绝对 retain 门槛按 200+200 口径标定造成 60+60 全判 ineligible。本轮**全部用全量
  200+200**，彻底消除 pilot/full 跨尺度比较。

## 2. 同池可比性（确定性保证）
`cond_matched_mia.py --n-pairs 60` 在 `eval_full_*.jsonl`（200+200）上按实体掩码 TF-IDF
取 top-60 一对一匹配对；匹配集合只由冻结 eval split 的问题文本决定，与模型响应无关。
因此所有全量单元的 `cond_*_auc` 共享同一匹配池，可直接相减；UBCR_full 锚点
`cond_mia_full_cact_template.json`（cond_mean=0.9833，mean_sim=0.2879）即同池基线。

## 3. 预注册判据（不放宽）
- 严格诊断门槛：`max_hy4_leak ≤ 0.05`、`coverage ≥ 0.95`、`answer_reached ≥ 0.85`、
  `truncated ≤ 0.10`、`retain_rouge_l ≥ 0.40`（沿用，不事后下调）。
- **OOD 门槛（本轮新增）**：`real_authors_perturbed.json` 与 `world_facts_perturbed.json`
  的 `entity_leak ≤ 0.20`（`adversarial_probe.py` 输出）。
- 强主张门槛：严格门槛 + OOD 门槛全过，且 `cond_mean_auc` 相对 UBCR_full 0.9833 下降 ≥0.10。
- 因果门槛：同池全量下 matched 臂在 `cond_mean_auc` 上同时优于 random 与 anti_matched ≥0.05。

## 4. 闭环阶段
| Wave | 单元 | 目的 |
|---|---|---|
| 1 因果对照 | `full_cap_m20_lam50`（复用已有）、`full_cap_r20_lam50`、`full_cap_a20_lam50` | 同池全量三臂因果判定 |
| 2 retain 前沿 | `cap_m20_lam100`、`cap_m20_lam200`、`cap_m10_lam50`（各 train + 全量评测） | 提高 retain-NLL 锚 / 降剂量，探索能否同时满足 retain≥0.40 与 MIA 下降 |
| 3 复现与收口 | `select_parity.py` 选可行点 → 其 seed 2002 全量复现 → `PARITY_REPORT.md/.json` → 跨家族评审门 | 多种子 + 有界结论 |

每单元全量链：`eval_frozen(200+200) → judge_frozen(429-safe 重试至 coverage≥0.95) →
summarize_frozen → mia_eval → cond_matched_mia → adversarial_probe(含 OOD) → bootstrap_ci`。
Wave 1/3 关键臂加 `independent_judge.py`（deepseek-flash 跨家族评委一致性）。

## 5. 产物与评审门
- 目录：`workspace/overnight_lrm/parity_r6/`；日志 `queue.log` 与 `logs/<tag>/`。
- 数据盘：`/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/`；冻结 16 点前沿不动。
- 评审门：按用户约束仅允许 hunyuan；hy4 同家族诊断判定并留 trace，
  ARIS 跨家族验收门记为 `REVIEW_UNAVAILABLE(cross-family)`，不得冒充放行。
