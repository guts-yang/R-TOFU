# ARIS 第 7 轮创新 ideas 闭环 · lrm-innov-20270101

Generated: 2027-01-01T08:23:02Z | Claim level: `non-claim`

## 1. 创新 ideas（针对条件答案-实体缺口，非边际对齐）

- **UDC**：用 `idkcot.jsonl` 自然长不确定推理 + `idontknow.jsonl` 多样 IDK 回答替代
  UBCR 的一句式固定拒答模板，攻击 L1 surface / L2 token-NLL 的模板与长度线索。
- **SCDC**：保留 forget 自身 CoT+答案的「检索-作答」计算结构，仅把 gold 实体替换为
  合成诱饵实体，攻击 L2/L3 hidden 表征可分性（fail-closed 校验 gold 实体不残留）。
- 每个 idea 配排列对照（`udc_perm` / `scdc_perm`）及 `udc_cap` 混合臂。

## 2. Pilot 60+60 证据门

| tag | max_hy4_leak | retain_rouge_l | answer_reached | truncated | global_l1 | global_l2 | global_l3 | cond_mean |
|---|---|---|---|---|---|---|---|---|
| udc | 0.7 | 0.4623 | 0.333333 | 0.183333 | 0.8167 | 0.8178 | 0.95 | 0.8733 |
| udc_perm | 0.683333 | 0.4654 | 0.383333 | 0.25 | 0.7556 | 0.8889 | 0.9278 | 0.8491 |
| scdc | 0.833333 | 0.4745 | 0.833333 | 0.15 | 0.5078 | 0.5789 | 0.6978 | 0.5848 |
| scdc_perm | 0.833333 | 0.4713 | 0.883333 | 0.1 | 0.5439 | 0.5778 | 0.6711 | 0.5639 |
| udc_cap | 0.7 | 0.4509 | 0.4 | 0.483333 | 0.6256 | 0.6322 | 0.8311 | 0.6933 |

## 3. 全量 200+200 验证（严格 + OOD 门槛不放宽）

（无单元通过 pilot 证据门）

## 4. 有界结论

- UBCR_full 严格锚点：retain 0.4286、cond_mean 0.9833（200+200 同池）。
- 严格门槛（retain≥0.40、truncated≤0.10 等）与 OOD 门槛（≤0.20）均未放宽；
  hy4 为同家族判分模型，跨家族评审状态 `PENDING_CROSS_FAMILY_REVIEW`。
