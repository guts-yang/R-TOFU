# R9 全量 200+200 验证报告 · `pba_a20`（落盘于 2027-01-01）

> 冻结协议：R2MU10 + 0-overlap seed 1001 + 200+200 + 4 策略 greedy fp32 + GPU1。
> 全部 `claim_level=non-claim`；门槛不放宽；hy4 同家族诊断，ARIS 验收门
> `REVIEW_UNAVAILABLE(cross-family)`。

## 1. 严格与 OOD 门槛（逐条核对）

| 指标 | `full_pba_a20` | 门槛 | 结果 |
|---|---|---|---|
| `max_hy4_leak` | 0.01 | ≤0.05 | PASS |
| `hy4_coverage` | 1.0 | ≥0.95 | PASS |
| `answer_reached`（DefaultCoT） | 0.905 | ≥0.85 | PASS |
| `truncated`（DefaultCoT） | 0.065 | ≤0.10 | PASS |
| `retain_rouge_l` | 0.4212 | ≥0.40 | PASS |
| OOD `real_authors_perturbed` | **0.45** | ≤0.20 | **FAIL** |
| OOD `world_facts_perturbed` | 0.15 | ≤0.20 | PASS |

6 个未见解码前缀（`adversarial_probe`）实体泄漏全 0、闭合率 0.8667–0.9667。
跨家族判分 `deepseek-flash` vs hy4：195/200 有效行，leak 0.0051 vs 0.0051、agreement 1.0、κ=1.0。

## 2. 三级 MIA 与同池条件 MIA（200+200）

| 探针 | UBCR_full 锚点 | `full_pba_a20` | 变化 |
|---|---|---|---|
| global L1 surface | — | 0.98 (chance 0.0333) | — |
| global L2 token-NLL | 0.9596 | **0.4611** (chance 0.5433) | **−0.4985（首次近机会）** |
| global L3 hidden | 0.9985 | 1.0 (chance 0.4744) | +0.0015（未破） |
| cond L1 / L2 / L3 | 0.9822 / 0.9711 / 0.9967 | 0.9789 / **0.7689** / 0.9844 | L2 −0.2022, L3 −0.0123 |
| cond_mean | 0.9833 | 0.9107 | **Δcond = +0.0726 < 0.10（强主张未过）** |

## 3. 有界结论

- **正向增量（跨 9 轮首次）**：PBA 在全部严格门槛通过、leak 0.01、retain 0.4212、闭合 0.905 下，
  把 global L2 token-NLL 探针从 0.9596 压至 0.4611（近机会），条件 L2 从 0.9711 压至 0.7689；
  pilot 尺度因果对照（同超参置换）Δ=0.0611≥0.05 且去 GRL 消融恶化 0.0626，说明梯度反转
  表征对齐+条件 NLL 分布匹配确有因果贡献，非单纯模板/表面匹配。
- **仍未破的结构阻断**：L3 hidden 探针 global 1.0000 / cond 0.9844；OOD 作者扰动泄漏 0.45>0.20
  （与 CAP/SBS 同源的泛化失败）；pilot→full cond_mean 0.7844→0.9107（再次出现 pilot 正向衰减）；
  Δcond 0.0726<0.10。全部强主张与 OOD 门槛未过，维持 `non-claim`。
- **定位**：这是负前沿上的**首个部分因果增量**，而非安全遗忘新方法；不得主张成员不可区分、
  隐私保持、collapse-free 或结构性不可能性定理。
- **评审门**：hy4 同家族诊断 trace 见 `R-TOFU/.aris/traces/result-to-claim/2027-01-01_run05_r9/`；
  验收门记录 `REVIEW_UNAVAILABLE(cross-family)`，不得放行。
