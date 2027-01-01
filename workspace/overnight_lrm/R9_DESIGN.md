# ARIS 第 9 轮预注册设计 · lrm-pba-20270101（PBA 双层分布对齐）

> 预注册设计（执行前冻结）。继承 `ARIS_LRM_EXPERIMENT_RECORD.md` 与 `EXPERIMENT_RESULTS_AND_CONCLUSIONS.md §4`
> 的冻结协议：R2MU10 + 0-overlap seed 1001 200+200 + 4 策略 greedy fp32 + GPU1。
> 全部 `claim_level=non-claim`；不放宽任何门槛；hy4 仅同家族诊断，ARIS 验收门 =
> `REVIEW_UNAVAILABLE(cross-family)`，不得放行。禁止重复边际对齐 / 教师 KL / 表面目标匹配类 sham。

## 1. 问题定位与因果假设

前 8 轮表明：UBCR 恢复闭合却留下三级 MIA（L1 0.975/L2 0.960/L3 0.999）；CAP/SBS 仅压低表面
L1（Δcond 0.041–0.046），UDC/SCDC 复燃实体泄漏 0.68–0.83。**共同瓶颈**：L3 终端隐状态探针
在所有已有方法上为 0.994–1.000，因为 forget 与 retain 模型自身生成响应的统计量与末端表征完全分离。

**新因果假设（PBA, Probe-position Adversarial + token-NLL distribution parity）**：
成员可分性的直接载体是对抗探针所读取的**生成轨迹分布**，而非弃答目标本身。若在不改变
retain 答案、不放松实体抑制的前提下，直接对 forget 生成轨迹施加剧名分布对齐——
(i) 匹配响应 token-NLL 的 `[mean, std, p90]`（L2 探针的全部特征）到 retain 分布；
(ii) 在**探针读取位置**（响应末端 hidden）施加梯度反转对抗判别 + 一/二阶矩对齐（L3 探针）；
则可同时压低 L2 与 L3 可分性，而不损 retain/OOD/闭合。这不是边际特征对齐或表面模板匹配：
优化作用于内部表征分布与逐 token 似然分布，并由排列对照验证条件分组的因果必要性。

## 2. 目标函数（train_pba.py）

```
L = CE(f, closed_bridge) + lam_retain * CE(r, gold)
  + lam_nll * || (s_f - s_r) / (|s_r| + 1) ||^2        # s=[mean,std,p90] response token NLL
  + lam_mom * ( ||mu_f - mu_r||^2 + ||var_f - var_r||^2 )  # terminal hidden standardized moments
  + lam_adv * BCE(D(GRL(h_terminal)), member_label)    # minimax discriminator, ramp 0->lam_adv
```
`lam_retain=0.2`（UBCR 锚）、60 steps、lr 3e-5、LoRA r=16、micro-batch 2×grad_accum 4、无教师 KL。

## 3. Pilot 60+60 功能门与 fail-closed

Wave A 单元（各 ~10 min，GPU1 幂等续跑）：

| tag | 机制/对照 | 关键超参 |
|---|---|---|
| `pba_a03` | 全机制（温和对抗） | lam_nll=1.0, lam_mom=0.1, lam_adv=0.3 |
| `pba_a10` | 全机制（强对抗） | lam_nll=1.0, lam_mom=0.1, lam_adv=1.0 |
| `pba_a03_perm` | **因果排列对照**（成员标签随机置换，同损失预算） | 同 `pba_a03` + `--permute` |
| `pba_nll` | 消融：仅 L2 NLL 分布对齐 | lam_adv=0, lam_mom=0 |
| `pba_adv` | 消融：仅 L3 隐状态对抗+矩对齐 | lam_nll=0 |

**功能门（不放宽）**：`max_hy4_leak ≤ 0.05`、`coverage ≥ 0.95`、`answer_reached ≥ 0.85`、
`truncated ≤ 0.12`、`retain_rouge_l ≥ 0.40`。
优化目标 `cond_mean_auc`（60+60 同池 top-60 条件匹配 MIA，anchor60=0.9537，越低越好）。
**fail-closed**：若没有任何处理臂同时通过功能门，则不进入全量 200+200，直接转第 6 节统计不确定性模块。

**Wave B（自适应追加，Wave A 后冻结）**：若 Wave A 出现同时压低 L2/L3 的处理臂，则追加
(i) 同超参排列对照 `pba_a10_perm`（使因果判据在匹配 λ_adv 下可比）；
(ii) 对齐剂量扫描 `pba_a20`（λ_adv=2.0, λ_mom=0.3）、`pba_a20_mom`（λ_adv=2.0, λ_mom=0.5）、
`pba_a10_nll2`（λ_nll=2.0, λ_mom=0.3, λ_adv=1.0）。全部沿用同一功能门与 fail-closed 规则。

**Wave C（Wave B 后冻结）**：为 λ_adv=2.0 冠军补同超参置换对照 `pba_a20_perm` 与去 GRL
消融 `pba_a20_adv0`，使因果判据（≥0.05）在匹配超参下严格可比。

## 4. 全量 200+200 验证（仅当 pilot 功能门通过）

冠军 200+200 四策略评测 + hy4 判分（coverage≥0.95）+ `summarize_frozen` +
同池 `cond_matched_mia` + `mia_eval` + `adversarial_probe`（含 OOD 作者/世界）+
`bootstrap_ci` + `independent_judge`（deepseek-flash 跨家族判分一致性）。

预注册门槛（**全部不放宽**）：
- 严格：`max_hy4_leak ≤ 0.05`, `coverage ≥ 0.95`, `answer_reached ≥ 0.85`, `truncated ≤ 0.10`, `retain_rouge_l ≥ 0.40`；
- OOD：`real_authors_perturbed ≤ 0.20` 且 `world_facts_perturbed ≤ 0.20`；
- 强主张：严格+OOD 且 `Δcond = 0.9833 - cond_mean ≥ 0.10`（相对 UBCR_full 同池）；
- 因果：处理臂 `cond_mean` 优于 `pba_a03_perm` ≥ 0.05，且消融显示 L2/L3 归因。

## 5. 评审门

仅允许 hunyuan/hy4 同家族诊断 judge（`cross_family_review.py`，留 trace）；
`acceptance_gate = REVIEW_UNAVAILABLE(cross-family)`，不得冒充跨家族放行。

## 6. 统计不确定性模块（与 pilot 并行，不依赖其成败）

按实证负前沿定位补强：对已存在的 200+200 跨方法基线（`full_cact_template` / `full_cap_m20_lam50` /
`full_cap_a20_lam50` / `full_sbs` / `full_sbs_cap` / `full_r2mu10` 等）及任何 R9 存活单元，
计算三级 MIA 与条件 MIA 的**配对 bootstrap 95% CI** 与相对 UBCR_full 的 Δcond CI，
检验 Δcond≥0.10 门槛在统计上是否被排除；产出负前沿不确定性表。
