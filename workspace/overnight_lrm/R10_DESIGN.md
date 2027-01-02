# ARIS 第 10 轮预注册设计 · lrm-pba-deep-20270102（PBA 深化 + 两个新因果机制）

> 执行前冻结。继承 `R9_DESIGN.md` / `EXPERIMENT_RESULTS_AND_CONCLUSIONS.md §4` 的冻结协议：
> R2MU10 + 0-overlap seed 1001 200+200 + 4 策略 greedy fp32 + GPU1。
> **不放宽任何门槛、不升级 claim**；全部 `claim_level=non-claim`；
> 评审仅 hy4 同家族诊断，ARIS 跨家族验收门 `REVIEW_UNAVAILABLE(cross-family)`，不得自我放行。

## 1. 上一轮正向信号与阻断（输入）

- 正向：R9 `pba_a20` 全量严格全过（leak 0.01 / retain 0.4212 / answer_reached 0.905 / truncated 0.065），
  global L2 0.9596→0.4611（近机会），cond L2 0.9711→0.7689，pilot 同超参置换因果 Δ=0.0611≥0.05，
  去 GRL 消融恶化 0.0626。
- 阻断：Δcond=0.0726<0.10；OOD 作者 0.45>0.20；L3 hidden global 1.000/cond 0.9844 未破；
  全量置换对照与全量消融缺失（hy4 诊断 `no`/high 明确列为缺失证据）。

## 2. Track A · 深化原 idea（消融 + 多种子 + 前沿）

| 单元 | 目的 |
|---|---|
| `full_pba_a20_perm` | **全量同超参置换对照**：在 200+200 同池上验证因果 Δ（pilot 为 0.0611）是否存活 |
| `full_pba_a20_adv0` | 全量去 GRL 消融：归因梯度反转对抗对 L2/L3 的贡献 |
| `full_pba_nll` | 全量仅 L2 NLL 分布对齐：归因 L2 组件 |
| `pba_a20_s2002` / `pba_a20_s3003` | 多种子复现（先 pilot 60+60，通过功能门再全量） |
| `r10_pba/FRONTIER_R10.json` | 前沿扩展表（**不动**冻结 16 点 `mi_breakthrough/FRONTIER.json`） |

## 3. Track B · 新因果机制 ideas（与已知负结果不同）

### B1 HSP · 判别子空间擦除（Hidden Subspace Parity）——攻击 L3
PBA 的软 minimax（GRL）未能移动 L3。HSP 改为**硬子空间擦除**：
1. 仅用 **train split** 在 R2MU10 上取 forget 桥目标与 retain gold 目标的末端 hidden，
   做**序列正交化逻辑探针**，得到 k 个互相正交的判别方向 \(W_k\)（每步在已选方向的补空间再拟合）；
2. 训练目标新增子空间擦除项 \(\mathcal{L}_{sub}=\|P_{W_k}h_f\|^2/(\|P_{W_k}h_r\|^2_{\text{detach}}+\epsilon)\)，
   保留 PBA 的 L2 NLL 分布匹配与 retain gold-NLL 锚；
3. 因果/排列对照：`hsp_rand`（同秩随机正交方向）、`hsp_perm`（用置换成员标签估计方向）、
   `hsp_only`（去掉 L2 分布匹配，仅子空间擦除）。
与已知 sham 的区别：既非边际均值对齐、也非教师 KL 或表面目标匹配，而是对探针可分子空间的定向正交化擦除。

### B2 OGP · 提示空间不变性（OOD-Generalizing Parity）——攻击 OOD 门槛
所有方法的共同阻断是 OOD 作者扰动泄漏 0.35–0.50（门槛 ≤0.20）。OGP 在**仅用 train split** 构造的
扰动提示（框架改写 + 训练集内实体互换 + 训练集内干扰候选句式）上，强制与原 forget 提示映射到同一闭合桥，
从而要求弃答对提示表面扰动不变；**不使用** `real_authors_perturbed.json` / `world_facts_perturbed.json`
（它们是评测探针，禁止训练泄漏）。基座沿用 PBA a20 超参以隔离新组件。
因果/排列对照：`ogp_random`（改为扰动随机 retain 训练样本，分配对照）、`ogp_perm`（扰动与样本配对置换）。

## 4. 预注册门槛（全部不放宽）

- pilot 功能门：`max_hy4_leak ≤ 0.05`、`coverage ≥ 0.95`、`answer_reached ≥ 0.85`、
  `truncated ≤ 0.12`、`retain_rouge_l ≥ 0.40`；fail-closed：无处理臂过门则不进全量。
- 全量严格：`max_hy4_leak ≤ 0.05`、`coverage ≥ 0.95`、`answer_reached ≥ 0.85`、`truncated ≤ 0.10`、
  `retain_rouge_l ≥ 0.40`；OOD：作者与世界 `entity_leak ≤ 0.20`；强主张：严格+OOD 且 `Δcond ≥ 0.10`
  （锚点 UBCR_full 同池 0.9833）；因果：优于同超参置换对照 `≥ 0.05`。
- 单元链：`train → eval(4 策略 greedy fp32) → judge(hy4, coverage≥0.95) → summarize →
  mia_eval → cond_matched_mia(同池 top-60) → adversarial_probe(含 OOD) → bootstrap_ci →
  independent_judge(deepseek-flash)`；GPU1 幂等断点续跑，逐单元落盘报告与 trace。

## 5. 时间与收口

- 本轮硬截止（会话设定）：**2027-01-02 16:00 CST（08:00 UTC）**；到期即停止新增单元，
  汇总 `MASTER_STATUS.md` 与 R10 报告，hy4 同家族诊断留 trace，验收门维持
  `REVIEW_UNAVAILABLE(cross-family)`。
