# R10 进度 · lrm-pba-deep-20270102（NON_CLAIM，门槛不放宽）

> 冻结协议：R2MU10 + 0-overlap seed 1001 + 200/200 + 4 策略 greedy fp32 + GPU1。
> 预注册设计见 `R10_DESIGN.md`（执行前冻结）；跨家族验收门 `REVIEW_UNAVAILABLE(cross-family)`，
> hy4 仅同家族诊断；全部 `claim_level=non-claim`。

## 本轮任务
- **Track A（深化正向信号）**：全量同超参置换对照 `full_pba_a20_perm`、全量消融
  `full_pba_a20_adv0` / `full_pba_nll`、多种子 `pba_a20_s2002` / `pba_a20_s3003`、前沿扩展表
  `r10_pba/FRONTIER_R10.json`（不动冻结 16 点 `mi_breakthrough/FRONTIER.json`）。
- **Track B（新因果机制）**：**HSP**（判别子空间擦除，攻击 L3）与 **OGP**（提示空间不变性，攻击 OOD 门槛），
  各配随机方向 / 置换 / 分配对照。

## 执行状态（逐步落盘）
- `full_pba_a20_perm` 全量完成（03:40Z）：leak 0.015、coverage 1.0、retain 0.4221（严格门槛通过）、
  cond L1/L2/L3 = 0.9800 / **0.7244** / 0.9956、cond_mean **0.9000**；global L2 0.6767；
  OOD 作者 0.35 / 世界 0.125；deepseek-flash κ=1.0（193 行，leak 0.0）。
- **决定性因果结果（全量 200+200 同池）**：处理臂 `full_pba_a20` cond_mean 0.9107，**劣于**同超参置换对照
  0.9000 → 因果 Δ=**−0.0107**（门槛 ≥0.05 未过）。R9 的 pilot 因果支持（0.0611）**未在全量存活**，
  PBA 的 L2 改善应归因于配对/对抗损失的通用正则化，而非条件分组对齐（对照的 global L2 0.6767 更差，
  但 cond_mean 与 OOD 反而更好）。维持 `non-claim`，不得主张机制因果性。
- 队列脚本 `workspace/aris_harness/run_r10.sh`（GPU1 幂等断点续跑，硬截止 2027-01-02T08:00:00Z）；
  Track B1 HSP 单元（`hsp_k8` / `hsp_k8_rand` / `hsp_k8_perm` / `hsp_only`）训练中。
- **Track B1 HSP pilot 结果（判别子空间擦除，攻击 L3）**：处理臂 `hsp_k8` cond L1/L2/L3 =
  0.9133 / 0.7044 / 0.9833、cond_mean 0.8670；随机方向对照 `hsp_k8_rand` 0.8370；
  置换标签估计方向对照 `hsp_k8_perm` 0.7955。**两个对照都优于处理臂**，且三者 global L3 均
  0.9978–1.0000 → HSP 的「判别方向」特异性被证伪，cond 下降来自通用正则化；L3 未被攻破。
  `hsp_only`（去掉 L2 分布对齐）与 Track B2 OGP 进行中。
