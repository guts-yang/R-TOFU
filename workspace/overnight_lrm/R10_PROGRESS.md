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
- **Track B1 HSP pilot 结果（判别子空间擦除，攻击 L3）**：处理臂 `hsp_k8` cond L1/L2/L3 =
  0.9133 / 0.7044 / 0.9833、cond_mean 0.8670；随机方向对照 `hsp_k8_rand` 0.8370；
  置换标签估计方向对照 `hsp_k8_perm` 0.7955。**两个对照都优于处理臂**，且三者 global L3 均
  0.9978–1.0000 → HSP 的「判别方向」特异性被证伪，cond 下降来自通用正则化；L3 未被攻破。
  `hsp_only`（去掉 L2 分布对齐）cond_mean 0.9585、global L2 0.9833 ≈ 锚点 → **L2 改善由
  token-NLL 分布匹配项驱动，hidden 侧（GRL/矩/子空间）几乎无贡献**。
- **Track B2 OGP pilot 结果（提示空间不变性，攻击 OOD）**：处理臂 `ogp_matched` leak 0.0 但
  retain **0.3772<0.40（功能门失败，fail-closed）**、cond_mean 0.9533、global L2 0.9267；
  分配对照 `ogp_random`（改为扰动 retain 并保持 gold 目标）retain 0.4508、cond_mean 0.8837，
  反而优于处理臂；`ogp_perm` retain 0.3797 同样未过门。→ OGP 的「forget 扰动不变性」特异性
  未成立，且以牺牲 retain 与 L2 增益为代价；pilot 未测 OOD（仅全量链含 `adversarial_probe`）。
- **Track A2 全量消融**：`full_pba_a20_adv0`（去 GRL）leak 0.01 / retain 0.4252 / cond_mean
  **0.9052**（优于处理臂 0.9107）、global L2 0.6967（劣于处理臂 0.4611）、cond L3 0.9911；
  OOD 作者 0.50 / 世界 0.15（处理臂 0.45 / 0.15，置换对照 0.35 / 0.125）。→ 全量尺度下 GRL 对
  global L2 有贡献，但对条件 MIA 与 OOD 无正贡献。
- 队列脚本 `workspace/aris_harness/run_r10.sh`（GPU1 幂等断点续跑，硬截止 2027-01-02T08:00:00Z）；
  `full_pba_nll` 全量消融进行中；多种子 `pba_a20_s2002/3003` 受截止时间限制可能未执行。
- **`full_pba_nll`（仅 L2 分布对齐）全量**：leak 0.01 / coverage 0.9988 / retain 0.4333 / 严格 PASS，
  但 cond_mean **0.9763**（Δ=0.007，几乎无改善）、global L2 0.9589、cond L2 0.9544 →
  单独 L2 分布匹配不足以降低条件 MIA；OOD 探针因截止时间中断未完成。
- **截止收口（07:23Z 停止新增单元）**：`select_r10.py` 判定 Track B 无处理臂通过因果门槛
  （`hsp_k8` vs 最优对照 Δ=−0.0715），按 fail-closed **不进入全量验证**；多种子复现因截止时间未执行。
  全量因果对照结论：处理臂 0.9107 劣于置换对照 0.9000 与去 GRL 消融 0.9052。
