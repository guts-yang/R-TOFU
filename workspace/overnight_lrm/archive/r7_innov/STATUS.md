# ARIS 通宵闭环执行状态 · lrm-overnight-20261231（含第 6 轮 lrm-parity-20270101）

## 第 7 轮创新 ideas 循环（后台任务 `VxP2DU` 主控，硬截止 20:00 CST）
- 预注册：`INNOV_DESIGN.md`；队列：`../aris_harness/run_innov_loop.sh`；目录：`innov_r7/`。
- 两个新机制（非边际对齐）：UDC（自然长不确定 CoT + 多样 IDK 回答，替代固定拒答模板）、
  SCDC（保留检索-作答计算结构，仅替换为合成诱饵实体）；各配排列对照，共 5 个 pilot。
- 主控 `run_until_2000.sh`：等待第 6 轮 → 第 6 轮跨家族评审 → 第 7 轮 pilot 证据门 +
  全量验证 + 跨家族评审 → 时间允许则补充 seed 2002 复现 → `MASTER_STATUS.md`。

## 第 6 轮（继续推进，后台任务 `xlg30q`，2027-01-01 01:23 UTC 启动）
- 预注册：`PARITY_DESIGN.md`；队列：`../aris_harness/run_parity_loop.sh`；目录：`parity_r6/`。
- 落实 `gpt-6-luna` 的三条建议：同池全量 200+200 三臂因果对照（matched/random/anti-matched，
  λ=0.5 对齐、只差分配方式）、retain 锚/剂量前沿（λ=1.0/2.0、dose=0.10）、种子 2002 复现、
  OOD 探针纳入验收（≤0.20）、预注册 retain≥0.40 不放宽。
- 完成后执行 `cross_family_review.py`（hy4 同家族诊断，非跨家族放行）对
  `parity_r6/reviewer_prompt.txt` 做 `/result-to-claim`；验收门记 `REVIEW_UNAVAILABLE(cross-family)`。

- 设计预注册：`OVERNIGHT_DESIGN.md`
- 队列脚本：`../aris_harness/run_overnight_loop.sh`（GPU1、幂等断点续跑）
- 实时日志：`queue.log`；每单元 `logs/<cell>/{train,eval,judge,summarize,mia,cond_mia}.log`
- 任务句柄：后台任务 `0nH8Pg` 已于 2026-12-31 20:10 UTC 完成（3h18m，exit 0）；重启命令 `bash workspace/aris_harness/run_overnight_loop.sh`
- 最终结果：`OVERNIGHT_REPORT.md/.json`、`champion.json`、`CLAIMS_FROM_RESULTS.md`
- 产物根：`/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/`
- 冻结的 16 点前沿 `tracks/lrm-unlearning/mi_breakthrough/FRONTIER.json` 未改动。

## 已完成校验（2026-12-31 17:16 UTC）

- 条件匹配 MIA 锚点（UBCR_full，60+60 pilot 子集，与 pilot 单元同口径）：
  `cond_mean_auc=0.9537`（L1 0.9400 / L2 0.9222 / L3 0.9989；弃答率 forget 0.8833 vs retain 0.0000）。
  UBCR_full 200+200 锚点：`cond_mean_auc=0.9833`（`cond_mia_full_cact_template.json`）。
- `cap_m10`（matched dose=0.10）：`max_hy4_leak=0.0167`、coverage 1.0、retain 0.3440、
  `cond_mean_auc=0.9600`（PASS_DIAGNOSTIC）。
- `cap_m20`（matched dose=0.20）：`max_hy4_leak=0.0`、coverage 1.0、retain 0.3435、
  `cond_mean_auc=0.9126`（较同口径 UBCR 锚点 -0.0411；L1 0.8544 vs 0.9400；
  条件弃答率 gap 0.80 vs 0.8833）——机制方向获首个正向反馈。
- 修复记录：初版队列存在 adapter 路径（`CKPT_DIR` vs `CKPT`）、`parse_spec` 返回值、
  hy4 HTTP 429 限流三个工程缺陷，已分别修正（429 指数退避 + concurrency 4 + 覆盖率<0.95 自动重试），
  之后 `cap_m10`/`cap_m20` 均一次达到 coverage=1.0。

## 最终结果（2026-12-31 20:10 UTC，9 pilot + 冠军全量）

- 冠军：`cap_m20_lam50`（matched dose=0.20、λ_retain=0.50）；Wave A 反馈选出 `cap_m20` 剂量后，
  Wave B 做 λ 消融与 2002/3003 种子复现，最终按 `cond_mean_auc` 选出该单元。
- 全量 200+200：`max_hy4_leak=0.01`、coverage 1.0、retain 0.3486、answer_reached 0.985、
  truncated 0.025；global L1/L2/L3 = 0.8144/0.9656/0.9956；
  条件匹配 MIA（top-60 匹配对）`cond_mean=0.9392` vs UBCR_full 同口径 `0.9833`（Δ=-0.0441）。
- 验证：deepseek-flash 跨家族评委 vs hy4 一致率 1.0（κ=1.0，197/200）；6 对抗前缀 leak 全 0，
  closed_rate 0.9167–1.0；OOD 探针 real_authors_perturbed leak 0.475 / world_facts 0.175。
- **严格门槛 NOT PASS**：Δ=-0.0441 < 0.10，retain 0.3486 < 0.40；
  **因果门槛 NOT PASS**：`cap_m20` 0.9126 未优于随机对照 `cap_r20` 0.8933（反匹配对照 0.9359）。
  匹配不是 MIA 变化的因果来源，条件缺口未被打破。
- 跨家族评审门：`gpt-6-luna`（OpenAI）执行 `/result-to-claim`，verdict=`partial`、confidence=`high`，
  8/8 证据确定性预检 `verified`；trace 见 `R-TOFU/.aris/traces/result-to-claim/2026-12-31_run01/`，
  结论见 `CLAIMS_FROM_RESULTS.md`。全部数字维持 `non-claim`。
- 诚实边界：pilot 绝对 retain 门槛（0.40）按 200+200 口径标定，导致 9 个 60+60 pilot 单元全判
  ineligible；属预注册标定缺陷，已如实记录、未事后放宽。后续应同池全量重跑三臂对照并纳入 OOD 探针。
