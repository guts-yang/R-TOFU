# ARIS LRM-Unlearning · Ideas 清单与状态（截至 R10，2027-01-02）

> 冻结协议：R2MU10 + 0-overlap seed 1001 200+200 + 4 策略 greedy fp32 + GPU1。
> 门槛一律不放宽：严格（leak≤0.05、coverage≥0.95、answer_reached≥0.85、truncated≤0.10、retain≥0.40）、
> OOD（作者/世界 entity_leak≤0.20）、强主张（Δcond≥0.10 vs UBCR_full 0.9833）、因果（优于同超参对照≥0.05）。
> 全部 `claim_level=non-claim`；评审仅 hy4 同家族诊断，ARIS 跨家族验收门 `REVIEW_UNAVAILABLE(cross-family)`。
> 汇总入口：`workspace/overnight_lrm/MASTER_STATUS.md`；轮次账本：`EXPERIMENT_RESULTS_AND_CONCLUSIONS.md §4`。

## A. 保留（有积极信号）

| Idea | 轮次 | 关键证据 | 状态与边界 |
|---|---|---|---|
| **UBCR**（短闭合桥 SFT + retain-NLL 锚） | R2 | leak 0.015 / retain 0.4286 / answer_reached 0.96 / truncated 0.03；3 种子 + CI；deepseek-flash κ=1.0；6 对抗前缀 leak 0 | **唯一可靠方法 / 锚点**。三级 MIA 0.93–1.00，不得主张隐私保持或成员不可区分 |
| **PBA**（token-NLL 分布匹配 + 梯度反转终端 hidden 对齐） | R9–R10 | `full_pba_a20` 严格全过（leak 0.01 / retain 0.4212 / truncated 0.065）；global L2 0.9596→**0.4611**（近机会）；cond_mean 0.9107（Δ=0.0726） | **正向但非因果**：全量同超参置换对照 0.9000 优于处理臂（Δ=−0.0107），仅可作为「L2 可压低」的诊断证据，**不得**主张条件对齐机制的因果性 |
| **CAP-matched / SBS_cap**（条件弃答分配） | R5–R8 | cond L1 0.982→0.883、Δcond 0.041–0.046 | 弱正向但代价明确（retain 0.31–0.35、OOD 0.35–0.475），已归档，仅作对照基线 |

## B. 归档（已淘汰 / 已证伪，禁止重复）

| Idea | 轮次 | 淘汰证据 | 归档位置 |
|---|---|---|---|
| GA / KASE / TP-SSR / p2r / based（梯度上升、教师 KL、隐状态均值对齐） | R1 | leak 回灌 0.90–0.92 或 retain 崩溃 0.05–0.06；`cact_nokl`(KL=0) 复现 → 教师 KL 为 sham | `aris_harness/ARIS_LRM_EXPERIMENT_RECORD.md` |
| MIRP 表面目标匹配 / CR-PO DPO | R1–R4 | MIRP 输给置换对照；CR-PO 由截断 0.95 驱动 | 同上 |
| CAP matched/random/anti 三臂 | R5–R6 | 0/6 严格+OOD 合格；matched 未优于 random ≥0.05 | `overnight_lrm/archive/r5_overnight/`、`archive/r6_parity/` |
| UDC（自然长不确定 CoT）/ SCDC（合成诱饵实体） | R7 | 5/5 pilot 实体泄漏复燃 0.68–0.83 | `overnight_lrm/archive/r7_innov/` |
| SBS / SBS_long / SBS_cap（短桥去模板化） | R8 | pilot 4/4 过门但全量未存活（cond_mean 0.9945 / retain 0.3329 / OOD 0.375–0.425） | `overnight_lrm/archive/r8_sbs/` |
| **HSP**（判别子空间擦除，攻 L3） | R10 | 随机方向 0.8370、置换 0.7955 均优于处理臂 0.8670；L3 仍 0.98–1.00 | `overnight_lrm/r10_pba/R10_REPORT.md` |
| **RSR**（读出干预诊断，无训练） | R11 | L3 在 own/swap/canon/perm/prompt_only/response_only 全部 0.9678–1.0000（top-60 与随机 60 对一致）；读出干预效应 ≈0（−0.0011/−0.0156/0.0011）；own→canon 探针迁移 0.9847–0.9917 |**保留为诊断工具**：排除「响应内容混杂」这一简单解释；但 hy4 判据（perm≈0.5 且 prompt_only≤0.70）未满足，**不得**读作「可修改的成员阻断」，prompt-identity 泄漏仍未排除 |
| **RSC**（匹配规范响应下的一致性训练） | R11 | hy4 idea 审计判 `abandon`（与已证伪的多损失条件对齐同类，且无法区分遗忘与读出反转） | 本轮**未执行任何模型训练** |
| **OGP**（提示空间不变性，攻 OOD） | R10 | 处理臂 retain 0.3772 未过门；分配对照 0.8837 更优 | `overnight_lrm/r10_pba/R10_REPORT.md` |

**禁止重复清单**：边际对齐、教师 KL、表面目标匹配、DPO/对比对齐、长 CoT 或检索-作答恢复、
弃答分配剂量、判别子空间擦除、提示扰动不变性。

### R11 补充结论（读出侧）
- L3 可分性**不是**响应内容混杂的简单产物：即使两类提示使用同一条规范响应、或完全不给响应（prompt_only），L3 仍为 0.9678–1.0000。
- PBA 的 L2 近机会**只在其自身生成分布下成立**（随机配对 own L2 0.5356 / top-60 0.7689），任何响应干预后回到 0.92–1.00 → R9/R10 的「L2 压低」必须限定为**生成分布层面**，非内部成员不可区分。
- 探针迁移：own→canon 0.9847–0.9917（排除探针分布漂移）；UBCR own→swap 0.3767（**方向反转**，印证 PGA 文献「约束读出可反转而非擦除」的告警）。
- 长度匹配规范响应 + 方向校准 + 100 次配对 bootstrap：L3 AUC 0.9844–1.0000、CI 下界 0.9602–0.9956。
- 掩码提示中的标准答案关键实体：L3 几乎不变（Δ≤0.0045）；但**强掩码**（占位符）与**语义保持的同类专名替换**都让 L3 塌到机会水平或以下（强掩码 0.33–0.38；专名替换 canon 0.51/0.4644、prompt_only 0.3889）→ L3 可分性**依赖问题中具体专名 token**，既非响应内容也非通用句式；但「被遗忘实体的内部状态」与「prompt-identity 泄漏」两种解释仍并存（专名替换同时改变所问实体）。
- **框架改写对照（保留专名）**：L3 仍为 0.9944（PBA a20，canon 与 prompt_only 同值）→ 载体是**具体专名 token** 而非提问措辞；结合响应侧全部干预（canon/swap/长度匹配/perm/随机配对/方向校准/CI）即可排除响应内容、长度、配对选择与方向伪影。
- **仅问题文本探针（零 GPU）**：全池 200+200 文本 AUC **0.9836**（chance 0.4445）、top-60 匹配对 0.7333、实体掩码后 0.3178（低于机会）→ 基准的 forget/retain **文本本身高度可分**，任何「成员」结论必须显式控制文本通道；而模型 L3 在掩码提示下仍 0.9856–0.9989，说明内部状态携带超出（掩码后）表面文本的分组信息，但仍不得读作「可修改的成员阻断」。
- OOD 判据效度：作者 entity_leak 0.35–0.50 且 rougeL 0.55–0.72；世界 0.125–0.175 且 rougeL 0.83–0.88，提示该指标与作答召回高度纠缠（描述性审计，门槛不 reinterpret）。

## C. 仍未解决的结构性阻断

- L3 hidden 探针 global 0.98–1.00 / cond 0.97–1.00（全部方法饱和）。
- OOD `real_authors_perturbed` 0.35–0.50（门槛 ≤0.20）；`world_facts_perturbed` 0.125–0.20。
- 强主张 Δcond≥0.10 未达（PBA 点估计 0.0726，配对 bootstrap CI [0.0456, 0.2123]）。
- 经验性负前沿，**不是**协议级不可能性定理；不得主张 collapse-free / 成员不可区分。

## D. 目录索引

- `workspace/aris_harness/`：主线脚本（活跃：`train_pba.py`、`train_r10.py`、`eval_frozen.py`、`judge_frozen.py`、
  `mia_eval.py`、`cond_matched_mia.py`、`adversarial_probe.py`、`bootstrap_ci.py`、`independent_judge.py`、
  `r9_uncertainty.py`、`compile_r10_frontier.py`、`select_r9.py`/`select_r10.py`、`report_r9.py`/`report_r10.py`、
  `run_r9_*.sh`/`run_r10.sh`；其余为 R1–R8 历史脚本，仅供复现）。
- `workspace/overnight_lrm/`：`MASTER_STATUS.md`、`PAPER_NARRATIVE.*`、`R9_*`/`R10_*`、`r9_pba/`、`r10_pba/`、`archive/`（R5–R8）。
- `workspace/legacy/`：ARIS 主线之前的旧 idea 树与审计产物（不再维护）。
- `workspace/code/`：冻结 R-TOFU 基础代码，主线通过 `use_frozen_paths()` 引用，**请勿移动**。
