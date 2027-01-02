# R11 进度 · lrm-readout-20270102（NON_CLAIM，门槛不放宽）

> 冻结协议：R2MU10 + 0-overlap seed 1001 + 200+200 + 4 策略 greedy fp32 + GPU1。
> 预注册：`R11_DESIGN.md`（执行前冻结）。硬截止 2027-01-02 17:30 CST。
> 跨家族验收门 `REVIEW_UNAVAILABLE(cross-family)`；hy4 仅同家族诊断。

## 1. Idea 阶段（ARIS `/idea-discovery` 压缩执行）
- 文献（压缩检索）：hidden-state leakage/PARS（arXiv 2609.36612）、*Deletion You Can Check*
  （MIA 参考群体反事实效度）、*Probe-Geometry Alignment*（arXiv 2605.01699，读出可被**反转**而非擦除）、
  PERMU（ACL 2026）。→ 报告：`r11_readout/IDEA_REPORT.md`。
- 排名：① **RSR**（读出干预诊断，无训练）② RSC（匹配规范响应一致性训练）③ OOD 判据效度审计。
- **hy4 idea 审计**（trace `2027-01-02_run07_r11`）：RSR `proceed_with_caution`、**RSC `abandon`**、
  OOD 审计 `proceed_with_caution`。按 fail-closed：**本轮不执行任何模型训练**。

## 2. 代码与验证（GPU1）
- `aris_harness/probe_readout.py`：own / swap / canon_a / canon_b / perm / prompt_only / response_only
  读出干预 + 探针交叉迁移（own↔canon/swap）；top-60 与随机 60 对两套配对样本。
- `aris_harness/probe_readout_ci.py`：长度匹配规范响应 `canon_len`、方向校准 AUC、标签翻转重拟合、
  配对 bootstrap CI。

## 3. 已落盘结果
- `RSR_RESULTS.json`（top-60，3 系统）、`RSR_RESULTS_RANDOM.json`（随机 60 对，2 系统）、
  `OOD_VALIDITY_AUDIT.{json,md}`、`RSR_CI_ORIENTATION.json`（进行中）。
- 核心发现（详见 `R11_REPORT.md`）：L3 在**全部**读出干预下 0.9678–1.0000（读出干预效应 ≈0）→
  排除「响应内容混杂」这一简单解释；PBA 的 L2 近机会**只在自身生成分布下成立**（随机配对 own 0.5356，
  干预后 0.92–1.00）；探针迁移 own→canon 0.9847–0.9917，UBCR own→swap 0.3767（方向反转）。
- `RSR_CI_ORIENTATION.json`：长度匹配规范响应 `canon_len` + 方向校准 AUC + 标签翻转重拟合 +
  100 次配对 bootstrap CI → L3 AUC 0.9844–1.0000、CI 下界 0.9602–0.9956（无一接近机会）。
- `RSR_MASK_CONTROL.json`：掩码提示中的标准答案关键实体后 L3 几乎不变（Δ≤0.0045）→
  **作者/实体身份不是 L3 可分性的载体**；提问措辞等其它提示线索仍未排除。
- `QUESTION_TEXT_PROBE.json`（零 GPU）：仅问题文本 TF-IDF 探针全池 AUC 0.9836、top-60 匹配对 0.7333、实体掩码后 0.3178 → 基准 forget/retain 文本本身高度可分。
- 强掩码 / 语义保持专名替换：L3 塌至机会或以下（0.33–0.51）→ L3 依赖问题中具体专名 token，「被遗忘实体内部状态」与「prompt-identity 泄漏」两种解释并存。
- hy4 结果诊断：run08–run13 均 `partial`（high/medium）；最终建议：把 L3 读出描述为**original-prompt/name-token-conditional 且依赖探针标定**，而非已验证的成员状态测量。
  「blocker real」判据未满足（perm≈1.0、prompt_only≈1.0），不得读作可修改的成员阻断。
