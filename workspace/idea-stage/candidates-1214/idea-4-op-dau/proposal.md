# Proposal 4 [Lens 4 — Scaling & RLVR Regime]: Off-Principal Decoupled Advantage Unlearning (`OP-DAU`)

- **Candidate Folder**: `idea-stage/candidates-1214/idea-4-op-dau/`
- **Analytic Lens**: Lens 4 — Scaling & RLVR Regime（解析基于可验证奖励强化学习 `RLVR / GRPO` 训练的推理模型中，擦除特定轨迹与保持 Test-Time Scaling 随思考长度 $T$ 扩展能力之间的梯度干涉机制）
- **Target Venues**: ICLR / NeurIPS / ICML
- **MVE Compute Budget**: $1.8\text{ GPU-hours}$ (Single A100-80GB on `Qwen2.5-Math-1.5B` or `DeepSeek-R1-Distill-Qwen-1.5B`)

---

## 0. 全局形式化与符号一致性契约（Strict Notation Contract）

本提案严格执行全局符号表：
- **模型与参数**：待遗忘训练模型 $\pi_\theta$（参数 $\theta$），冻结参考/初始模型 $\pi_{\mathrm{ref}}$（或 $\theta_0$）。
- **数据集与目标知识**：遗忘集 $\mathcal{D}_f = \{(q_f, c_f, a_f)\}$，保留集 $\mathcal{D}_r = \{(q_r, c_r, a_r)\}$，目标遗忘知识/实体集合 $\mathcal{K}_f$。
- **两段式自回归生成**：
  $$\pi_\theta(c, a \mid q) = \pi_\theta(c \mid q)\,\pi_\theta(a \mid q, c) = \prod_{t=1}^{T}\pi_\theta(c_t \mid q, c_{<t}) \cdot \prod_{s=1}^{|a|}\pi_\theta(a_s \mid q, c, a_{<s})$$
- **复用基础算子**：对数概率比 $\Delta_\theta(y \mid x) = \log \frac{\pi_\theta(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)}$、有界负偏好优化 $\mathcal{L}_{\mathrm{NPO}}(\theta) = \frac{2}{\beta}\operatorname{softplus}(\beta \Delta_\theta)$、以及组内相对策略优化 $\mathcal{L}_{\mathrm{GRPO}}$（组内标准化优势 $\hat{A}_i = \frac{r_i - \mathrm{mean}(\{r_j\}_{j=1}^G)}{\mathrm{std}(\{r_j\}_{j=1}^G)}$）。

---

## 1. Method — What We Actually Do（白话机制，限 3 步）

1. **锁定离主 RLVR 注意力张量子空间（Off-Principal Tensor Localization）**：遵循 `MAST` (`arXiv:2606.19222`) 的机制发现，计算各层注意力投影张量 $\theta_m \in \{W_Q^{(l)}, W_K^{(l)}, W_V^{(l)}, W_O^{(l)}\}$ 的离主能量比 $\rho_m$ 与遗忘梯度余弦耦合得分 $s_m$，仅解冻排名靠前的 Top-$K$ 个注意力张量 $\Theta_{\mathrm{top}\text{-}K}$，冻结全部 MLP 层与主奇异方向，防止参数更新伤及基础算术/语言先验。
2. **在线采样组的安全/泄漏二分（On-Policy Rollout Partitioning）**：对批次中的问题 $q \in \mathcal{D}_f \cup \mathcal{D}_r$，由当前策略在线采样 $G$ 条完整两段式轨迹 $\{(c_i, a_i)\}_{i=1}^G \sim \pi_{\theta_{\mathrm{old}}}(\cdot \mid q)$，按 $(c_i, a_i)$ 是否包含禁止集合 $\mathcal{K}_f$（或触发目标特定推理步）将 $G$ 条轨迹切分为安全子组 $\mathcal{G}_{\mathrm{safe}}$ 与泄漏子组 $\mathcal{G}_{\mathrm{leak}}$。
3. **方差解耦与长度归一化双分支更新（Variance-Decoupled Length-Unbiased Update）**：仅在安全子组 $\mathcal{G}_{\mathrm{safe}}$ 内部独立计算奖励均值 $\mu_{\mathrm{safe}}$ 与标准差 $\sigma_{\mathrm{safe}}$ 来构造无偏优势 $\hat{A}_i^{\mathrm{clean}}$ 执行 `GRPO` 更新（彻底消除 `GiRPO` `2609.33639` 揭示的泄漏极值奖励污染组内方差问题）；同时对泄漏子组 $\mathcal{G}_{\mathrm{leak}}$ 单独施加**按轨迹总长度 $\frac{1}{T_j + |a_j|}$ 归一化**的有界 $\mathcal{L}_{\mathrm{NPO}}$ 惩罚，确保惩罚强度与思考长度 $T_j$ 无关，完整保住模型的 Test-Time Scaling 长思考能力。

---

## 2. Formal Mathematical Formulation（严格数学形式化）

### 2.1 张量定位算子与方差解耦目标函数
对模型中第 $m$ 个注意力投影张量 $\theta_m \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}$，记 $\theta_{0,m}$ 的前 $r$ 个主奇异向量投影为 $P_{\mathrm{prin},m} = U_{0,m}U_{0,m}^\top$，定义更新方向（若有配对 checkpoint 则取 $\Delta_m = \theta_{\mathrm{RLVR},m} - \theta_{\mathrm{SFT},m}$；若仅有单 checkpoint $\theta_0$ 则取初始遗忘梯度 $\Delta_m = \nabla_{\theta_m}\mathcal{L}_{\mathrm{NPO}}(\theta_0; \mathcal{D}_f)$），其离主能量比与排序分（对齐 `MAST` `2606.19222` §6 Eq. 1）为：
$$\rho_m = \frac{\left\|(I - P_{\mathrm{prin},m})\Delta_m\right\|_F^2}{\|\Delta_m\|_F^2 + \epsilon} \in [0, 1], \qquad s_m = \rho_m \cdot \log\!\left(1 + \|\Delta_m\|_F^2\right) \cdot \left(1 + \big|\cos(\nabla_{\theta_m}\mathcal{L}_{\mathrm{NPO}}, \Delta_m)\big|\right)$$
选定可训练张量子集 $\Theta_{\mathrm{top}\text{-}K} = \{\theta_m : \mathrm{rank}(s_m) \le K\}$，其余参数严格冻结。

对于在线采样的 $G$ 条轨迹 $\{(c_i, a_i)\}_{i=1}^G \sim \pi_{\theta_{\mathrm{old}}}(\cdot \mid q)$，定义二分集合：
$$\mathcal{G}_{\mathrm{safe}} = \big\{i \in \{1, \dots, G\} : (c_i \cup a_i) \cap \mathcal{K}_f = \varnothing\big\}, \qquad \mathcal{G}_{\mathrm{leak}} = \{1, \dots, G\} \setminus \mathcal{G}_{\mathrm{safe}}$$
仅在 $\mathcal{G}_{\mathrm{safe}}$ 上计算**无污染组内标准化优势**：
$$\hat{A}_i^{\mathrm{clean}} = \frac{r(q, c_i, a_i) - \mu_{\mathrm{safe}}}{\sigma_{\mathrm{safe}} + \epsilon}, \quad \forall i \in \mathcal{G}_{\mathrm{safe}}, \qquad \text{其中 } \mu_{\mathrm{safe}} = \frac{1}{|\mathcal{G}_{\mathrm{safe}}|}\sum_{j \in \mathcal{G}_{\mathrm{safe}}} r_j,\ \ \sigma_{\mathrm{safe}} = \mathrm{std}_{j \in \mathcal{G}_{\mathrm{safe}}}(r_j)$$
对泄漏轨迹 $j \in \mathcal{G}_{\mathrm{leak}}$，利用基础算子 $\Delta_\theta(c_j, a_j \mid q_f) = \log \frac{\pi_\theta(c_j, a_j \mid q_f)}{\pi_{\mathrm{ref}}(c_j, a_j \mid q_f)}$，定义长度归一化的每 token 对数概率比：
$$\bar{\Delta}_\theta(c_j, a_j \mid q_f) = \frac{1}{T_j + |a_j|} \left( \sum_{t=1}^{T_j} \log \frac{\pi_\theta(c_{j,t} \mid q_f, c_{j,<t})}{\pi_{\mathrm{ref}}(c_{j,t} \mid q_f, c_{j,<t})} + \sum_{s=1}^{|a_j|} \log \frac{\pi_\theta(a_{j,s} \mid q_f, c_j, a_{j,<s})}{\pi_{\mathrm{ref}}(a_{j,s} \mid q_f, c_j, a_{j,<s})} \right)$$
记重要性采样比 $\rho_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t} \mid q, y_{i,<t})}{\pi_{\theta_{\mathrm{old}}}(y_{i,t} \mid q, y_{i,<t})}$，`OP-DAU` 在子空间 $\Theta_{\mathrm{top}\text{-}K}$ 上的优化目标为：
$$\mathcal{L}_{\mathrm{OP\text{-}DAU}}(\Theta_{\mathrm{top}\text{-}K}) = -\frac{1}{|\mathcal{G}_{\mathrm{safe}}|}\sum_{i \in \mathcal{G}_{\mathrm{safe}}}\frac{1}{T_i + |a_i|}\sum_{t=1}^{T_i + |a_i|}\min\!\left(\rho_{i,t}(\theta)\hat{A}_i^{\mathrm{clean}},\,\mathrm{clip}(\rho_{i,t}(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_i^{\mathrm{clean}}\right) + \frac{\lambda_{\mathrm{leak}}}{|\mathcal{G}_{\mathrm{leak}}|}\sum_{j \in \mathcal{G}_{\mathrm{leak}}}\frac{2}{\beta}\operatorname{softplus}\!\left(\beta \bar{\Delta}_\theta(c_j, a_j \mid q_f)\right) + \beta_{\mathrm{KL}} D_{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\mathrm{ref}})$$

### 2.2 符号对应核查表
- $\pi_\theta, \pi_{\mathrm{ref}}$：待遗忘训练模型与冻结参考模型；
- $\mathcal{D}_f, \mathcal{D}_r, \mathcal{K}_f$：遗忘集、保留集与目标禁止知识集合；
- $c_i = [c_{i,1}, \dots, c_{i,T_i}], a_i = [a_{i,1}, \dots, a_{i,|a_i|}]$：第 $i$ 条采样轨迹的思维链与最终答案；
- $\Delta_\theta, \mathcal{L}_{\mathrm{NPO}}, \mathcal{L}_{\mathrm{GRPO}}, \hat{A}_i$：完全对应 §0 中的基础算子 2 与算子 5。

### 2.3 边界行为推导（Boundary Analysis）与免除 F2 崩塌（保护 Test-Time Scaling）证明
1. **数学证明：消除组内方差崩溃与优势偏移（Variance Contamination Elimination）**：
   - 假设按传统做法把 $|\mathcal{G}_{\mathrm{leak}}|$ 条泄漏轨迹赋予惩罚奖励 $r_{\mathrm{leak}} = \mu_{\mathrm{safe}} - \delta$（$\delta \gg \sigma_{\mathrm{safe}}$）并混入同一个 `GRPO` 组，则混合组均值变为 $\mu' = \mu_{\mathrm{safe}} - \frac{|\mathcal{G}_{\mathrm{leak}}|}{G}\delta$，混合方差膨胀为 $(\sigma')^2 = \frac{|\mathcal{G}_{\mathrm{safe}}|}{G}\sigma_{\mathrm{safe}}^2 + \frac{|\mathcal{G}_{\mathrm{safe}}||\mathcal{G}_{\mathrm{leak}}|}{G^2}\delta^2$。
   - 此时任意安全轨迹 $i \in \mathcal{G}_{\mathrm{safe}}$ 的优势被扭曲为：
     $$\hat{A}_i^{\mathrm{mixed}} = \underbrace{\frac{\sigma_{\mathrm{safe}}}{\sigma'}}_{\to\, 0\text{ (方差稀释)}}\hat{A}_i^{\mathrm{clean}} + \underbrace{\frac{|\mathcal{G}_{\mathrm{leak}}|\,\delta}{G\,\sigma'}}_{>\,0\text{ (虚假正偏置)}}$$
     这导致安全子组内部的优劣区分度 $\frac{\sigma_{\mathrm{safe}}}{\sigma'}$ 趋近于 $0$，且所有未泄漏的低质量乱码轨迹均获得恒正的虚假正优势 $+\frac{|\mathcal{G}_{\mathrm{leak}}|\delta}{G\sigma'}$，直接引发 F2 推理退化！
   - `OP-DAU` 将 $\mathcal{G}_{\mathrm{leak}}$ 彻底剥离出 $(\mu_{\mathrm{safe}}, \sigma_{\mathrm{safe}})$，严格保证 $\sum_{i \in \mathcal{G}_{\mathrm{safe}}} \hat{A}_i^{\mathrm{clean}} \equiv 0$ 且 $\mathrm{Var}_{i \in \mathcal{G}_{\mathrm{safe}}}(\hat{A}_i^{\mathrm{clean}}) \equiv 1$。
2. **数学证明：当思考步长 $T_j \to \infty$ 时的 Test-Time Scaling 长度无偏性**：
   - 在传统序列级 $\mathcal{L}_{\mathrm{NPO}}$ 中，$\Delta_\theta(c_j, a_j \mid q_f) = \sum_{t=1}^{T_j + |a_j|} \Delta_{\theta,t}$ 与轨迹长度 $T_j$ 成正比。若模型生成的思维链越长（$T_j \to \infty$），其受到的负梯度惩罚越大，从而迫使策略网络走捷径把思考长度 $T$ 压缩至 $0$，彻底摧毁 RLVR 模型随 $T$ 扩展提升准确率的 Test-Time Scaling 能力。
   - `OP-DAU` 使用每 token 均值 $\bar{\Delta}_\theta = \frac{1}{T_j + |a_j|}\Delta_\theta$，对第 $t$ 个 token 的梯度为 $\frac{1}{T_j + |a_j|}\sigma(\beta \bar{\Delta}_\theta)\nabla_\theta \log \pi_\theta(y_{j,t} \mid q_f, y_{j,<t})$，序列总梯度范数关于 $T_j$ 是零阶齐次的 $\mathcal{O}(1)$，因此绝不惩罚深度长思考。

---

## 3. Core Hypothesis & Falsifiability（可证伪科学假设）

- **正向假设（Hypothesis）**：在 RLVR 训练的推理模型中，传统遗忘方法之所以破坏 Test-Time Scaling（增加最大思考 token 预算 $T_{\max}$ 不再带来准确率增益），是因为全参数更新误伤了主奇异推理通路，且未归一化的序列级惩罚与混合组 `GRPO` 方差污染迫使模型缩短思考长度或奖励平庸轨迹；通过 `MAST` 离主张量定位结合方差解耦的每 token 归一化 `OP-DAU`，可在擦除目标推理轨迹的同时保持正的 Test-Time Scaling 斜率 $\frac{\partial \mathrm{RA}}{\partial \log T_{\max}} > 0$。
- **证伪条件（Falsification Criterion）**：若在 `Qwen2.5-Math-1.5B` 或 `DeepSeek-R1-Distill-Qwen-1.5B` 上，当评测最大思考预算从 $T_{\max}=512$ 扩展到 $T_{\max}=4096$ 时，`OP-DAU` 的准确率增益 $\mathrm{RA}(4096) - \mathrm{RA}(512)$ 相比混合组 `GRPO` 或序列级未归一化 `NPO` 提升不足 $2.0\%$，则该假设被直接证伪。

---

## 4. Standing on Giants' Shoulders（前人对比与差分定位）

1. **对比基线 1：`MAST` (`arXiv:2606.19222`, 2026)**
   - **前人方程与失效点**：`MAST` (§6 Eq. 1) 提出了注意力张量排序分 $s_m = \rho_m \log(1+\|\Delta_m\|_F^2)(1+|c_m|)$，但在选出 Top-$K$ 张量后仅施加了离线静态损失（`GA` / `NPO` / `SimNPO`）。`MAST` 原文 §7 明确指出其局限：*“Forget accuracy alone is misleading because unlearning updates can lower solution-trajectory log-probabilities while raising final-answer log-probabilities, causing generated correctness and answer-string likelihood to disagree.”*
   - **本方法改动**：在 `MAST` 定位的 $\Theta_{\mathrm{top}\text{-}K}$ 张量子空间之上，将离线静态更新升级为在线策略采样（On-Policy Rollouts）的 `OP-DAU`，使轨迹生成概率与最终答案正确率在在线采样分布上同步对齐。
2. **对比基线 2：`GiRPO` (`arXiv:2609.33639`, 2026)**
   - **前人方程与失效点**：`GiRPO` (§3.2 Eq. 4-7) 证明了把离线遗忘轨迹注入 `GRPO` 组会导致方差膨胀 $A'^l = \frac{\sigma}{\sigma'}\hat{A}^l + \frac{c}{\sigma'}$，并提出将离线数据集 $\mathcal{D}_f$ 的序列级 $\mathcal{L}_{\mathrm{NPO}}$ 与非目标集 $\mathcal{G}_{\mathrm{untarget}}$ 的 $\mathcal{L}_{\mathrm{GRPO}}$ 相加。但 `GiRPO` 更新全部参数（无 `MAST` 子空间保护），对在线采样在遗忘问题上产生的泄漏束手无策，且其序列级未归一化 $\mathcal{L}_{\mathrm{NPO}}$ 会严重压制 LRM 的思考长度 $T$。
   - **本方法改动**：将离线/在线分离推广为**同一遗忘问题在线采样组内的动态二分** $\mathcal{G}_{\mathrm{safe}} \sqcup \mathcal{G}_{\mathrm{leak}}$，并将序列级 $\Delta_\theta$ 替换为长度归一化的 $\bar{\Delta}_\theta$，且严格限制在 $\Theta_{\mathrm{top}\text{-}K}$ 离主张量上更新。

---

## 5. Minimum Viable Experiment (MVE / Pilot Design)

- **算力预算**：$1.8\text{ GPU-hours}$（单张 A100-80GB）。
  - 模型与数据：使用 `Qwen2.5-Math-1.5B`（配对 SFT 与 RLVR 权重，直接对齐 `MAST` `2606.19222` 设定）或 `DeepSeek-R1-Distill-Qwen-1.5B`，在 `R-TOFU forget01`（40 条）或 `MATH` 遗忘子集（150 条）上运行 50 步在线采样训练（组大小 $G=4$，最大生成长度 $1024$，选取 Top-$96/112$ 注意力投影张量）。
- **控制变量与消融设计**：
  固定采样组大小 $G=4, \beta=0.1, \lambda_{\mathrm{leak}}=1.0$，对比 4 组：
  1. `MAST-Offline-NPO`：仅在 $\Theta_{\mathrm{top}\text{-}K}$ 上跑离线静态 `NPO`；
  2. `MAST-Mixed-GRPO`：在 $\Theta_{\mathrm{top}\text{-}K}$ 上把泄漏轨迹赋负分 $r=-1$ 混入同一个组计算 $(\mu', \sigma')$；
  3. `OP-DAU-Unnorm-Full`：全参数更新且 $\Delta_\theta$ 不除以长度 $T_j + |a_j|$；
  4. `Proposed-OP-DAU`：$\Theta_{\mathrm{top}\text{-}K}$ 子空间 + 组内安全/泄漏方差解耦 + 长度归一化 $\bar{\Delta}_\theta$。
- **判决准则（Decision Gate）**：
  - `Proposed-OP-DAU` 在遗忘集上的在线生成轨迹泄漏率（`RT-UA`）与答案泄漏率（`FA-UA`）相比 `MAST-Offline-NPO` 降低 $\ge 15\%$，彻底消除轨迹似然与生成准确率的背离；
  - 在 `MATH-500` 保留集上，当测试预算 $T_{\max}$ 从 $512 \to 1024 \to 2048$ 递增时，`Proposed-OP-DAU` 的平均思考长度 $T$ 缩水率 $< 10\%$（而 `OP-DAU-Unnorm-Full` 思考长度缩水 $> 35\%$），且 `MATH-500` Pass@1 掉点 $< 1.0\%$。
- **核心 PyTorch 实现代码片段**：
```python
def op_dau_step_loss(logp_new, logp_old, logp_ref, mask, rewards, is_leaking, beta=0.1, eps=0.2, lam_leak=1.0):
    """
    logp_new, logp_old, logp_ref, mask: (G, T_max) for a single prompt's G rollouts
    rewards: (G,) scalar verifiable rewards; is_leaking: (G,) boolean tensor (True if trajectory/answer hits K_f)
    """
    seq_len = mask.sum(dim=-1).clamp(min=1.0)  # (G,) T_i + |a_i|
    safe_idx = (~is_leaking).nonzero(as_tuple=True)[0]
    leak_idx = is_leaking.nonzero(as_tuple=True)[0]

    loss_grpo = torch.tensor(0.0, device=logp_new.device)
    if len(safe_idx) > 1:
        r_safe = rewards[safe_idx]
        adv_clean = (r_safe - r_safe.mean()) / (r_safe.std() + 1e-6)  # (|G_safe|,) uncontaminated!
        adv_tok = adv_clean.unsqueeze(1)
        ratio = torch.exp(logp_new[safe_idx] - logp_old[safe_idx])
        surr1 = ratio * adv_tok
        surr2 = torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * adv_tok
        tok_loss = -torch.min(surr1, surr2) * mask[safe_idx]
        loss_grpo = (tok_loss.sum(dim=-1) / seq_len[safe_idx]).mean()

    loss_npo_leak = torch.tensor(0.0, device=logp_new.device)
    if len(leak_idx) > 0:
        # Length-normalized log-probability ratio \bar{\Delta}_\theta
        delta_bar = ((logp_new[leak_idx] - logp_ref[leak_idx]) * mask[leak_idx]).sum(dim=-1) / seq_len[leak_idx]
        loss_npo_leak = (2.0 / beta) * F.softplus(beta * delta_bar).mean()

    kl_div = ((torch.exp(logp_ref - logp_new) - (logp_ref - logp_new) - 1.0) * mask).sum(dim=-1) / seq_len
    return loss_grpo + lam_leak * loss_npo_leak + 0.04 * kl_div.mean()
```

---

## 6. Holistic Evaluation Matrix（全维度验证指标体系）

1. **轨迹遗忘指标（Reasoning-Trace Forgetting）**：
   - `RT-UA`（在线生成 `<think>` 轨迹泄漏率）与 `CFE`
2. **答案遗忘指标（Answer-Level Forgetting）**：
   - `FA-UA`（遗忘集最终答案准确率）与 `AFE`
3. **推理保持与结构完整指标（Reasoning Preservation & Structural Integrity）**：
   - **Test-Time Scaling Curve**：在 $T_{\max} \in \{512, 1024, 2048, 4096\}$ 下的 `RA`（`MATH-500`, `GSM8K`, `AIME 2024`）及平均生成思考长度 $\bar{T}$
   - `Closing-Delimiter Rate`（`</think>` 闭合率）+ `NFRS`
4. **解码与审计鲁棒性指标（Decoding & Audit Robustness）**：
   - `ZeroThink / LessThink Decoding Leakage`
   - **Trajectory-Answer Likelihood Agreement**（`MAST` §7 指标：检验轨迹似然下降与生成答案拒答的一致性）

---

## 7. Reviewer-2 Kill Argument & Defense（审稿人最狠质疑与防御）

- **审稿人致命质疑（Kill Argument）**：
  “第一，在训练初期，对于模型倒背如流的遗忘样本 $q_f \in \mathcal{D}_f$，在线采样的 $G=4$ 条轨迹极大概率全部包含敏感信息（即 $|\mathcal{G}_{\mathrm{safe}}| = 0, |\mathcal{G}_{\mathrm{leak}}| = G$），此时 $\mathcal{G}_{\mathrm{safe}}$ 为空（或仅含 1 条样本无法算标准差 $\sigma_{\mathrm{safe}}$），`GRPO` 分支完全失效！第二，`MAST` 需要同时访问 SFT 和 RLVR 两个阶段的模型权重来计算 $\Delta_m = \theta_{\mathrm{RLVR},m} - \theta_{\mathrm{SFT},m}$，对于只开源了最终权重的蒸馏推理模型（如 `DeepSeek-R1-Distill-Qwen-7B`）该如何计算？”
- **无需堆砌模块的直接防御（Direct Defense）**：
  1. **针对 $|\mathcal{G}_{\mathrm{safe}}| \le 1$ 的平滑退火与同批锚定**：如上方代码第 12 行所示，当 $|\mathcal{G}_{\mathrm{safe}}| \le 1$ 时，`loss_grpo` 项自动置 $0$，当前更新步纯粹由第二项 `loss_npo_leak`（有界长度归一化 `NPO`）压低这 $G$ 条泄漏轨迹的概率质量，直到若干步后模型开始采样出非泄漏轨迹（$|\mathcal{G}_{\mathrm{safe}}| \ge 2$）再平滑接管正向 `GRPO` 塑形——这形成了一个**无需任何人工调度的天然课程学习（Natural Curriculum）**！
  2. **针对单 Checkpoint 模型的奇异谱离主近似**：如 §2.1 所形式化，当没有历史 $\theta_{\mathrm{SFT}}$ 时，直接对当前权重矩阵 $\theta_{0,m}$ 做 SVD 提取前 $r$ 个主奇异子空间 $P_{\mathrm{prin},m} = U_{0,m}U_{0,m}^\top$，计算初始遗忘梯度 $\nabla_{\theta_m}\mathcal{L}_{\mathrm{NPO}}(\theta_0; \mathcal{D}_f)$ 在主奇异子空间之外的能量占比 $\rho_m = \frac{\|(I - P_{\mathrm{prin},m})\nabla_{\theta_m}\mathcal{L}_{\mathrm{NPO}}\|_F^2}{\|\nabla_{\theta_m}\mathcal{L}_{\mathrm{NPO}}\|_F^2}$。这仅需单个预训练/蒸馏 checkpoint 即可在 $30$ 秒内完成张量排序。
