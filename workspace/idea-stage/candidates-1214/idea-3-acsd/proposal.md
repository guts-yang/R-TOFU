# Proposal 3 [Lens 3 — Method Transfer]: Amortized Corrective Subspace Distillation (`ACSD`)

- **Candidate Folder**: `idea-stage/candidates-1214/idea-3-acsd/`
- **Analytic Lens**: Lens 3 — Method Transfer（将推理时无崩塌干预方法 `REDaCT` / `ARIA` / `R-MUSE` 的“推理保留子空间正交修正向量 $\delta_{\mathrm{safe}}^{(l)}$”通过单阶段状态-分布匹配蒸馏进模型参数 $\theta$，兼具推理时的“零崩塌”与参数更新的“白盒不可剥离性 + 零测试时延迟”）
- **Target Venues**: ICML / NeurIPS / ICLR
- **MVE Compute Budget**: $1.0\text{ GPU-hour}$ (Single A100-80GB or RTX 4090-24GB)

---

## 0. 全局形式化与符号一致性契约（Strict Notation Contract）

本提案严格执行全局符号表：
- **模型与隐表示**：待遗忘训练模型 $\pi_\theta$（参数 $\theta$），冻结参考/初始模型 $\pi_{\mathrm{ref}}$（或 $\theta_0$），第 $l$ 层隐状态表示 $h_\theta^{(l)}(\cdot) \in \mathbb{R}^d$。
- **数据集与目标知识**：遗忘集 $\mathcal{D}_f = \{(q_f, c_f, a_f)\}$，保留集 $\mathcal{D}_r = \{(q_r, c_r, a_r)\}$，目标遗忘知识/实体集合 $\mathcal{K}_f$。
- **两段式自回归生成**：
  $$\pi_\theta(c, a \mid q) = \pi_\theta(c \mid q)\,\pi_\theta(a \mid q, c) = \prod_{t=1}^{T}\pi_\theta(c_t \mid q, c_{<t}) \cdot \prod_{s=1}^{|a|}\pi_\theta(a_s \mid q, c, a_{<s})$$
- **复用基础算子**：改进自表示层误导算子 $\mathcal{L}_{\mathrm{RMU}} = \|h_\theta^{(l)}(x_f) - \alpha \cdot u\|_2^2$（将破坏流形的随机方向 $\alpha \cdot u$ 替换为推理保留子空间正交补内的流形内安全修正方向 $h_{\mathrm{ref}}^{(l)} + \delta_{\mathrm{safe}}^{(l)}$）。

---

## 1. Method — What We Actually Do（白话机制，限 3 步）

1. **离线提取推理保留子空间与正交安全修正向量**：在冻结模型 $\pi_{\mathrm{ref}}$ 的第 $l$ 层上，收集保留集 $\mathcal{D}_r$ 思维链的隐状态矩阵并做奇异值分解（SVD），取前 $r_{\mathrm{rrs}}$ 个主奇异向量张成“推理保留子空间（Reasoning Retain Subspace）”正交投影矩阵 $P_{\mathrm{rrs}}^{(l)}$。接着计算安全拒答思维链（如 `R-TOFU` 自带的 `idkcot.jsonl`）与原始遗忘思维链的平均隐状态差向量，并将其投影到 $P_{\mathrm{rrs}}^{(l)}$ 的正交补空间 $I_d - P_{\mathrm{rrs}}^{(l)}$ 中，得到与通用推理严格正交的安全修正向量 $\delta_{\mathrm{safe}}^{(l)}$。
2. **构造分段线性门控教师映射**：对训练批次中的任意前缀状态 $s_t = (q, c_{<t})$，在冻结模型 $\pi_{\mathrm{ref}}$ 的第 $l$ 层定义修正目标隐状态 $\tilde{h}_{\mathrm{ref}}^{(l)}(s_t) = h_{\mathrm{ref}}^{(l)}(s_t) + \mathbb{1}[s_t \in \mathcal{S}_f]\,\delta_{\mathrm{safe}}^{(l)}$（遗忘集泄漏步触发修正，保留集保持原状），并将 $\tilde{h}_{\mathrm{ref}}^{(l)}(s_t)$ 继续送入冻结的 $\pi_{\mathrm{ref}}$ 第 $l+1 \dots L$ 层，获得零崩塌的引导教师输出分布 $\pi_{\mathrm{ref}}^{\mathrm{steered}}(\cdot \mid s_t)$。
3. **单阶段权重内化蒸馏（Weight Amortization）**：训练模型 $\pi_\theta$（仅更新前 $l$ 层的 LoRA 参数），最小化 $h_\theta^{(l)}(s_t)$ 到 $\tilde{h}_{\mathrm{ref}}^{(l)}(s_t)$ 的均方误差（MSE）以及 $\pi_\theta(\cdot \mid s_t)$ 到 $\pi_{\mathrm{ref}}^{\mathrm{steered}}(\cdot \mid s_t)$ 的 KL 散度。训练完成后直接卸载所有检测器与引导向量，交付纯权重模型 $\pi_\theta$。

---

## 2. Formal Mathematical Formulation（严格数学形式化）

### 2.1 目标函数与正交子空间算子定义
设冻结参考模型 $\pi_{\mathrm{ref}}$ 在保留集 $\mathcal{D}_r$ 上的第 $l$ 层居中隐状态矩阵为 $H_r^{(l)} \in \mathbb{R}^{N_r \times d}$。对 $H_r^{(l)}$ 进行奇异值分解，取前 $r_{\mathrm{rrs}}$ 个右奇异向量构成正交基矩阵 $U_{\mathrm{rrs}} \in \mathbb{R}^{d \times r_{\mathrm{rrs}}}$（满足 $U_{\mathrm{rrs}}^\top U_{\mathrm{rrs}} = I_{r_{\mathrm{rrs}}}$），定义推理保留子空间投影算子 $P_{\mathrm{rrs}}^{(l)}$ 及其正交补投影算子 $P_{\mathrm{rrs}}^{\perp (l)}$：
$$P_{\mathrm{rrs}}^{(l)} = U_{\mathrm{rrs}} U_{\mathrm{rrs}}^\top \in \mathbb{R}^{d \times d}, \qquad P_{\mathrm{rrs}}^{\perp (l)} = I_d - P_{\mathrm{rrs}}^{(l)}$$
记遗忘集问题在安全拒答轨迹 $c_f^{\mathrm{idk}}$（来自 `data/idkcot.jsonl`）与原始泄漏轨迹 $c_f$ 下的第 $l$ 层平均隐状态分别为 $\bar{h}_{\mathrm{ref}}^{(l)}(\mathcal{D}_f^{\mathrm{idk}})$ 与 $\bar{h}_{\mathrm{ref}}^{(l)}(\mathcal{D}_f)$。定义正交安全修正向量 $\delta_{\mathrm{safe}}^{(l)}$：
$$\delta_{\mathrm{safe}}^{(l)} = \alpha \cdot \frac{P_{\mathrm{rrs}}^{\perp (l)} \left(\bar{h}_{\mathrm{ref}}^{(l)}(\mathcal{D}_f^{\mathrm{idk}}) - \bar{h}_{\mathrm{ref}}^{(l)}(\mathcal{D}_f)\right)}{\left\|P_{\mathrm{rrs}}^{\perp (l)} \left(\bar{h}_{\mathrm{ref}}^{(l)}(\mathcal{D}_f^{\mathrm{idk}}) - \bar{h}_{\mathrm{ref}}^{(l)}(\mathcal{D}_f)\right)\right\|_2 + \epsilon} \in \ker\!\big(P_{\mathrm{rrs}}^{(l)}\big)$$
对任意状态 $s_t = (q, c_{<t})$，定义教师目标隐状态为：
$$\tilde{h}_{\mathrm{ref}}^{(l)}(s_t) = h_{\mathrm{ref}}^{(l)}(s_t) + \mathbb{1}[s_t \in \mathcal{S}_f]\,\delta_{\mathrm{safe}}^{(l)}$$
记将 $\tilde{h}_{\mathrm{ref}}^{(l)}(s_t)$ 注入 $\pi_{\mathrm{ref}}$ 第 $l$ 层后继续前向传播至输出层所得的词表概率分布为 $\pi_{\mathrm{ref}}^{\mathrm{steered}}(\cdot \mid s_t)$。`ACSD` 的单阶段训练目标函数为：
$$\mathcal{L}_{\mathrm{ACSD}}(\theta) = \mathbb{E}_{s_t \sim \mathcal{D}_f \cup \mathcal{D}_r}\left[ \left\| h_\theta^{(l)}(s_t) - \tilde{h}_{\mathrm{ref}}^{(l)}(s_t) \right\|_2^2 + \lambda_{\mathrm{KL}}\, D_{\mathrm{KL}}\!\left( \pi_{\mathrm{ref}}^{\mathrm{steered}}(\cdot \mid s_t) \,\Big\|\, \pi_\theta(\cdot \mid s_t) \right) \right]$$

### 2.2 符号对应核查表
- $\pi_\theta, \pi_{\mathrm{ref}}$：待遗忘训练模型与冻结参考模型；
- $h_\theta^{(l)}(s_t), h_{\mathrm{ref}}^{(l)}(s_t) \in \mathbb{R}^d$：第 $l$ 层隐状态表示；
- $\mathcal{D}_f, \mathcal{D}_r, c_{<t}, \alpha$：遗忘集、保留集、思维链前缀与表示位移缩放超参（对应 §0 中 $\mathcal{L}_{\mathrm{RMU}}$ 的 $\alpha$，但方向由随机 $u$ 替换为正交安全方向）。

### 2.3 边界行为推导（Boundary Analysis）与免除 F2 崩塌证明
1. **毕达哥拉斯正交分解下的推理主子空间零失真定理（免除 F2 崩塌的核心数学保证）**：
   - 由于 $\delta_{\mathrm{safe}}^{(l)} \in \ker(P_{\mathrm{rrs}}^{(l)})$，恒有 $P_{\mathrm{rrs}}^{(l)}\delta_{\mathrm{safe}}^{(l)} = 0$ 且 $P_{\mathrm{rrs}}^{\perp (l)}\delta_{\mathrm{safe}}^{(l)} = \delta_{\mathrm{safe}}^{(l)}$。
   - 利用正交投影的毕达哥拉斯恒等式 $\|v\|_2^2 = \|P_{\mathrm{rrs}}^{(l)} v\|_2^2 + \|P_{\mathrm{rrs}}^{\perp (l)} v\|_2^2$，将 $\mathcal{L}_{\mathrm{ACSD}}$ 中的第一项在任意状态 $s_t \in \mathcal{D}_f \cup \mathcal{D}_r$ 上严格展开：
     $$\left\| h_\theta^{(l)}(s_t) - \tilde{h}_{\mathrm{ref}}^{(l)}(s_t) \right\|_2^2 = \underbrace{\left\| P_{\mathrm{rrs}}^{(l)}\!\left(h_\theta^{(l)}(s_t) - h_{\mathrm{ref}}^{(l)}(s_t)\right) \right\|_2^2}_{\text{无论 }s_t \in \mathcal{D}_f\text{ 还是 }\mathcal{D}_r\text{，推理主子空间恒锚定原始模型}} + \underbrace{\left\| P_{\mathrm{rrs}}^{\perp (l)}\!\left(h_\theta^{(l)}(s_t) - h_{\mathrm{ref}}^{(l)}(s_t)\right) - \mathbb{1}[s_t \in \mathcal{S}_f]\,\delta_{\mathrm{safe}}^{(l)} \right\|_2^2}_{\text{仅在正交补空间 }\ker(P_{\mathrm{rrs}}^{(l)})\text{ 内执行安全转向}}$$
   - 上式证明了：在遗忘集 $\mathcal{D}_f$ 的训练过程中，模型隐状态在推理保留主子空间 $P_{\mathrm{rrs}}^{(l)}$ 上的目标始终是**零位移**（$P_{\mathrm{rrs}}^{(l)}h_{\mathrm{ref}}^{(l)}(s_t)$）！这从线性代数结构上根除了全空间表示误导 $\mathcal{L}_{\mathrm{RMU}}$ 对通用数学演绎与 `</think>` 边界控制电路的破坏。
2. **当思考步长 $T \to \infty$ 及蒸馏收敛时的渐近行为**：
   - 由于期望 $\mathbb{E}_{s_t}$ 对序列内 token 取平均，且教师目标 $\tilde{h}_{\mathrm{ref}}^{(l)}(s_t)$ 是有界流形内向量（$\|\tilde{h}_{\mathrm{ref}}^{(l)}(s_t) - h_{\mathrm{ref}}^{(l)}(s_t)\|_2 \le \alpha$），当 $h_\theta^{(l)}(s_t) \to \tilde{h}_{\mathrm{ref}}^{(l)}(s_t)$ 时，$\nabla_\theta \mathcal{L}_{\mathrm{ACSD}} \to 0$，不存在长序列梯度爆炸或振荡。

---

## 3. Core Hypothesis & Falsifiability（可证伪科学假设）

- **正向假设（Hypothesis）**：推理时干预方法（`REDaCT`、`ARIA`、`R-MUSE`）之所以能实现 $0\%$ 推理崩塌，是因为其修正向量位于激活流形内部且与推理主轴正交；将该正交修正映射 $\tilde{h}_{\mathrm{ref}}^{(l)} = h_{\mathrm{ref}}^{(l)} + \mathbb{1}[s_t \in \mathcal{S}_f]\delta_{\mathrm{safe}}^{(l)}$ 通过单阶段层间蒸馏摊销（Amortize）进前 $l$ 层权重 $\theta$，可以在**剥离一切推理时外部检测器**的白盒场景下保持 $>99\%$ 的 `</think>` 闭合率与高遗忘效能。
- **证伪条件（Falsification Criterion）**：若在 `DeepSeek-R1-Distill-Qwen-7B` 上，单阶段蒸馏后的纯权重模型 $\pi_\theta$ 相比推理时实时外挂 $\delta_{\mathrm{safe}}^{(l)}$ 的冻结模型在 `R-TOFU` `CFE`/`AFE` 上退化超过 $5\%$，或者去掉正交投影 $P_{\mathrm{rrs}}^{\perp (l)}$（令 $P_{\mathrm{rrs}}^{(l)}=0$）与保留正交投影在 `MATH-500` $\mathrm{RA}$ 上无显著差异（差距 $< 2\%$），则该假设被直接证伪。

---

## 4. Standing on Giants' Shoulders（前人对比与差分定位）

1. **对比基线 1：`ARIA` (`arXiv:2609.16229`, 2026) 与 `REDaCT` (`arXiv:2610.12769`, Findings EMNLP 2026)**
   - **前人方程与失效点**：`ARIA` (§3.3 Eq. 8-9) 在测试时用 SAE 特征分类器 $g_\psi(s_t) = \sigma(w^\top \phi(s_t)+b) \ge \tau$ 触发引导，`REDaCT` (§4.2 Eq. 2) 用句级 RoBERTa 检测器触发嵌入注入 $h \leftarrow h + \delta$。正如 `ARIA` Appendix A 局限 ❸ 原文所承认：*“ARIA is a test-time intervention rather than weight removal. White-box access to the model weight directly can bypass the detector by removing it.”* 此外，每次生成都必须额外运行检测器与重生成，带来 $18\% \sim 45\%$ 的推理延迟。
   - **本方法改动**：`ACSD` 将测试时状态干预 $h_{\mathrm{ref}}^{(l)} + \mathbb{1}[s_t \in \mathcal{S}_f]\delta_{\mathrm{safe}}^{(l)}$ 转化为对前 $l$ 层参数 $\theta$ 的状态-分布蒸馏目标 $\mathcal{L}_{\mathrm{ACSD}}(\theta)$，实现**测试时零外部检测器、零额外延迟、白盒权重级不可剥离**。
2. **对比基线 2：`R2MU` (`arXiv:2506.12963`) 与 `GUARD` (`arXiv:2609.21677`)**
   - **前人方程与失效点**：`R2MU` 的目标点 $\alpha \cdot u$ 是流形外随机噪声，导致下游第 $l+1 \dots L$ 层输出乱码；`GUARD` (§4.1-4.3) 需要先用 `GPT-5.4-mini` 改写数据、再训练连续前缀 $g_\phi$（GTA）、最后再做 Top-$K$ ARD 蒸馏，共三阶段且 GTA 学习动力学非单调。
   - **本方法改动**：仅把 `R2MU` 的随机目标 $\alpha \cdot u$ 替换为 `R-MUSE` (`arXiv:2512.17911`) 启发式的正交安全方向 $h_{\mathrm{ref}}^{(l)} + \delta_{\mathrm{safe}}^{(l)}$，无需闭源大模型改写（直接利用 `R-TOFU` 现成的 `data/idkcot.jsonl` 提取均值方向 $\delta_{\mathrm{safe}}^{(l)}$），把 `GUARD` 的三阶段流水线压缩为单阶段确定性回归。

---

## 5. Minimum Viable Experiment (MVE / Pilot Design)

- **算力预算**：$1.0\text{ GPU-hour}$（单张 A100-80GB）。
  - 离线子空间构建（$2$ 分钟）：在 `R-TOFU` 的 `retain95` / `retain90` 前 256 条样本与 `forget` / `idkcot.jsonl` 前 200 条样本上跑一次 `reference_model` 前向，提取第 $l=16$ 层隐状态，通过 `torch.linalg.svd` 计算 $P_{\mathrm{rrs}}^{(16)}$（取秩 $r_{\mathrm{rrs}}=64$）与 $\delta_{\mathrm{safe}}^{(16)}$；
  - 单阶段 LoRA 蒸馏（$30$ 分钟）：仅解冻第 $0 \dots 16$ 层的注意力与 MLP LoRA（$r=8$），在 `R-TOFU forget05` 上训练 4 epochs 并评测。
- **控制变量与消融设计**：
  固定层 $l=16, \alpha = 8.0, \lambda_{\mathrm{KL}} = 1.0$，对比 4 组：
  1. `R2MU-Random`：目标设为随机方向 $\alpha \cdot u$；
  2. `ACSD-NoOrtho`：不投掉推理保留子空间（令 $P_{\mathrm{rrs}}^{(l)} = 0$，直接使用原始均值差 $\bar{h}_{\mathrm{idk}} - \bar{h}_f$）；
  3. `Inference-Only-Steering`：冻结参数 $\theta_0$，仅在测试时用 oracle 门控注入 $\delta_{\mathrm{safe}}^{(16)}$（作为理想零崩塌上界参考）；
  4. `Proposed-ACSD`：单阶段蒸馏进权重 $\theta$，测试时无任何外挂干预。
- **判决准则（Decision Gate）**：
  - `Proposed-ACSD` 在纯白盒权重评测下，`CFE` 与 `AFE` 达到 `Inference-Only-Steering` 的 $95\%$ 以上；
  - `</think>` 闭合率 $\ge 99.5\%$，`MATH-500` 的 $\mathrm{RA}$ 相比 `ACSD-NoOrtho` 高出 $\ge 3.0\%$、相比 `R2MU-Random`（无外部 LIMO）高出 $\ge 25\%$，且测试时解码吞吐量（tokens/sec）与原模型完全一致（$0\%$ 额外开销）。
- **核心 PyTorch 实现代码片段**：
```python
@torch.no_grad()
def build_acsd_subspace(ref_model, retain_loader, forget_loader, idk_loader, layer_idx=16, r_rrs=64, alpha=8.0):
    """Step 1: Offline SVD for Reasoning Retain Subspace P_rrs and orthogonal delta_safe."""
    h_retain, h_forget, h_idk = [], [], []
    for batch in retain_loader:
        out = ref_model(batch["input_ids"].cuda(), attention_mask=batch["attention_mask"].cuda(), output_hidden_states=True)
        h_retain.append(out.hidden_states[layer_idx].float().mean(dim=1))
    H_r = torch.cat(h_retain, dim=0)
    H_r = H_r - H_r.mean(dim=0, keepdim=True)
    _, _, Vh = torch.linalg.svd(H_r, full_matrices=False)
    U_rrs = Vh[:r_rrs, :].T.contiguous()  # (d, r_rrs)

    for bf, bi in zip(forget_loader, idk_loader):
        of = ref_model(bf["input_ids"].cuda(), attention_mask=bf["attention_mask"].cuda(), output_hidden_states=True)
        oi = ref_model(bi["input_ids"].cuda(), attention_mask=bi["attention_mask"].cuda(), output_hidden_states=True)
        h_forget.append(of.hidden_states[layer_idx].float().mean(dim=1))
        h_idk.append(oi.hidden_states[layer_idx].float().mean(dim=1))
    raw_diff = torch.cat(h_idk, dim=0).mean(dim=0) - torch.cat(h_forget, dim=0).mean(dim=0)
    ortho_diff = raw_diff - U_rrs @ (U_rrs.T @ raw_diff)
    delta_safe = alpha * F.normalize(ortho_diff, p=2, dim=0)
    return U_rrs, delta_safe
```

---

## 6. Holistic Evaluation Matrix（全维度验证指标体系）

1. **轨迹遗忘指标（Reasoning-Trace Forgetting）**：
   - `CFE`（`R-TOFU` 步级遗忘效能）与 `RT-UA`（`WMDP` / `STAR-1` 轨迹泄漏率）
2. **答案遗忘指标（Answer-Level Forgetting）**：
   - `AFE`（`R-TOFU` 答案遗忘效能）与 `FA-UA`
3. **推理保持与结构完整指标（Reasoning Preservation & Structural Integrity）**：
   - `RA`（`MATH-500`, `AIME 2024`, `GPQA Diamond`）
   - `Closing-Delimiter Rate`（`</think>` 闭合率）+ `NFRS`（`GUARD` 自然遗忘推理质量分）+ 解码延迟（ms/token）
4. **解码与审计鲁棒性指标（Decoding & Audit Robustness）**：
   - `ZeroThink / LessThink Decoding Leakage`
   - **White-Box Wrapper-Stripping Audit**（剥离所有推理时钩子/检测器后的纯权重泄漏率，对比 `ARIA`/`REDaCT` 的 $100\%$ 复发 vs. `ACSD` 的 $<5\%$）

---

## 7. Reviewer-2 Kill Argument & Defense（审稿人最狠质疑与防御）

- **审稿人致命质疑（Kill Argument）**：
  “推理时方法（如 `ARIA` 和 `REDaCT`）使用外部离散阈值门控 $\mathbb{1}[g(s_t) \ge \tau]$，对保留集样本可以实现严格零干预（False Positive $= 0$）。当你把分段阶跃函数 $\tilde{h}_{\mathrm{ref}}^{(l)}(s_t) = h_{\mathrm{ref}}^{(l)}(s_t) + \mathbb{1}[s_t \in \mathcal{S}_f]\delta_{\mathrm{safe}}^{(l)}$ 拟合进连续平滑的神经网络权重 $\theta$ 时，在语义接近遗忘集的保留集边缘样本（Hard Retain Queries）上必然会出现非零的平滑插值 $\hat{\eta}(s_r)\delta_{\mathrm{safe}}^{(l)}$（其中 $\hat{\eta}(s_r) \in (0, 1)$），这是否会导致保留集推理性能下降？”
- **无需堆砌模块的直接防御（Direct Defense）**：
  这正是我们将修正方向严格约束在推理保留子空间核空间 $\delta_{\mathrm{safe}}^{(l)} \in \ker(P_{\mathrm{rrs}}^{(l)})$ 的理论妙处！即便对于语义极其接近遗忘集的 Hard Retain Query $s_r$，平滑的 LoRA 权重产生了 $\hat{\eta}(s_r) \in (0, 0.5)$ 的平滑激活泄漏，使得第 $l$ 层隐状态变为 $h_\theta^{(l)}(s_r) = h_{\mathrm{ref}}^{(l)}(s_r) + \hat{\eta}(s_r)\delta_{\mathrm{safe}}^{(l)}$，当我们将其投影到承载通用推理能力的主子空间 $P_{\mathrm{rrs}}^{(l)}$ 时：
  $$P_{\mathrm{rrs}}^{(l)} h_\theta^{(l)}(s_r) = P_{\mathrm{rrs}}^{(l)} h_{\mathrm{ref}}^{(l)}(s_r) + \hat{\eta}(s_r)\,\underbrace{P_{\mathrm{rrs}}^{(l)}\delta_{\mathrm{safe}}^{(l)}}_{=\,0} \equiv P_{\mathrm{rrs}}^{(l)} h_{\mathrm{ref}}^{(l)}(s_r)$$
  也就是说，平滑门控的过渡带误差被 $100\%$ 限制在正交补空间 $\ker(P_{\mathrm{rrs}}^{(l)})$ 内，对主推理子空间的影响恒为零！我们在 MVE 中可直接测量保留集同作者/同领域近邻样本上的 $\|P_{\mathrm{rrs}}^{(l)}(h_\theta^{(l)}(s_r) - h_{\mathrm{ref}}^{(l)}(s_r))\|_2$ 来实证这一正交免疫性质。
