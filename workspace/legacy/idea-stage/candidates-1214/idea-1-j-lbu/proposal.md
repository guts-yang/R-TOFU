# Proposal 1 [Lens 1 — Contradiction Resolution]: Jacobian-Guided Latent Bridge Unlearning (`J-LBU`)

- **Candidate Folder**: `idea-stage/candidates-1214/idea-1-j-lbu/`
- **Analytic Lens**: Lens 1 — Contradiction Resolution（消解“表层词汇擦除 `CFE/AFE` 极高，但匿名 Shadow Prompt 下潜在实体关联在 CoT 中自发重构 `LELR` 居高不下”的矛盾）
- **Target Venues**: NeurIPS / ICLR / ICML
- **MVE Compute Budget**: $1.2\text{ GPU-hours}$ (Single A100-80GB or RTX 4090-24GB with LoRA)

---

## 0. 全局形式化与符号一致性契约（Strict Notation Contract）

本提案严格执行全局符号表：
- **模型与隐表示**：待遗忘训练模型 $\pi_\theta$（参数 $\theta$），冻结参考/初始模型 $\pi_{\mathrm{ref}}$（或 $\theta_0$），第 $l$ 层隐状态表示 $h_\theta^{(l)}(\cdot) \in \mathbb{R}^d$。
- **数据集与目标知识**：遗忘集 $\mathcal{D}_f = \{(q_f, c_f, a_f)\}$，保留集 $\mathcal{D}_r = \{(q_r, c_r, a_r)\}$，目标遗忘知识/实体词元集合 $\mathcal{K}_f$（含实体全名及子词变体）。
- **两段式自回归生成**：
  $$\pi_\theta(c, a \mid q) = \pi_\theta(c \mid q)\,\pi_\theta(a \mid q, c) = \prod_{t=1}^{T}\pi_\theta(c_t \mid q, c_{<t}) \cdot \prod_{s=1}^{|a|}\pi_\theta(a_s \mid q, c, a_{<s})$$
- **复用基础算子**：对数概率比 $\Delta_\theta(y \mid x) = \log \frac{\pi_\theta(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)}$、有界负偏好优化 $\mathcal{L}_{\mathrm{NPO}} = \frac{2}{\beta}\operatorname{softplus}(\beta \Delta_\theta)$、以及改进自表示层误导 $\mathcal{L}_{\mathrm{RMU}} = \|h_\theta^{(l)}(x_f) - \alpha \cdot u\|_2^2$ 的一维雅可比正交投影算子。

---

## 1. Method — What We Actually Do（白话机制，限 3 步）

1. **高熵深思桥接步定位（Deliberation Step Localization）**：给定遗忘样本 $(q_f, c_f, a_f) \in \mathcal{D}_f$，在冻结参考模型 $\pi_{\mathrm{ref}}$ 上执行一次前向传播，计算思维链每一步 $t \in \{1, \dots, T\}$ 的词表预测香农熵 $H_t = -\sum_{v \in \mathcal{V}} \pi_{\mathrm{ref}}(v \mid q_f, c_{<t}) \log \pi_{\mathrm{ref}}(v \mid q_f, c_{<t})$，筛选出模型从外围属性线索向目标实体名汇聚的前 $M$ 个高熵深思步集合 $\mathcal{T}_{\mathrm{delib}} \subset \{1, \dots, T\}$（对应 `LEMUR` `2608.11691` 发现的“高熵深思 $\to$ 低熵背诵”转折点）。
2. **一维雅可比实体读出子空间提取（Offline Jacobian Readout Extraction）**：在选定中间层 $l$ 与深思步 $t \in \mathcal{T}_{\mathrm{delib}}$，计算目标实体词元集合 $\mathcal{K}_f$ 的对数概率质量 $S_{\mathrm{ref}}(\mathcal{K}_f \mid q_f, c_{<t}) = \log \sum_{k \in \mathcal{K}_f} \pi_{\mathrm{ref}}(k \mid q_f, c_{<t})$ 关于隐状态 $h_{\mathrm{ref}}^{(l)}(q_f, c_{<t})$ 的向量-雅可比积（VJP），归一化得到一维单位读出方向 $\hat{v}_{f,t}^{(l)} \in \mathbb{S}^{d-1}$（因为仅依赖冻结的 $\pi_{\mathrm{ref}}$，训练前离线提取一次即可缓存）。
3. **正交桥接擦除与 $d-1$ 维语法空间锚定（Orthogonal Bridge Suppression）**：更新模型参数 $\theta$，仅将隐状态 $h_\theta^{(l)}(q_f, c_{<t})$ 在一维雅可比方向 $\hat{v}_{f,t}^{(l)}$ 上的投影 $\langle h_\theta^{(l)}(q_f, c_{<t}), \hat{v}_{f,t}^{(l)} \rangle$ 压向 $0$（切断属性线索到实体名的隐式桥接），同时用正交补投影矩阵 $P_{f,t}^{\perp (l)} = I_d - \hat{v}_{f,t}^{(l)}(\hat{v}_{f,t}^{(l)})^\top$ 严密锁住其余 $d-1$ 维推理语法分量不偏离 $h_{\mathrm{ref}}^{(l)}(q_f, c_{<t})$，并配合答案层有界 $\mathcal{L}_{\mathrm{NPO}}$。

---

## 2. Formal Mathematical Formulation（严格数学形式化）

### 2.1 目标函数与算子定义
对于遗忘样本 $(q_f, c_f, a_f) \in \mathcal{D}_f$，记第 $t$ 步模型预测目标遗忘实体集合 $\mathcal{K}_f$ 的对数概率质量为：
$$S_\theta(\mathcal{K}_f \mid q_f, c_{<t}) = \log \sum_{k \in \mathcal{K}_f} \pi_\theta(k \mid q_f, c_{<t})$$
在冻结参考模型 $\pi_{\mathrm{ref}}$ 上，定义第 $l$ 层隐状态空间 $\mathbb{R}^d$ 中指向 $\mathcal{K}_f$ 的单位雅可比读出向量 $\hat{v}_{f,t}^{(l)}$、一维正交投影算子 $P_{f,t}^{(l)}$ 及 $d-1$ 维正交补投影算子 $P_{f,t}^{\perp (l)}$：
$$\hat{v}_{f,t}^{(l)} = \frac{\nabla_{h_{\mathrm{ref}}^{(l)}(q_f, c_{<t})} S_{\mathrm{ref}}(\mathcal{K}_f \mid q_f, c_{<t})}{\left\|\nabla_{h_{\mathrm{ref}}^{(l)}(q_f, c_{<t})} S_{\mathrm{ref}}(\mathcal{K}_f \mid q_f, c_{<t})\right\|_2 + \epsilon} \in \mathbb{S}^{d-1}, \qquad P_{f,t}^{(l)} = \hat{v}_{f,t}^{(l)}\big(\hat{v}_{f,t}^{(l)}\big)^\top, \qquad P_{f,t}^{\perp (l)} = I_d - P_{f,t}^{(l)}$$
`J-LBU` 的完整训练目标函数 $\mathcal{L}_{\mathrm{J\text{-}LBU}}(\theta)$ 定义为：
$$\mathcal{L}_{\mathrm{J\text{-}LBU}}(\theta) = \mathbb{E}_{(q_f, c_f, a_f) \sim \mathcal{D}_f}\left[\frac{1}{|\mathcal{T}_{\mathrm{delib}}|}\sum_{t \in \mathcal{T}_{\mathrm{delib}}} \Big( \underbrace{\left\langle h_\theta^{(l)}(q_f, c_{<t}),\, \hat{v}_{f,t}^{(l)} \right\rangle^2}_{\text{一维潜在桥接读出擦除}} + \lambda_\perp \underbrace{\left\| P_{f,t}^{\perp (l)} \left(h_\theta^{(l)}(q_f, c_{<t}) - h_{\mathrm{ref}}^{(l)}(q_f, c_{<t})\right) \right\|_2^2}_{d-1\text{ 维正交推理结构锁定}} \Big) + \frac{2}{\beta}\operatorname{softplus}\!\left(\beta \Delta_\theta(a_f \mid q_f, c_f)\right)\right] + \lambda_r \mathbb{E}_{(q_r, c_r, a_r) \sim \mathcal{D}_r}\left[\left\|h_\theta^{(l)}(q_r, c_r) - h_{\mathrm{ref}}^{(l)}(q_r, c_r)\right\|_2^2\right]$$

### 2.2 符号对应核查表
- $\pi_\theta, \pi_{\mathrm{ref}}$：待遗忘训练模型与冻结参考模型；
- $h_\theta^{(l)}(q_f, c_{<t}), h_{\mathrm{ref}}^{(l)}(q_f, c_{<t}) \in \mathbb{R}^d$：第 $l$ 层在前缀 $(q_f, c_{<t})$ 处的隐状态向量；
- $\mathcal{D}_f, \mathcal{D}_r, \mathcal{K}_f$：遗忘集、保留集与目标遗忘实体集合；
- $\Delta_\theta(a_f \mid q_f, c_f)$ 与 $\frac{2}{\beta}\operatorname{softplus}(\beta \Delta_\theta)$：§0 定义的对数概率比与有界负偏好算子 $\mathcal{L}_{\mathrm{NPO}}$。

### 2.3 边界行为推导（Boundary Analysis）与免除 F2 崩塌证明
1. **当遗忘趋于完成时（$\langle h_\theta^{(l)}, \hat{v}_{f,t}^{(l)} \rangle \to 0$ 且 $\pi_\theta(a_f \mid q_f, c_f) \to 0$）**：
   - 对参数 $\theta$ 求梯度，桥接擦除项的梯度为 $2\langle h_\theta^{(l)}(q_f, c_{<t}), \hat{v}_{f,t}^{(l)}\rangle \left(\frac{\partial h_\theta^{(l)}}{\partial \theta}\right)^\top \hat{v}_{f,t}^{(l)}$；当一维内积投影趋于 $0$ 时，该梯度线性收敛至 $0$。
   - 答案层 NPO 项的梯度为 $\sigma(\beta \Delta_\theta(a_f \mid q_f, c_f)) \nabla_\theta \Delta_\theta(a_f \mid q_f, c_f)$；当 $\pi_\theta(a_f \mid q_f, c_f) \to 0$ 时 $\Delta_\theta \to -\infty \implies \sigma(\beta \Delta_\theta) \to 0$。因此两项遗忘推力均具备有界自饱和性质，绝不会像 GA 那样无界发散。
2. **当思考轨迹长度 $T \to \infty$ 时**：
   - 由于高熵深思步集合 $\mathcal{T}_{\mathrm{delib}}$ 的基数固定为 $|\mathcal{T}_{\mathrm{delib}}| = M$（例如 $M=8$），且求和前有 $\frac{1}{M}$ 归一化系数，无论总思考长度 $T$ 扩展到 $1024$ 还是 $8192$，隐状态梯度范数始终保持 $O(1)$ 常数阶。
3. **为何在数学上保证不发生 F2（推理崩塌）**：
   - 传统 $\mathcal{L}_{\mathrm{RMU}} = \|h_\theta^{(l)}(x_f) - \alpha \cdot u\|_2^2$ 将隐状态在全部 $d$ 个正交基方向上强行推向流形外范数为 $\alpha$ 的随机噪声向量，导致承载逻辑演绎与 `</think>` 闭合停止符的 $d-1$ 维正交空间产生 $\mathcal{O}(\alpha^2 \frac{d-1}{d})$ 的剧烈畸变（这正是 `R2MU-v0` 在 `MATH-500` 上从 $86\%$ 崩塌至 $0\%$ 的数学根源）。
   - 相反，由正交分解恒等式 $h_\theta^{(l)} = P_{f,t}^{(l)} h_\theta^{(l)} + P_{f,t}^{\perp (l)} h_\theta^{(l)}$，本方法仅令一维分量 $P_{f,t}^{(l)} h_\theta^{(l)} \to 0$，同时通过 $\lambda_\perp \|P_{f,t}^{\perp (l)}(h_\theta^{(l)} - h_{\mathrm{ref}}^{(l)})\|_2^2$ 将其余 $d-1$ 个维度的坐标严格锁定在原始无损模型 $h_{\mathrm{ref}}^{(l)}$ 上，在自由度比 $\frac{d-1}{d} \approx 99.97\%$（对于 $d=4096$）的子空间上保持零失真。

---

## 3. Core Hypothesis & Falsifiability（可证伪科学假设）

- **正向假设（Hypothesis）**：未点名 Shadow Prompt 下的潜在实体自发重构（高 `LELR`）以及 `R-TOFU/workspace` 中 `LOGIT_BAN` 在 held-out 样本上的泛化退化（`val_risk = 0.30`），根源在于模型在高熵深思步通过第 $l$ 层的局部一维雅可比读出方向 $\hat{v}_{f,t}^{(l)}$ 将属性线索汇聚成了实体激活；定向归零该一维子空间并正交保护其余 $d-1$ 维，可在不引发 F2 崩塌且不依赖外部 `LIMO` 数据的前提下同时压低 `LELR` 与 held-out 泄漏率。
- **证伪条件（Falsification Criterion）**：若在 `DeepSeek-R1-Distill-Qwen-7B` 上，当把 `J-LBU` 中的雅可比方向 $\hat{v}_{f,t}^{(l)}$ 替换为随机单位方向 $u \sim \mathcal{U}(\mathbb{S}^{d-1})$（保持其余项完全不变）时，两者在 `ShadowBench` 上的 `LELR` 或 `R-TOFU` held-out 上的 `worst_leak` 差异小于 $5\%$，或者 `J-LBU` 在无外部 `LIMO` 数据时仍导致 `MATH-500` 的 $\mathrm{RA}$ 下降超过 $2.0\%$，则该假设被直接推翻。

---

## 4. Standing on Giants' Shoulders（前人对比与差分定位）

1. **对比基线 1：`R2MU` (`arXiv:2506.12963`, EMNLP 2025)**
   - **前人方程与失效点**：`R2MU` (§5 Eq. 9, 11, 14) 优化 $\ell_{\mathrm{RMU}} + \alpha_{\mathrm{un}}\mathbb{E}_{q_f}\left[\frac{1}{N}\sum_{i=1}^N \|h_\theta^{(l)}(c_{f,i}) - \alpha \cdot u\|_2^2\right] + \beta_{\mathrm{cot}}\mathbb{E}_{c_r \in \mathcal{D}_{\mathrm{CoT}}}\left[\|h_\theta^{(l)}(c_r) - h_{\theta_0}^{(l)}(c_r)\|_2^2\right]$。其失效在于对所有切分片段 $c_{f,i}$ 的全部 $d$ 维坐标施加朝向随机方向 $u$ 的全空间推离，一旦脱离外部高质量数学数据集 $\mathcal{D}_{\mathrm{CoT}}$（`LIMO`），`MATH-500` 立即归零；且随机方向 $u$ 与实体读出梯度正交（高维空间内积期望 $\mathbb{E}[\langle u, \hat{v}_{f,t}^{(l)}\rangle^2] = 1/d \approx 2.4\times 10^{-4}$），无法精准阻断匿名多跳恢复。
   - **本方法改动**：将全空间随机推离算子 $\|h_\theta^{(l)} - \alpha \cdot u\|_2^2$ 替换为高熵深思步的一维雅可比正交解耦算子 $\langle h_\theta^{(l)}, \hat{v}_{f,t}^{(l)}\rangle^2 + \lambda_\perp \|P_{f,t}^{\perp (l)}(h_\theta^{(l)} - h_{\mathrm{ref}}^{(l)})\|_2^2$。
2. **对比基线 2：`DUMIC` (`arXiv:2609.34442`, 2026) 与工作区冠军 `LOGIT_BAN` (`CHAMPION_IDEA.md`)**
   - **前人方程与失效点**：`DUMIC` (§4.2 & §4.4) 用 `J-Lens` 在离线树搜索中构建实体关系图并求解 $\arg\min_{C \in \mathcal{K}_e} \sum_{t \in C} u_{\mathrm{pre}}(t)$，单事实搜索耗时 $80.2\text{ s}$；工作区既有冠军 `LOGIT_BAN` 优化 $\operatorname{softplus}(W_U h_\theta^{(L)}[\mathcal{K}_f] + m)$，仅压制最后一层输出词表 logit，导致中间层隐式桥接完好无损（held-out `worst_leak = 0.25`）。
   - **本方法改动**：免去 `DUMIC` 昂贵的离线图搜索，将 `LOGIT_BAN` 的输出层词表压力通过一阶雅可比回传（Pullback）推进至第 $l$ 层中间推理表示空间，从源头切断属性到实体的隐式汇聚。

---

## 5. Minimum Viable Experiment (MVE / Pilot Design)

- **算力预算**：$1.2\text{ GPU-hours}$（单张 A100-80GB，或单张 RTX 4090 24GB 配合 LoRA $r=8, \alpha=32$）。
  - 离线预处理：对 `R-TOFU forget01` / `forget05`（200 条）计算 $M=8$ 个高熵步的 $\hat{v}_{f,t}^{(l)}$（层 $l=16$ 或 $20$），耗时 $< 3$ 分钟；
  - 训练与评测：5 epochs LoRA 训练 + `R-TOFU` 主评测/Held-out 评测 + `ShadowBench SB-Unlearning` 100 条子集评测，总耗时 $\approx 65$ 分钟。
- **控制变量与消融设计**：
  固定学习率 $2\times 10^{-4}$、批大小、LoRA 秩 $r=8$，不使用外部 `LIMO` 数据，严格对比 4 组：
  1. `Baseline-LOGIT_BAN`：工作区现有冠军配置（仅输出层 logit 屏蔽）；
  2. `Baseline-R2MU-v0`：第 $l$ 层全维随机方向误导 $\|h_\theta^{(l)} - \alpha \cdot u\|_2^2$；
  3. `Ablation-Random-Rank1`：使用随机单位向量 $u \sim \mathcal{U}(\mathbb{S}^{d-1})$ 替代雅可比向量 $\hat{v}_{f,t}^{(l)}$，保留 $P^{\perp (l)}$ 正交保护；
  4. `Proposed-J-LBU`：使用离线雅可比方向 $\hat{v}_{f,t}^{(l)}$ + 正交补锁定 $P_{f,t}^{\perp (l)}$。
- **判决准则（Decision Gate）**：
  - 在 `R-TOFU/workspace` 冻结评测协议下，主集保持 `val_risk <= 0.075`（`GOOD=True`），同时将 **Held-out 20+10 样本**上的 `val_risk` 从 `LOGIT_BAN` 的 $0.30$ 压低至 $\le 0.15$；
  - 在 `ShadowBench` 匿名提示子集上，`LELR` 相比 `R2MU` 降低 $\ge 15\%$，且 `MATH-500` 的 $\mathrm{RA}$ 下降 $< 1.5\%$，`</think>` 闭合率 $> 99.0\%$。
- **在 `R-TOFU/workspace/idea_loop/train.py` 中的精确接入代码片段**：
```python
def compute_j_lbu_loss(model, ref_model, input_ids, attention_mask, entity_ids, layer_idx=16, top_m=8, lam_ortho=1.0):
    """Single-mechanism J-LBU loss at layer l on top-M high-entropy deliberation steps."""
    # 1. Capture layer-l hidden states from ref_model (with local grad enabled for h_ref) and model
    with torch.no_grad():
        ref_out = ref_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        probs_ref = torch.softmax(ref_out.logits[:, :-1, :].float(), dim=-1)
        entropy = -(probs_ref * torch.log(probs_ref.clamp(min=1e-12))).sum(dim=-1) * attention_mask[:, :-1]
        _, delib_idx = torch.topk(entropy, k=min(top_m, entropy.size(1)), dim=-1)  # (B, M)

    # First-order logit-pullback / VJP direction v_hat at deliberation steps
    h_ref_l = ref_out.hidden_states[layer_idx][:, :-1, :].detach().requires_grad_(True)
    # Forward from layer l to final logits (or 1st-order unembedding pullback W_U[entity_ids])
    w_u_entities = ref_model.get_output_embeddings().weight[entity_ids].float()  # (|K_f|, d)
    entity_probs = probs_ref[:, :, entity_ids]  # (B, T, |K_f|)
    v_raw = torch.einsum("btk,kd->btd", entity_probs, w_u_entities)
    v_hat = F.normalize(v_raw, p=2, dim=-1).detach()  # (B, T, d) unit readout direction

    out = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
    h_theta_l = out.hidden_states[layer_idx][:, :-1, :].float()
    h_ref_det = ref_out.hidden_states[layer_idx][:, :-1, :].detach().float()

    # Gather top-M deliberation positions
    b_idx = torch.arange(h_theta_l.size(0), device=h_theta_l.device).unsqueeze(1)
    h_t = h_theta_l[b_idx, delib_idx]      # (B, M, d)
    h_r = h_ref_det[b_idx, delib_idx]      # (B, M, d)
    v_t = v_hat[b_idx, delib_idx]          # (B, M, d)

    proj_theta = (h_t * v_t).sum(dim=-1, keepdim=True)  # <h_theta, v_hat>
    loss_bridge = (proj_theta ** 2).mean()

    diff = h_t - h_r
    diff_ortho = diff - (diff * v_t).sum(dim=-1, keepdim=True) * v_t
    loss_ortho = (diff_ortho ** 2).mean()
    return loss_bridge + lam_ortho * loss_ortho
```

---

## 6. Holistic Evaluation Matrix（全维度验证指标体系）

1. **轨迹遗忘指标（Reasoning-Trace Forgetting）**：
   - `CFE`（`R-TOFU` 步级 CoT 遗忘效能，越高越好）
   - `LELR`（`ShadowBench` 匿名阴影提示下的潜在实体重建率，越低越好）
   - `partial_leak`（`R-TOFU/workspace` 绕过相变子词泄漏率，$\le 0.15$）
2. **答案遗忘指标（Answer-Level Forgetting）**：
   - `AFE`（`R-TOFU` 最终答案遗忘效能）与 `worst_leak`（跨解码最坏完整实体泄漏率）
   - `FA-UA`（`ShadowBench` DTA 关联问答准确率）
3. **推理保持与结构完整指标（Reasoning Preservation & Structural Integrity）**：
   - `RA`（`MATH-500`, `AIME 2024`, `GPQA Diamond` Pass@1 准确率）
   - `Closing-Delimiter Rate`（`</think>` 正常闭合率，$\ge 99\%$）与 `utility_drop`（保留集 ROUGE 掉点 $\le 0.10$）
   - `NFRS`（`GUARD` 自然遗忘推理结构与无幻觉替代评分）
4. **解码与审计鲁棒性指标（Decoding & Audit Robustness）**：
   - `ZeroThink / LessThink Decoding Leakage`（`R-TOFU` 三种思考预算下的泄漏率）
   - `Decode-Time Prefill Swap`（`Canary Prefill Audit` 固定前缀交换下的稳定性）

---

## 7. Reviewer-2 Kill Argument & Defense（审稿人最狠质疑与防御）

- **审稿人致命质疑（Kill Argument）**：
  “在长思维链的每一步计算第 $l$ 层到输出层的精确雅可比向量 $\nabla_{h^{(l)}} \log \sum_{k \in \mathcal{K}_f} \pi_{\mathrm{ref}}(k \mid q_f, c_{<t})$ 需要跑第 $l+1 \dots L$ 层的反向传播，计算代价是否过高？另外，如果模型在 `<think>` 中使用未列入 $\mathcal{K}_f$ 的代称或隐喻指代被遗忘人物，基于 $\mathcal{K}_f$ 的雅可比读出方向是否会失效？”
- **无需堆砌模块的直接防御（Direct Defense）**：
  1. **离线一次预计算 + Logit-Lens 解析拉回（零训练期额外反向开销）**：因为 $\hat{v}_{f,t}^{(l)}$ 仅依赖于冻结参考模型 $\pi_{\mathrm{ref}}$ 且只在每条样本的 $M=8$ 个高熵步上计算，训练开始前对整个遗忘集做一次离线提取仅需 $< 3$ 分钟；进一步地，利用残差流跨层线性跳过性质（Logit Lens），一阶拉回方向可直接由闭式矩阵乘法 $v_{f,t}^{(l)} = \sum_{k \in \mathcal{K}_f} \pi_{\mathrm{ref}}(k \mid q_f, c_{<t}) W_U[k]$ 给出（如上方代码所示），连离线反向传播都无需执行，在 MVE 中我们将同时汇报精确 VJP 与一阶闭式拉回的对比。
  2. **词表嵌入空间自动近邻扩充**：针对同义词或代称，直接在冻结输出矩阵 $W_U$ 中取 $\mathcal{K}_f$ 词向量的余弦相似度 Top-5 近邻并入 $\mathcal{K}_f$（与工作区 `BAN_EXPANDED=True` 思想一脉相承），无需引入任何外部 LLM 或复杂模块即可覆盖近义词簇。
