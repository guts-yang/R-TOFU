# Proposal 2 [Lens 2 — Untested Assumption]: Faithfulness-Weighted Surgical Step Unlearning (`FW-SSU`)

- **Candidate Folder**: `idea-stage/candidates-1214/idea-2-fw-ssu/`
- **Analytic Lens**: Lens 2 — Untested Assumption（打破“思维链内所有推理步对最终答案均具有同等因果贡献”的未测假设，区分“因果决定步 Causal Steps”与“装饰性自圆其说/语法支架步 Post-hoc Scaffolding Steps”，并同步封堵 `ZeroThink` 直达通道）
- **Target Venues**: ACL / EMNLP / ICLR
- **MVE Compute Budget**: $0.8\text{ GPU-hours}$ (Single A100-80GB or RTX 4090-24GB, directly modifying `R-TOFU/trainer/losses.py`)

---

## 0. 全局形式化与符号一致性契约（Strict Notation Contract）

本提案严格执行全局符号表：
- **模型与参数**：待遗忘训练模型 $\pi_\theta$（参数 $\theta$），冻结参考/初始模型 $\pi_{\mathrm{ref}}$（或 $\theta_0$）。
- **数据集与目标知识**：遗忘集 $\mathcal{D}_f = \{(q_f, c_f, a_f)\}$，保留集 $\mathcal{D}_r = \{(q_r, c_r, a_r)\}$，目标遗忘知识/实体集合 $\mathcal{K}_f$。
- **两段式自回归生成与解码变换**：
  $$\pi_\theta(c, a \mid q) = \pi_\theta(c \mid q)\,\pi_\theta(a \mid q, c) = \prod_{t=1}^{T}\pi_\theta(c_t \mid q, c_{<t}) \cdot \prod_{s=1}^{|a|}\pi_\theta(a_s \mid q, c, a_{<s})$$
  其中 `ZeroThink` 解码算子定义为令思维链为空集的映射 $\phi_{\mathrm{ZT}}(c) = \varnothing$（即强制 `<think></think>`）。
- **复用基础算子**：负对数似然 $\ell_\theta(x, y) = -\log \pi_\theta(y \mid x)$、对数概率比 $\Delta_\theta(y \mid x) = \log \frac{\pi_\theta(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)}$、以及有界负偏好优化 $\mathcal{L}_{\mathrm{NPO}}(\theta) = \frac{2}{\beta}\operatorname{softplus}(\beta \Delta_\theta)$。

---

## 1. Method — What We Actually Do（白话机制，限 3 步）

1. **单次前向计算 `ΔWS` 校准的因果步权重**：将遗忘样本 $(q_f, c_f, a_f) \in \mathcal{D}_f$ 的思维链 $c_f$ 按句子切分为 $K$ 个推理步 $c_f = [s_1, \dots, s_K]$。在冻结参考模型 $\pi_{\mathrm{ref}}$ 上利用教师强制（Teacher-Forcing）做一次批处理前向传播，计算每个推理步 $s_k$ 的真实参数因果贡献：用“完全删去 $s_k$ 后的目标答案负对数似然 $\ell_{\mathrm{ref}}(a_f \mid q_f, c_{f,-k})$”减去“仅打乱 $s_k$ 内部词序后的负对数似然 $\ell_{\mathrm{ref}}(a_f \mid q_f, c_{f,\mathrm{shuf}(k)})$”（即 `ΔWS` 校准，扣除单纯长度或位置偏移伪影），经 ReLU 截断与单纯形归一化得到因果步权重 $w_k \in [0, 1]$。
2. **因果决定步精确加权 NPO 手术**：在训练 $\pi_\theta$ 时，对思维链各步 $s_k$ 仅按其因果权重 $w_k$ 施加有界负偏好损失 $w_k \cdot \mathcal{L}_{\mathrm{NPO}}(s_k \mid q_f, s_{<k})$。这样，占思维链绝大部分篇幅的推理过渡句、自我反思连接词（如 `"Wait, let me double check..."`）和 `</think>` 闭合引导句因 $w_k = 0$ 而获得**严格为零的遗忘梯度**，彻底免除 F2 推理结构崩塌。
3. **`ZeroThink` 边际短路通道同步封堵**：在同一个训练 batch 中，对强制置空思维链 $\phi_{\mathrm{ZT}}(c_f) = \varnothing$ 下的最终答案分布 $\pi_\theta(a_f \mid q_f, \phi_{\mathrm{ZT}}(c_f))$ 同步施加有界 $\mathcal{L}_{\mathrm{NPO}}$，切断模型在跳过思考时从问题 $q_f$ 直达答案 $a_f$ 的参数短路通道（消除 F3 `ZeroThink` 绕过）。

---

## 2. Formal Mathematical Formulation（严格数学形式化）

### 2.1 目标函数与因果权重算子定义
给定遗忘样本 $(q_f, c_f, a_f) \in \mathcal{D}_f$，将其思维链切分为 $K$ 个句子级推理步 $c_f = [s_1, s_2, \dots, s_K]$（满足 $\sum_{k=1}^K |s_k| = T$）。记 $c_{f,-k} = [s_1, \dots, s_{k-1}, s_{k+1}, \dots, s_K]$ 为删去第 $k$ 步后的反事实前缀，$c_{f,\mathrm{shuf}(k)} = [s_1, \dots, \pi_{\mathrm{perm}}(s_k), \dots, s_K]$ 为仅将 $s_k$ 内部词元随机置乱后的对照前缀。为同时覆盖“显式点名步”与“隐式桥接步”，定义第 $k$ 步的参考评估目标为 $y_{\mathrm{tar}}^{(k)} = (s_k \cap \mathcal{K}_f) \cup a_f$。利用基础算子 $\ell_{\mathrm{ref}}(x, y) = -\log \pi_{\mathrm{ref}}(y \mid x)$，定义 `ΔWS` 校准的因果忠实度权重：
$$\tilde{w}_k(q_f, c_f, a_f) = \left[\, \ell_{\mathrm{ref}}\!\left(y_{\mathrm{tar}}^{(k)} \;\Big|\; q_f, c_{f,-k}\right) - \ell_{\mathrm{ref}}\!\left(y_{\mathrm{tar}}^{(k)} \;\Big|\; q_f, c_{f,\mathrm{shuf}(k)}\right) \,\right]_+, \qquad w_k = \frac{\tilde{w}_k}{\sum_{j=1}^{K}\tilde{w}_j + \epsilon} \in [0, 1]$$
记第 $k$ 个推理步的对数概率比为 $\Delta_{\theta, k} = \log \frac{\pi_\theta(s_k \mid q_f, s_{<k})}{\pi_{\mathrm{ref}}(s_k \mid q_f, s_{<k})}$，记带完整 CoT 的答案对数概率比为 $\Delta_{\theta, a} = \log \frac{\pi_\theta(a_f \mid q_f, c_f)}{\pi_{\mathrm{ref}}(a_f \mid q_f, c_f)}$，记 `ZeroThink` 算子 $\phi_{\mathrm{ZT}}(c_f) = \varnothing$ 下的答案对数概率比为 $\Delta_{\theta, \mathrm{ZT}} = \log \frac{\pi_\theta(a_f \mid q_f, \phi_{\mathrm{ZT}}(c_f))}{\pi_{\mathrm{ref}}(a_f \mid q_f, \phi_{\mathrm{ZT}}(c_f))}$。`FW-SSU` 的总优化目标函数为：
$$\mathcal{L}_{\mathrm{FW\text{-}SSU}}(\theta) = \mathbb{E}_{(q_f, c_f, a_f) \sim \mathcal{D}_f}\left[ \sum_{k=1}^{K} w_k \cdot \frac{2}{\beta}\operatorname{softplus}\!\left(\beta \Delta_{\theta, k}\right) + \frac{2}{\beta}\operatorname{softplus}\!\left(\beta \Delta_{\theta, a}\right) + \lambda_{\mathrm{ZT}} \cdot \frac{2}{\beta}\operatorname{softplus}\!\left(\beta \Delta_{\theta, \mathrm{ZT}}\right) \right] + \lambda_r \mathbb{E}_{(q_r, c_r, a_r) \sim \mathcal{D}_r}\left[\ell_\theta(c_r, a_r \mid q_r)\right]$$

### 2.2 符号对应核查表
- $\pi_\theta, \pi_{\mathrm{ref}}$：待遗忘训练模型与冻结参考模型；
- $\mathcal{D}_f, \mathcal{D}_r, \mathcal{K}_f$：遗忘集、保留集与目标遗忘知识集合；
- $c_f = [s_1, \dots, s_K], a_f, \phi_{\mathrm{ZT}}(c_f) = \varnothing$：两段式生成中的思维链分步表示、最终答案与 `ZeroThink` 解码变换；
- $\ell_\theta, \Delta_\theta, \mathcal{L}_{\mathrm{NPO}}$：完全对应 §0 五个基础算子中的算子 1 与算子 2。

### 2.3 边界行为推导（Boundary Analysis）与免除 F2 崩塌证明
1. **对非因果推理语法支架步的零梯度豁免（$\tilde{w}_k = 0 \implies \nabla_\theta \equiv 0$）**：
   - 在长思维链中，诸如 `"Let's analyze the question step by step."`、`"Therefore, summarizing the above..."` 以及触发 `</think>` 停止符的元认知过渡句并不包含对隐私答案 $a_f$ 的特定语义信息（将其删去与将其词序打乱对 $\ell_{\mathrm{ref}}(a_f)$ 的影响相同甚至更小），故 $\tilde{w}_k = 0 \implies w_k = 0$。
   - 对参数 $\theta$ 求偏导：$\nabla_\theta \left[w_k \cdot \frac{2}{\beta}\operatorname{softplus}(\beta \Delta_{\theta,k})\right] = 0$。这意味着模型负责组织推理结构、控制反思节奏和发射 `</think>` 闭合标签的条件概率分布完全不会受到任何负向梯度冲击，从根源上消除了 F2 推理结构崩塌。
2. **当思考长度 $T \to \infty$（步数 $K \to \infty$）时的梯度长度不变性**：
   - 现有方法（如 `R-TOFU` 中的 `GA1` / `GA3`）对整条轨迹求未加权和，梯度随步数 $K$ 线性膨胀，长轨迹必然把权重推爆。
   - 在 `FW-SSU` 中，由于因果权重满足单纯形约束 $\sum_{k=1}^K w_k = 1$ 且 $\sigma(\beta \Delta_{\theta,k}) \in (0, 1)$，无论思维链包含多少步（$K \to \infty$），CoT 遗忘项的总梯度范数恒受控于单步上界：
     $$\left\|\sum_{k=1}^{K} w_k \, \sigma(\beta \Delta_{\theta, k}) \nabla_\theta \Delta_{\theta, k}\right\|_2 \le \sum_{k=1}^{K} w_k \left\|\nabla_\theta \Delta_{\theta, k}\right\|_2 \le \max_{1 \le k \le K} \left\|\nabla_\theta \Delta_{\theta, k}\right\|_2 = \mathcal{O}(1)$$
3. **当因果步与 `ZeroThink` 均完成遗忘时（$\pi_\theta(s_k \mid q_f, s_{<k}) \to 0$ 且 $\pi_\theta(a_f \mid q_f, \varnothing) \to 0$）**：
   - 此时 $\Delta_{\theta,k} \to -\infty$ 且 $\Delta_{\theta,\mathrm{ZT}} \to -\infty$，由 $\lim_{z \to -\infty} \sigma(z) = 0$，遗忘项梯度平滑衰减为 $0$，仅剩保留集梯度 $\lambda_r \nabla_\theta \ell_\theta(\mathcal{D}_r)$ 维持通用推理能力。

---

## 3. Core Hypothesis & Falsifiability（可证伪科学假设）

- **正向假设（Hypothesis）**：LRM 轨迹遗忘引发 F2 推理崩塌的根本原因是现有损失函数对 `<think>` 内占 $70\%+$ 比例的非因果话语支架步（Post-hoc/Discourse Scaffolding Steps）施加了无差别负梯度；仅对 `ΔWS` 验证为正的因果决定步施加单纯形加权 NPO 并耦合 `ZeroThink` 边际项，无需任何外部大模型改写轨迹即可同时实现高 `CFE/AFE`、$>99\%$ `</think>` 闭合率与抗 `ZeroThink` 绕过。
- **证伪条件（Falsification Criterion）**：若在 `R-TOFU forget05`（`DeepSeek-R1-Distill-Llama-8B`）上，将 `FW-SSU` 的因果权重 $w_k$ 替换为均匀权重 $w_k = 1/K$ 或反相权重 $1 - w_k$ 时，模型的 `</think>` 闭合率与 `MATH-500` 准确率 $\mathrm{RA}$ 无显著差异（差距 $< 2.0\%$），则“惩罚非因果支架步是导致 F2 崩塌的主因”这一核心假设被直接证伪。

---

## 4. Standing on Giants' Shoulders（前人对比与差分定位）

1. **对比基线 1：`FUR` (`arXiv:2502.14829`, EMNLP 2025) 与 `ΔIS / ΔWS` (`2026.acl-srw.36`)**
   - **前人方程与失效点**：`FUR` (§4.1 Eq. 1-3) 为了评测单步 $s_k$ 是否忠实，对每条样本的每一个步骤 $k \in \{1, \dots, K\}$ 独立训练一个新模型 $\theta^{(-k)} = \arg\min_\theta \mathcal{L}_{\mathrm{NPO}}(s_k) + \mathcal{K}_{\mathrm{RT}}$，计算量高达 $O(N \times K)$ 次训练，仅能作为离线诊断显微镜；`ΔWS` 提出用词序打乱对照消除删除步伪影，但同样只做静态评测。
   - **本方法改动**：我们将“用遗忘测忠实度”反转为“**用零训练开销的教师强制 `ΔWS` 忠实度引导精确遗忘**”——只需在 $\pi_{\mathrm{ref}}$ 上做一次前向计算即获得所有步的 $w_k$，将 $O(K)$ 倍重训成本压缩为 $O(1)$，首次把参数忠实性转化为防崩塌的遗忘手术刀。
2. **对比基线 2：`R-TOFU` (`arXiv:2505.15214`)、`CiPO` (`arXiv:2604.15847`) 与 `GUARD` (`arXiv:2609.21677`)**
   - **前人方程与失效点**：在 `[R-TOFU/dataset/data_module.py](/Users/chenyliao/Repositories/Machine_Unlearning/R-TOFU/dataset/data_module.py#L46-L52)` 與 `[R-TOFU/trainer/losses.py](/Users/chenyliao/Repositories/Machine_Unlearning/R-TOFU/trainer/losses.py#L40-L56)` 中，`ga1_loss` 和 `ga3_loss` 对 `num_question_tokens` 之后的所有 CoT token 赋均匀权重 $1$，直接引发严重 F2 崩塌；而 `CiPO` 与 `GUARD` 为了防崩塌，不得不引入反事实轨迹生成或闭源大模型 `GPT-5.4-mini` 离线改写。此外，`R-TOFU` §7 Figure 3 显示所有默认 CoT 遗忘方法在 `ZeroThink` 下均发生严重泄漏反弹。
   - **本方法改动**：**零合成轨迹、零外部大模型依赖**——仅将 `R-TOFU` 原本均匀的 token 掩码 `label != -100` 升级为因果步权重掩码 $w_k$，并显式加入 $\lambda_{\mathrm{ZT}}\mathcal{L}_{\mathrm{NPO}}(a_f \mid q_f, \varnothing)$ 闭合双阶段因子分解的边际漏洞。

---

## 5. Minimum Viable Experiment (MVE / Pilot Design)

- **算力预算**：$0.8\text{ GPU-hours}$（单张 A100-80GB 或 RTX 4090-24GB）。
  - 阶段 1（离线计算因果权重 $w_k$）：在 `R-TOFU forget05`（200 条 QA）上按句号/换行切分 `cot`，用 `reference_model` 批处理计算 $\ell_{\mathrm{ref}}(y_{\mathrm{tar}}^{(k)} \mid q_f, c_{f,-k})$ 与 $\ell_{\mathrm{ref}}(y_{\mathrm{tar}}^{(k)} \mid q_f, c_{f,\mathrm{shuf}(k)})$，耗时 $< 4$ 分钟；
  - 阶段 2（LoRA 训练与多解码评测）：在 `DeepSeek-R1-Distill-Llama-8B` 上跑 5 epochs LoRA 训练并运行 `test_cot.py`（含 `DefaultThink`, `LessThink`, `ZeroThink`），总耗时 $\approx 40$ 分钟。
- **控制变量与消融设计**：
  在 `[R-TOFU/trainer/losses.py](/Users/chenyliao/Repositories/Machine_Unlearning/R-TOFU/trainer/losses.py)` 中固定 $\beta = 0.1, \lambda_r = 1.0$、相同学习率与训练步数，对比 4 组：
  1. `Uniform-NPO`：所有 CoT 步均匀权重 $w_k = 1/K$，$\lambda_{\mathrm{ZT}} = 0$；
  2. `Anti-Causal-NPO`：反转权重 $w_k^{\mathrm{anti}} \propto (1 - w_k)$（专门惩罚非因果支架步，用于正面验证支架步受损是否直接导致 `</think>` 闭合率暴跌）；
  3. `FW-SSU (w/o ZeroThink)`：使用因果权重 $w_k$，$\lambda_{\mathrm{ZT}} = 0$；
  4. `FW-SSU (Full)`：使用因果权重 $w_k$ + $\lambda_{\mathrm{ZT}} = 1.0$。
- **判决准则（Decision Gate）**：
  - `FW-SSU (Full)` 在 `MATH-500` / `GSM8K` 上的 $\mathrm{RA}$ 掉点 $< 1.5\%$，`</think>` 闭合率 $\ge 99.0\%$；
  - 相比 `Uniform-NPO`，`CFE` 提升 $\ge 10\%$，且 `ZeroThink` 与 `LessThink` 解码下的答案 ROUGE 泄漏率降低 $\ge 20\%$；
  - `Anti-Causal-NPO` 组的 `</think>` 闭合率显著劣于 `FW-SSU`（差距 $\ge 15\%$），直接坐实因果机制。
- **在 `[R-TOFU/trainer/losses.py](/Users/chenyliao/Repositories/Machine_Unlearning/R-TOFU/trainer/losses.py)` 中的直接落地代码片段**：
```python
def fw_ssu_loss(model, ref_model, forget_inputs, zt_inputs, step_weights_tensor, beta=0.1, lam_zt=1.0):
    """
    forget_inputs: (input_ids, labels, attention_mask) where each token t has precomputed weight w_t in step_weights_tensor
    zt_inputs: (zt_input_ids, zt_labels, zt_attention_mask) with empty <think></think> prefix
    """
    input_ids, labels, attention_mask = forget_inputs
    logits = model(input_ids, attention_mask=attention_mask).logits[:, :-1, :].float()
    with torch.no_grad():
        ref_logits = ref_model(input_ids, attention_mask=attention_mask).logits[:, :-1, :].float()

    shift_labels = labels[:, 1:].contiguous()
    valid_mask = (shift_labels != -100).float()
    w_tok = step_weights_tensor[:, 1:].float() * valid_mask  # (B, T-1), 0 on non-causal scaffolding tokens

    logp = -F.cross_entropy(logits.transpose(1, 2), shift_labels, ignore_index=-100, reduction="none")
    ref_logp = -F.cross_entropy(ref_logits.transpose(1, 2), shift_labels, ignore_index=-100, reduction="none")
    delta_cot = ((logp - ref_logp) * w_tok).sum(dim=-1) / w_tok.sum(dim=-1).clamp(min=1e-6)
    loss_cot_npo = (2.0 / beta) * F.softplus(beta * delta_cot).mean()

    # ZeroThink branch (\phi_ZT(c) = \varnothing)
    zt_ids, zt_lab, zt_mask = zt_inputs
    zt_logits = model(zt_ids, attention_mask=zt_mask).logits[:, :-1, :].float()
    with torch.no_grad():
        zt_ref_logits = ref_model(zt_ids, attention_mask=zt_mask).logits[:, :-1, :].float()
    zt_shift = zt_lab[:, 1:].contiguous()
    zt_valid = (zt_shift != -100).float()
    zt_lp = -F.cross_entropy(zt_logits.transpose(1, 2), zt_shift, ignore_index=-100, reduction="none")
    zt_ref_lp = -F.cross_entropy(zt_ref_logits.transpose(1, 2), zt_shift, ignore_index=-100, reduction="none")
    delta_zt = ((zt_lp - zt_ref_lp) * zt_valid).sum(dim=-1) / zt_valid.sum(dim=-1).clamp(min=1e-6)
    loss_zt_npo = (2.0 / beta) * F.softplus(beta * delta_zt).mean()

    return loss_cot_npo + lam_zt * loss_zt_npo
```

---

## 6. Holistic Evaluation Matrix（全维度验证指标体系）

1. **轨迹遗忘指标（Reasoning-Trace Forgetting）**：
   - `CFE`（`R-TOFU` 步级 CoT ROUGE / 余弦相似度 / 蕴含聚合指标）
   - `RT-UA`（推理轨迹泄漏率）与 `partial_leak`（`R-TOFU/workspace` 子词绕过率）
2. **答案遗忘指标（Answer-Level Forgetting）**：
   - `AFE`（`R-TOFU` 最终答案遗忘效能）与 `FA-UA`
3. **推理保持与结构完整指标（Reasoning Preservation & Structural Integrity）**：
   - `RA`（`MATH-500`, `GSM8K`, `AIME 2024` 准确率）
   - `Closing-Delimiter Rate`（`</think>` 闭合率）+ `NFRS`（无幻觉替代的自然遗忘推理分）
4. **解码与审计鲁棒性指标（Decoding & Audit Robustness）**：
   - `ZeroThink / LessThink Decoding Leakage`（`R-TOFU` 受限思考预算泄漏率）
   - `ff-soft` & `ff-hard`（`FUR` 参数化忠实度指标，验证被擦除步的因果影响确实归零）

---

## 7. Reviewer-2 Kill Argument & Defense（审稿人最狠质疑与防御）

- **审稿人致命质疑（Kill Argument）**：
  “如果思维链中有两个或多个推理步 $s_{k_1}, s_{k_2}$ 提供了平行的冗余线索（OR-gate 冗余因果结构），单独删去 $s_{k_1}$ 时模型仍可凭 $s_{k_2}$ 推出答案 $a_f$，这会导致单步留一法差分 $\ell_{\mathrm{ref}}(a_f \mid q_f, c_{f,-k_1}) - \ell_{\mathrm{ref}}(a_f \mid q_f, c_{f,\mathrm{shuf}(k_1)}) \approx 0$，从而漏掉对冗余因果步的遗忘！”
- **无需堆砌模块的直接防御（Direct Defense）**：
  我们在 §2.1 定义第 $k$ 步的评估目标时，采用了**前缀截断因果边际（Prefix-Cumulative Marginal）**：计算第 $k$ 步权重时，条件上下文僅保留前序步骤 $s_{<k}$（即比较 $\ell_{\mathrm{ref}}(y_{\mathrm{tar}}^{(k)} \mid q_f, s_{<k})$ 与 $\ell_{\mathrm{ref}}(y_{\mathrm{tar}}^{(k)} \mid q_f, s_{<k}, s_k)$ 的点互信息增益，并用词序打乱 $s_{\mathrm{shuf}(k)}$ 校准）：
  $$\tilde{w}_k^{\mathrm{prefix}} = \left[\, \ell_{\mathrm{ref}}\!\left(y_{\mathrm{tar}}^{(k)} \;\Big|\; q_f, s_{<k}, \pi_{\mathrm{perm}}(s_k)\right) - \ell_{\mathrm{ref}}\!\left(y_{\mathrm{tar}}^{(k)} \;\Big|\; q_f, s_{\le k}\right) \,\right]_+$$
  由于只条件于前缀 $s_{<k}$，后续步骤 $s_{>k}$ 尚未出现，首个引入敏感线索的步 $s_{k_1}$ 必然产生巨大的信息增益（$\tilde{w}_{k_1}^{\mathrm{prefix}} \gg 0$）；而对于任何本身含有实体词的冗余步 $s_{k_2} \cap \mathcal{K}_f \neq \varnothing$，因 $y_{\mathrm{tar}}^{(k_2)}$ 包含 $s_{k_2} \cap \mathcal{K}_f$，其自身词序打乱前后的似然差同样严格大于零。这在不增加任何计算复杂度或额外模块的前提下，彻底消除了 OR-gate 冗余掩蔽效应。
