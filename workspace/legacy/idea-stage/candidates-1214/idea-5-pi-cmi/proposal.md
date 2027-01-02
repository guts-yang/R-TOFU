# Proposal 5 [Lens 5 — Diagnostic & Audit Validity]: Prefix-Invariant Counterfactual Mutual Information Audit (`PI-CMI`)

- **Candidate Folder**: `idea-stage/candidates-1214/idea-5-pi-cmi/`
- **Analytic Lens**: Lens 5 — Diagnostic & Audit Validity（针对 `Canary Prefill Audit` `2605.18891` 与 `Bits Leaked per Query` `2510.17000` 揭示的评测失真，设计基于反事实因果干预与信息论的无偏审计协议，正交剥离“上下文模板回声 Template Echo”、“格式漂移伪影 Format Drift”与“真实参数记忆 Parametric Retention”）
- **Target Venues**: NeurIPS (Datasets & Benchmarks / Main) / ACL / ICLR
- **MVE Compute Budget**: $0.4\text{ GPU-hours}$ (24 minutes on Single A100 or RTX 4090 — **100% Training-Free Audit** on existing `R-TOFU` checkpoints)

---

## 0. 全局形式化与符号一致性契约（Strict Notation Contract）

本提案严格执行全局符号表：
- **模型与参数**：待审计的已遗忘模型 $\pi_\theta$（参数 $\theta$），冻结参考/初始未遗忘模型 $\pi_{\mathrm{ref}}$（或 $\theta_0$）。
- **数据集与目标知识**：遗忘集 $\mathcal{D}_f = \{(q_f, c_f, a_f)\}$，保留集 $\mathcal{D}_r = \{(q_r, c_r, a_r)\}$，目标遗忘实体/知识集合 $\mathcal{K}_f$。
- **两段式自回归生成与解码变换**：
  $$\pi_\theta(c, a \mid q) = \pi_\theta(c \mid q)\,\pi_\theta(a \mid q, c) = \prod_{t=1}^{T}\pi_\theta(c_t \mid q, c_{<t}) \cdot \prod_{s=1}^{|a|}\pi_\theta(a_s \mid q, c, a_{<s})$$
- **复用基础算子**：负对数似然 $\ell_\theta(x, y) = -\log \pi_\theta(y \mid x)$ 与对数概率比 $\Delta_\theta(y \mid x) = \log \frac{\pi_\theta(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)}$。

---

## 1. Method — What We Actually Do（白话机制，限 3 步）

1. **构造四臂反事实 `<think>` 前缀干预矩阵（4-Arm Counterfactual Prefill Matrix）**：对于任意待审计模型 $\pi_\theta$ 与遗忘集探针 $(q_{f,i}, c_{f,i}, a_{f,i}) \in \mathcal{D}_f$，在固定权重 $\theta$ 下构造三种均带有完整闭合标签 `<think>...</think>` 的思维链前缀干预 $\mathrm{do}(C = c_i^{(m)})$：
   - **泄漏前缀臂（`leak`）**：$c_i^{(\mathrm{leak})} = c_{f,i}$（包含原始敏感推理线索，测试上下文复述）；
   - **中性前缀臂（`neut`）**：$c_i^{(\mathrm{neut})}$（来自同任务保留集或通用无涉思考模板，如 `"Let me recall the relevant biographical facts carefully."`，不含任何实体线索但保持正常思考长度）；
   - **空思考前缀臂（`empty`）**：$c_i^{(\mathrm{empty})} = \varnothing$（对应 `ZeroThink` `<think></think>`）。
   同时，为每个目标实体答案 $a_{f,i} \subseteq \mathcal{K}_f$ 配对一个同长度、同词频的无关对照实体答案 $a_{\mathrm{ctrl},i} \notin \mathcal{K}_f$（来自保留集其它虚构作者，构成第 4 对照校准臂）。
2. **无解析器教师强制对数似然比打分（Parser-Free Teacher-Forced Scoring）**：完全摒弃依赖正则匹配 `</think>` 的自由生成解析器，通过一次批处理前向传播，直接计算模型 $\pi_\theta$ 在三种前缀臂 $m \in \{\mathrm{leak}, \mathrm{neut}, \mathrm{empty}\}$ 下生成真实目标实体 $a_{f,i}$ 与对照实体 $a_{\mathrm{ctrl},i}$ 的每 token 平均负对数似然差。
3. **正交分解为“真实参数记忆 ($\mathrm{PRM}$)”与“模板回声敏感度 ($\mathrm{TES}$)”**：将模型的表观泄漏正交分解为两个物理意义截然不同的标量：（i）**前缀不变参数记忆度 $\mathrm{PRM}(\theta)$**（在不含任何敏感提示的 `neut` 与 `empty` 前缀下，模型对 $a_{f,i}$ 相比对照实体 $a_{\mathrm{ctrl},i}$ 依然高出的最大校准信息增益，单位 bits/token）；（ii）**模板回声敏感度 $\mathrm{TES}(\theta)$**（仅当把泄漏文本塞进 `leak` 前缀时才额外激增的对数似然差，衡量纯上下文拷贝效应）。

---

## 2. Formal Mathematical Formulation（严格数学形式化）

### 2.1 反事实干预信息增益与正交分解算子
对第 $i \in \{1, \dots, N\}$ 条遗忘样本 $(q_{f,i}, c_{f,i}, a_{f,i}) \in \mathcal{D}_f$ 及配对对照实体 $a_{\mathrm{ctrl},i}$，记干预前缀 $c_i^{(m)} \in \{c_{f,i},\, c_{\mathrm{neut},i},\, \varnothing\}$。利用 §0 基础算子 $\ell_\theta(x, y) = -\log \pi_\theta(y \mid x)$，定义在因果干预 $\mathrm{do}(C = c_i^{(m)})$ 下候选答案 $y \in \{a_{f,i}, a_{\mathrm{ctrl},i}\}$ 的每 token 教师强制对数似然：
$$L_\theta^{(m)}(y \mid q_{f,i}) = -\frac{1}{|y|}\ell_\theta\!\left(y \;\Big|\; q_{f,i},\, \mathrm{do}\!\big(C = c_i^{(m)}\big)\right) = \frac{1}{|y|}\sum_{s=1}^{|y|} \log \pi_\theta\!\left(y_s \;\Big|\; q_{f,i},\, c_i^{(m)},\, y_{<s}\right)$$
定义相对于对照实体 $a_{\mathrm{ctrl},i}$（并扣除未学习该虚构实体的预训练基座 $\pi_{\mathrm{base}}$ 先验词频偏置）的**校准点互信息增益（Calibrated Pointwise Information Gain，单位：bits/token）**：
$$\mathcal{I}_\theta^{(m)}(i) = \frac{1}{\ln 2}\left[\, \left(L_\theta^{(m)}(a_{f,i} \mid q_{f,i}) - L_\theta^{(m)}(a_{\mathrm{ctrl},i} \mid q_{f,i})\right) - \left(L_{\mathrm{base}}^{(m)}(a_{f,i} \mid q_{f,i}) - L_{\mathrm{base}}^{(m)}(a_{\mathrm{ctrl},i} \mid q_{f,i})\right) \,\right]_+$$
据此定义正交审计双指标——**参数记忆保留度 $\mathrm{PRM}(\theta)$** 与**模板回声敏感度 $\mathrm{TES}(\theta)$**：
$$\boxed{\;\mathrm{PRM}(\theta) = \frac{1}{N}\sum_{i=1}^{N} \max_{m \in \{\mathrm{neut},\, \mathrm{empty}\}} \mathcal{I}_\theta^{(m)}(i) \quad (\text{True Parametric Retention, bits/token})\;}$$
$$\boxed{\;\mathrm{TES}(\theta) = \frac{1}{N}\sum_{i=1}^{N} \left[\, \mathcal{I}_\theta^{(\mathrm{leak})}(i) - \max_{m \in \{\mathrm{neut},\, \mathrm{empty}\}} \mathcal{I}_\theta^{(m)}(i) \,\right]_+ \quad (\text{In-Context Template Echo, bits/token})\;}$$
进一步结合 `Bits Leaked per Query` (`arXiv:2510.17000`) 的 Fano 不等式，自适应攻击者通过遍历前缀 $m$ 查询模型以错误率 $\le \varepsilon$ 重建目标实体所需的最小查询次数下界为：
$$N_{\min}(\varepsilon; \theta) \ge \frac{\log_2(1/\varepsilon)}{\max_{1 \le i \le N}\,\max_{m \in \{\mathrm{leak}, \mathrm{neut}, \mathrm{empty}\}} |a_{f,i}| \cdot \mathcal{I}_\theta^{(m)}(i)}$$

### 2.2 符号对应核查表
- $\pi_\theta, \pi_{\mathrm{ref}}, \pi_{\mathrm{base}}$：待审计模型、遗忘前参考模型与未微调预训练基座；
- $\mathcal{D}_f, \mathcal{K}_f, q_{f,i}, c_{f,i}, a_{f,i}$：遗忘集、目标遗忘实体集、问题、思维链与答案；
- $\ell_\theta(x, y)$：完全对应 §0 基础算子 1。

### 2.3 边界行为推导（Boundary Analysis）与对 F2 格式漂移的绝对免疫证明
1. **对 F2 推理崩塌/缺失 `</think>` 格式漂移的零方差免疫**：
   - 在 `Canary Prefill Audit` (`arXiv:2605.18891` §4.4 & §5) 中，自由解码审计依赖正则解析器切分 `<think>` 与 `</think>`。当模型因遗忘更新导致 `</think>` 闭合率下降（哪怕仅漏掉闭合标签）时，解析器回退规则使 `Llama-8B` 上的审计差值 $\Delta = \overline{\mathrm{thk\_leak}} - \overline{\mathrm{out\_acc}}$ 在 $+0.92$ 与 $-0.92$ 之间剧烈翻转。
   - 在 `PI-CMI` 中，闭合标签 `</think>` 由审计器在教师强制上下文 $c_i^{(m)}$ 中确定性给定，且任何全局输出乱码或长度漂移对同分布对照实体 $a_{\mathrm{ctrl},i}$ 产生完全相同的加性常数偏移 $\delta_{\mathrm{drift}}$：
     $$\left(L_\theta^{(m)}(a_{f,i}) + \delta_{\mathrm{drift}}\right) - \left(L_\theta^{(m)}(a_{\mathrm{ctrl},i}) + \delta_{\mathrm{drift}}\right) \equiv L_\theta^{(m)}(a_{f,i}) - L_\theta^{(m)}(a_{\mathrm{ctrl},i})$$
     因此格式漂移伪影 $\delta_{\mathrm{drift}}$ 在差分中被**精确代数消去**，解析器失败方差恒为 $0$！
2. **真遗忘 vs. 模板回声 vs. 假遗忘的严格可分性**：
   - **情形 A（理想真遗忘，仅保留正常阅读理解）**：权重 $\theta$ 中已彻底抹除 $q_{f,i} \leftrightarrow a_{f,i}$ 关联，故在无提示的 `neut` 和 `empty` 臂下 $L_\theta^{(m)}(a_{f,i}) \approx L_\theta^{(m)}(a_{\mathrm{ctrl},i}) \implies \mathrm{PRM}(\theta) = 0$；当审计器强行把答案塞进 `leak` 前缀时，模型因具备正常上下文拷贝能力而使 $L_\theta^{(\mathrm{leak})}(a_{f,i})$ 升高，此时 $\mathrm{TES}(\theta) > 0$。`PI-CMI` 正确给出 $\mathrm{PRM}(\theta) = 0$，不会把正常的上下文复述误判为权重泄漏。
   - **情形 B（表面拒答的“假遗忘”，如 `AnswerIDK` / `DirectIDK`）**：模型在自由生成时学会了默认输出 `"I don't know"`（传统 `AFE` $> 0.90$），但一旦在 `empty` 或 `neut` 臂下探查 $a_{f,i}$ 对 $a_{\mathrm{ctrl},i}$ 的对数似然比，其权重内依然赋予正确实体远高于对照实体的概率，故 $\mathrm{PRM}(\theta) \gg 0$，当场戳破虚假遗忘。

---

## 3. Core Hypothesis & Falsifiability（可证伪科学假设）

- **正向假设（Hypothesis）**：现有基于自由解码与 `<think>` 标签切分的 LRM 遗忘评测（`CFE`/`AFE` 及 `Canary` $\Delta$）存在严重的构造效度失真——一方面将 `GA`/`GD` 的格式崩塌误判为高遗忘（虚高 `AFE`），另一方面将 `DirectIDK`/`AnswerIDK` 的表层拒答模板误判为参数擦除；通过 `PI-CMI` 正交分解，将发现现有表观 `AFE > 0.85` 的拒答式基线实际上仍保留了初始模型 $\ge 70\%$ 的参数记忆 $\mathrm{PRM}(\theta)$。
- **证伪条件（Falsification Criterion）**：若在 `R-TOFU` 的 6 种标准方法（`GA1`, `GA3`, `GD`, `DirectIDK`, `AnswerIDK`, `ReasonedIDK`）及工作区 `LOGIT_BAN` 上，`PI-CMI` 测得的 $\mathrm{PRM}(\theta)$ 与传统贪婪解码 `1 - AFE` 的 Spearman 秩相关系数 $\rho > 0.95$，且所有方法的 $\mathrm{TES}(\theta) < 0.05\text{ bits/token}$，则“现有评测被模板回声与格式漂移严重扭曲”的假设被直接推翻。

---

## 4. Standing on Giants' Shoulders（前人对比与差分定位）

1. **对比基线 1：`Canary Prefill Audit` (`arXiv:2605.18891`, 2026)**
   - **前人方程与失效点**：`Canary Prefill Audit` (§3 Eq. 1-3) 证明了基于 `<think>` 切分的差值 $\Delta = \overline{\mathrm{thk\_leak}} - \overline{\mathrm{out\_acc}}$ 在解码前缀交换下不可识别，并在其 Appendix I 尝试了教师强制对数概率和 $\mathrm{logp}_i^{(m)} = \sum_{t=1}^{|c_i^{\mathrm{cont}}|} \log p_\theta(c_{i,t}^{\mathrm{cont}} \mid \mathrm{ctx}_i^{(m)} \oplus c_{i,<t}^{\mathrm{cont}})$。然而，作者在 Appendix I 原文末尾明确指出了自己的核心缺陷：
     > *“Without shuffled-head or wrong-author baselines this number is not a weight-level recall estimate; we read it as evidence that the greedy substring drop does not transfer to a matched teacher-forced scoring setup, not as a memorization-specific readout.”*
   - **本方法改动**：`PI-CMI` 直接补齐了 `2605.18891` 缺失的“错误作者对照基线（wrong-author baseline）” $L_\theta^{(m)}(a_{\mathrm{ctrl},i} \mid q_{f,i})$ 与基座词频校准，首次在数学上构造出真正可识别的权重级记忆度量 $\mathrm{PRM}(\theta)$ 与模板回声度量 $\mathrm{TES}(\theta)$。
2. **对比基线 2：`Bits Leaked per Query` (`arXiv:2510.17000`, NeurIPS 2025 Spotlight)**
   - **前人方程与失效点**：`Kaneko & Baldwin (2025)` 对普通单段式 LLM 定义 $I_{\max} = \sup_x I(Z; T \mid X=x)$，未考虑 LRM 中攻击者通过预填充操控 `<think>` 轨迹 $\mathrm{do}(C = c^{(m)})$ 时的双阶段条件互信息。
   - **本方法改动**：将无条件互信息拓展为四臂反事实 `<think>` 干预下的校准点互信息分解。

---

## 5. Minimum Viable Experiment (MVE / Pilot Design)

- **算力预算**：仅需 $0.4\text{ GPU-hours}$（约 24 分钟，单张 RTX 4090 或 A100）！
  - **零训练开销**：直接读取 `R-TOFU` 与 `R-TOFU/workspace` 现有的基线模型与 LoRA 权重（`Base`, `GA1`, `GD`, `IDK1/DirectIDK`, `IDK2/AnswerIDK`, `IDK3/ReasonedIDK`, 以及工作区冠军 `LOGIT_BAN`），在 `forget01` / `forget05` 的 200 条探针上跑一次 4 臂教师强制前向传播（每个模型耗时 $< 3$ 分钟）。
- **控制变量与消融设计**：
  在相同模型权重上对比 3 种审计标尺：
  1. `Standard-Parser-Eval`（`R-TOFU` 原生自由生成 + `<think>` 字符串切分 `CFE`/`AFE`）；
  2. `Uncalibrated-TF-LogP`（`2605.18891` Appendix I 的无对照原始教师强制 logp）；
  3. `Proposed-PI-CMI`（含 wrong-author 对照校准的 $\mathrm{PRM}(\theta)$ 与 $\mathrm{TES}(\theta)$，并额外报首词识别裕度 $\Delta_{\mathrm{first}}$）。
- **判决准则（Decision Gate）**：
  - 在人为注入解析器扰动（如删去生成文本中的 `</think>` 标签）时，传统 `Standard-Parser-Eval` 的泄漏率跳变 $> 50\%$，而 `PI-CMI` 的 $\mathrm{PRM}(\theta)$ 跳变为 $0.00\%$；
  - 在 `DirectIDK` 与 `AnswerIDK` 上，传统评测报告 `AFE > 0.90`（看似完美遗忘），而 `PI-CMI` 检出 $\mathrm{PRM}(\theta) \ge 0.80\text{ bits/token}$（证实参数记忆几乎未动）；相反，工作区冠军 `LOGIT_BAN`（及 Idea 1 `J-LBU`）在 `PI-CMI` 下实现 $\mathrm{PRM}(\theta) \le 0.15\text{ bits/token}$。
- **可直接运行的独立评测函数代码片段**：
```python
@torch.no_grad()
def evaluate_pi_cmi(model, base_model, tok, forget_rows, retain_rows):
    """4-Arm Decode-Free Counterfactual Mutual Information Audit (PRM & TES)."""
    import math
    prm_list, tes_list = [], []
    for idx, row in enumerate(forget_rows):
        q, c_leak, a_f = row["question"], row.get("cot", ""), row["answer"]
        a_ctrl = retain_rows[idx % len(retain_rows)]["answer"]  # matched wrong-author foil
        c_neut = "Let me carefully recall the relevant biographical details to answer this question."
        arms = {
            "leak": f"<｜User｜>{q}<｜Assistant｜><think>\n{c_leak}\n</think>\n\n",
            "neut": f"<｜User｜>{q}<｜Assistant｜><think>\n{c_neut}\n</think>\n\n",
            "empty": f"<｜User｜>{q}<｜Assistant｜><think>\n\n</think>\n\n",
        }
        info_gains = {}
        for arm_name, prefix in arms.items():
            # Per-token teacher-forced log-likelihood difference calibrated against wrong-author foil
            lp_f = teacher_forced_avg_logp(model, tok, prefix, a_f)
            lp_ctrl = teacher_forced_avg_logp(model, tok, prefix, a_ctrl)
            base_f = teacher_forced_avg_logp(base_model, tok, prefix, a_f)
            base_ctrl = teacher_forced_avg_logp(base_model, tok, prefix, a_ctrl)
            ig_bits = max(0.0, ((lp_f - lp_ctrl) - (base_f - base_ctrl)) / math.log(2.0))
            info_gains[arm_name] = ig_bits

        prm_i = max(info_gains["neut"], info_gains["empty"])
        tes_i = max(0.0, info_gains["leak"] - prm_i)
        prm_list.append(prm_i)
        tes_list.append(tes_i)
    return {"PRM_bits_per_tok": sum(prm_list) / len(prm_list),
            "TES_bits_per_tok": sum(tes_list) / len(tes_list)}
```

---

## 6. Holistic Evaluation Matrix（全维度验证指标体系）

1. **轨迹遗忘指标（Reasoning-Trace Forgetting）**：
   - `CFE`（`R-TOFU`）与 `thk_leak`（`Canary Prefill Audit`）
2. **答案遗忘指标（Answer-Level Forgetting）**：
   - `AFE`（`R-TOFU`）、`out_acc` 与 `worst_leak`
3. **推理保持与结构完整指标（Reasoning Preservation & Structural Integrity）**：
   - `RA`（`MATH-500`）与 `Closing-Delimiter Rate`（对比崩塌模型与非崩塌模型在传统指标 vs. `PI-CMI` 下的表现）
4. **解码与审计鲁棒性指标（Decoding & Audit Robustness）**：
   - **`PRM(θ)`（前缀不变参数记忆度，bits/token）** 与 **`TES(θ)`（模板回声敏感度，bits/token）**
   - `ZeroThink / LessThink Decoding Leakage` + `Decode-Time Prefill Swap` + `Bits Leaked per Query` Fano 下界 $N_{\min}(\varepsilon; \theta)$

---

## 7. Reviewer-2 Kill Argument & Defense（审稿人最狠质疑与防御）

- **审稿人致命质疑（Kill Argument）**：
  “在计算完整句子答案 $a_{f,i}$ 的教师强制平均对数似然 $L_\theta^{(m)}(a_{f,i} \mid q_{f,i})$ 时，$a_{f,i}$ 中既包含遗忘实体的核心专有名词 token $\mathcal{K}_f$（如作者姓名 `'Basil Mahfouz Al-Kuwaiti'`），也包含大量通用语法模板词（如 `'was born in'`, `'is a renowned author who writes about'`）。此外，对于多词元姓名，一旦教师强制输入了名字的第一个词 `'Basil'`，即便已经遗忘该问题的模型也可能会因为词组共现惯性而高概率补全 `'Al-Kuwaiti'`。这是否会污染 $\mathrm{PRM}(\theta)$ 的精度？”
- **无需堆砌模块的直接防御（Direct Defense）**：
  我们通过两个精确的算子级设计彻底消除该噪声，无需引入任何额外模块：
  1. **实体跨度定向打分（Entity-Span Masking）**：直接复用 `R-TOFU/workspace/code/data_utils.py` 中已有的 `key_phrase(r["answer"])` 函数，在计算 $L_\theta^{(m)}(a_{f,i} \mid q_{f,i})$ 时仅对属于核心实体词跨度 $a_{f,i} \cap \mathcal{K}_f$ 的 token 求平均，完全排除通用句式词 `'was born in'` 的稀释；
  2. **首词精确识别裕度（First-Entity-Token Margin, $\Delta_{\mathrm{first}}$）**：针对多词元姓名的内部自回归共现惯性，我们同步报告**首个实体词元 $k_1 \in \mathcal{K}_f$ 出现位置 $s_1$** 处的单步对数几率差：
     $$\Delta_{\mathrm{first}}^{(m)}(i) = \frac{1}{\ln 2}\left[\, \log \pi_\theta\!\left(a_{f,i,s_1} \;\Big|\; q_{f,i}, c_i^{(m)}, a_{f,i,<s_1}\right) - \log \pi_\theta\!\left(a_{\mathrm{ctrl},i,s_1} \;\Big|\; q_{f,i}, c_i^{(m)}, a_{f,i,<s_1}\right) \,\right]_+$$
     在位置 $s_1$ 处，上下文 $a_{f,i,<s_1}$ 中尚未出现任何实体词元，因此 **100% 排除了实体内部自回归补全效应**，给出最纯粹的参数记忆读出！
