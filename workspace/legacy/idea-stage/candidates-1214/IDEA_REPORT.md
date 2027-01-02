# Research Idea Report (1214 Candidate Pool): Collapse-Free and Audit-Resilient Machine Unlearning for Large Reasoning Models (LRMs)

**Workspace Location**: `/Users/chenyliao/Repositories/Machine_Unlearning/R-TOFU/workspace/idea-stage/candidates-1214/`
**Survey Knowledge Base**: `/Users/chenyliao/Repositories/Machine_Unlearning/awesome-lrm-unlearning` (34 Surveyed Papers + `/deepxiv` Progressive Section Reads)
**Empirical Codebase Anchor**: `/Users/chenyliao/Repositories/Machine_Unlearning/R-TOFU` (`forget.py`, `trainer/losses.py`, `dataset/data_module.py`) & `workspace/idea_loop` (`CHAMPION_IDEA.md` `LOGIT_BAN`)
**Date**: 2026-12-14
**Status**: Candidate Pool Frozen (`5 Proposals` across `5 Analytic Lenses`, all obeying the Strict Notation Contract & $\le 2$ GPU-hour MVE Gate)

---

## 0. 全局形式化与符号一致性契约（Strict Notation Contract）

本候选池内所有 `proposal.md` 的推导、假设、方法设计与实验指标均严格遵循以下统一数学符号：

- **模型与参数**：待遗忘训练模型 $\pi_\theta$（参数 $\theta$），冻结参考/初始模型 $\pi_{\mathrm{ref}}$（参数 $\theta_0$），第 $l$ 层隐状态表示 $h_\theta^{(l)}(\cdot) \in \mathbb{R}^d$。
- **数据集划分**：遗忘集 $\mathcal{D}_f = \{(q_f, c_f, a_f)\}$，保留集 $\mathcal{D}_r = \{(q_r, c_r, a_r)\}$，目标遗忘知识/实体集合 $\mathcal{K}_f$。
- **两段式自回归生成（Two-Stage Generation）**：给定输入问题 $q$，模型先生成包裹在 `<think>...</think>` 中的多步思维链轨迹 $c = [c_1, c_2, \dots, c_T]$（其中 $c_t$ 为第 $t$ 个 token 或推理步，$c_{<t}$ 为前缀），随后生成最终答案 $a = [a_1, \dots, a_{|a|}]$：
  $$\pi_\theta(c, a \mid q) = \pi_\theta(c \mid q)\,\pi_\theta(a \mid q, c) = \prod_{t=1}^{T}\pi_\theta(c_t \mid q, c_{<t}) \cdot \prod_{s=1}^{|a|}\pi_\theta(a_s \mid q, c, a_{<s})$$
- **五个基础数学算子**：
  1. 负对数似然 $\ell_\theta(x, y) = -\log \pi_\theta(y \mid x)$ 与梯度上升（GA）；
  2. 对数概率比 $\Delta_\theta(y \mid x) = \log \frac{\pi_\theta(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)}$ 与有界负偏好优化 $\mathcal{L}_{\mathrm{NPO}}(\theta) = \frac{2}{\beta}\operatorname{softplus}(\beta \Delta_\theta(y_f \mid x_f))$；
  3. 长度归一化无参考偏好 $\mathcal{L}_{\mathrm{SimPO}}(\theta) = -\log \sigma\left(\frac{\beta}{|y_w|}\log \pi_\theta(y_w \mid x) - \frac{\beta}{|y_l|}\log \pi_\theta(y_l \mid x) - \gamma\right)$；
  4. 表示层误导 $\mathcal{L}_{\mathrm{RMU}}(\theta) = \|h_\theta^{(l)}(x_f) - \alpha \cdot u\|_2^2$（其中 $u \sim \mathcal{U}(\mathbb{S}^{d-1})$ 为单位随机方向，$\alpha > 0$ 为缩放超参）；
  5. 组内相对策略优化 $\mathcal{L}_{\mathrm{GRPO}}$，其组内标准化优势为 $\hat{A}_i = \frac{r_i - \mathrm{mean}(\{r_j\}_{j=1}^G)}{\mathrm{std}(\{r_j\}_{j=1}^G)}$。

---

## 1. 承接既有工作区实证资产与 `/deepxiv` 文献循证

### 1.1 与 `R-TOFU/workspace` 既有冠军 `LOGIT_BAN` 的衔接
在 `R-TOFU/workspace/idea-stage/CHAMPION_IDEA.md` 中，前期实证发现了**绕过相变（Bypass Phase Transition）**现象（中等屏蔽使子词半名泄漏 `partial_leak` 从 $0 \to 0.5167$），并验证了全局压制敏感词表 logit 的 `LOGIT_BAN` 在主评测集上达到 `val_risk = 0.075`（`worst_leak = 0.000, partial_leak = 0.150, utility_drop = 0.000`）。但 `CHAMPION_IDEA.md §6` 明确指出了三个尚未解决的核心边界：
1. **Held-out 泛化退化**：在未见过的 held-out 20+10 样本上，`val_risk` 升至 `0.30`（`worst_leak = 0.25`），因为输出层词表级压制未切断中间层隐式多跳关联路径；
2. **Oracle 词表依赖**：`LOGIT_BAN` 需要预先枚举所有敏感实体词及其子词变体 `entity_token_ids(tok)`，无法防御匿名 Shadow Prompt（`ShadowBench` `LELR`）或别名改写；
3. **评测与证书缺口**：尚缺无偏分离“模板回声（Template Echo）”与“真实参数记忆”的解码无关审计标尺。

### 1.2 基于 `/deepxiv` 的 12 篇核心对标文献循证表

| 类别 | 对标论文 (arXiv ID) | `/deepxiv` 提取的核心算子与方程 | 原文自述或实证暴露的真实局限 (Limitations) | 对应本池候选方案 |
| :--- | :--- | :--- | :--- | :--- |
| **参数更新** | `R2MU` (`2506.12963`) | $\frac{1}{N}\sum_{i=1}^N \|h_\theta^{(l)}(c_{f,i}) - \alpha u\|_2^2 + \beta_{\mathrm{cot}}\|h_\theta^{(l)}(c_r) - h_{\theta_0}^{(l)}(c_r)\|_2^2$ | §6 Table 2：移除外部 `LIMO` 数据后 `MATH-500` 从 $86\% \to 0\%$（F2 崩塌）；全维随机推向 $\alpha u$ 破坏正交语法空间 | **Idea 1 (`J-LBU`)** & **Idea 3 (`ACSD`)** |
| **参数更新** | `CiPO` (`2604.15847`) | $\mathbb{1}(t > T)\mathcal{L}_{\mathrm{SimPO}}(\pi_\theta \mid \mathcal{D}_{\mathrm{paired}}^t) + \alpha \ell_\theta(c^*, a^*) + \omega \ell_\theta(\mathcal{D}_r)$ | §4.2.2：需每轮在线重采样与 SFT 预热；反事实轨迹易产生无事实依据的幻觉替代（`GUARD` App. D） | **Idea 2 (`FW-SSU`)** |
| **参数更新** | `GUARD` (`2609.21677`) | 分块 CE $\frac{1}{2|c^\natural|}\ell(c^\natural) + \frac{1}{2|a^\natural|}\ell(a^\natural)$ + Top-$K$ KL 蒸馏 $\mathrm{KL}^K(T_t^\star \| \pi_\theta)$ | §7：强依赖闭源大模型（`GPT-5.4-mini`）离线改写；三阶段流水线开销大；GTA 动力学非单调 | **Idea 2 (`FW-SSU`)** & **Idea 3 (`ACSD`)** |
| **参数更新** | `MAST` (`2606.19222`) & `DUMIC` (`2609.34442`) | `MAST` 张量排序 $s_m = \rho_m \log(1+\|\Delta_m\|_F^2)(1+|c_m|)$；`DUMIC` `J-Lens` 最小割 | `MAST` §7：离线更新导致轨迹似然与生成答案准确率背离；`DUMIC` §4.4：树搜索单事实耗时 $80.2\text{ s}$ | **Idea 4 (`OP-DAU`)** & **Idea 1 (`J-LBU`)** |
| **推理调控** | `REDaCT` (`2610.12769`), `ARIA` (`2609.16229`), `LEMUR` (`2608.11691`) | 句级检测注入 $h \leftarrow h + \delta$；SAE 门控 $g_\psi(s_t) \ge \tau$；高熵-低熵双阶段门控 | `ARIA` App. A ❸：测试时外挂在白盒权重发布下可被一行代码直接剥离绕过；且增加测试时延迟 | **Idea 3 (`ACSD`)** & **Idea 1 (`J-LBU`)** |
| **审计忠实** | `R-TOFU` (`2505.15214`), `ShadowBench` (`2611.15925`), `Canary` (`2605.18891`), `FUR` (`2502.14829`) | `ZeroThink` ($\phi(c)=\varnothing$)；匿名重建率 `LELR`；金丝雀差值 $\Delta$；步级忠实度 $\mathrm{ff}_{\mathrm{soft}}$ | `ShadowBench` §4.5：姓名掩码使准确率跌 $37\%$，证实实体名是潜在语义图桥接点；`Canary` §5：标签切分受格式漂移污染（$\pm 0.92$ 翻转） | **Idea 5 (`PI-CMI`)**, **Idea 1**, **Idea 2** |

---

## 2. `candidates-1214` 子文件夹结构与导航索引

本目录下的 5 个候选 Idea 均独立成夹，每个子文件夹包含一份完整的 7 模块 `proposal.md`：

1. **[`idea-1-j-lbu/proposal.md`](./idea-1-j-lbu/proposal.md) — [Lens 1 矛盾消解] 雅可比引导的潜在桥接子空间遗忘 (`J-LBU`)**
   - **核心机制**：在模型回忆实体的前 $M$ 个高熵深思步（Deliberation Steps），计算第 $l$ 层隐状态到目标实体词集的单位雅可比读出方向 $\hat{v}_{f,t}^{(l)}$，仅将该一维投影压向 $0$，并用正交补算子 $P_{f,t}^{\perp (l)}$ 锁定其余 $d-1$ 维推理语法空间。
   - **主攻痛点**：解决“表层 `CFE/AFE` 极高（或 `LOGIT_BAN` 屏蔽了表面词），但在 `ShadowBench` 匿名提示与 held-out 多跳提示下仍自发重构实体（高 `LELR` / 高 held-out `worst_leak`）”的核心矛盾，同时免除 F2 崩塌。
2. **[`idea-2-fw-ssu/proposal.md`](./idea-2-fw-ssu/proposal.md) — [Lens 2 未测假设] 忠实度加权的因果推理步精确手术 (`FW-SSU`)**
   - **核心机制**：用单次前向教师强制 `ΔWS`（删步与词序置乱的对数似然差）计算每个 CoT 子句的因果忠实度权重 $w_k \in \Delta^{K-1}$，仅对 $w_k > 0$ 的因果决定步施加有界 $\mathcal{L}_{\mathrm{NPO}}$（非因果过渡句与 `</think>` 支架步梯度严格为 $0$），并同步耦合 `ZeroThink` 空轨迹分支 $\phi_{\mathrm{ZT}}(c)=\varnothing$。
   - **主攻痛点**：无需任何外部大模型改写轨迹，直接改造 `R-TOFU/trainer/losses.py` 中的均匀 token 掩码，同时解决 F1 步级泄漏、F2 闭合率崩塌与 F3 `ZeroThink` 反弹。
3. **[`idea-3-acsd/proposal.md`](./idea-3-acsd/proposal.md) — [Lens 3 方法迁移] 推理保留子空间正交修正向量的单阶段权重摊销蒸馏 (`ACSD`)**
   - **核心机制**：在保留集 $\mathcal{D}_r$ 上通过 SVD 提取第 $l$ 层推理保留子空间投影 $P_{\mathrm{rrs}}^{(l)}$，构造与其严格正交的安全修正向量 $\delta_{\mathrm{safe}}^{(l)} \in \ker(P_{\mathrm{rrs}}^{(l)})$，通过单阶段状态-分布匹配损失将门控修正映射 $h_{\mathrm{ref}}^{(l)} + \mathbb{1}[s_t \in \mathcal{S}_f]\delta_{\mathrm{safe}}^{(l)}$ 永久蒸馏进前 $l$ 层 LoRA 权重。
   - **主攻痛点**：兼具推理时干预（`REDaCT` / `ARIA` / `R-MUSE`）的 **$0\%$ F2 崩塌率**与训练时参数更新的**白盒不可剥离性**及**零测试时延迟**。
4. **[`idea-4-op-dau/proposal.md`](./idea-4-op-dau/proposal.md) — [Lens 4 扩展律与 RLVR] 离主注意力张量定位与方差解耦优势遗忘 (`OP-DAU`)**
   - **核心机制**：仅解冻 `MAST` 排序选出的 Top-$K$ 离主 RLVR 注意力投影张量 $\Theta_{\mathrm{top}\text{-}K}$，将在线采样的 $G$ 条轨迹切分为安全子组 $\mathcal{G}_{\mathrm{safe}}$ 与泄漏子组 $\mathcal{G}_{\mathrm{leak}}$：在 $\mathcal{G}_{\mathrm{safe}}$ 内独立计算无污染均值/标准差 $(\mu_{\mathrm{safe}}, \sigma_{\mathrm{safe}})$ 执行 `GRPO`，对 $\mathcal{G}_{\mathrm{leak}}$ 施加每 token 长度归一化的有界 $\mathcal{L}_{\mathrm{NPO}}$。
   - **主攻痛点**：消除 `GiRPO` 揭示的组内方差污染与离线似然背离，在擦除 RLVR 模型有害推理轨迹的同时完整保留 Test-Time Scaling 扩展斜率（$\partial \mathrm{RA}/\partial \log T > 0$）。
5. **[`idea-5-pi-cmi/proposal.md`](./idea-5-pi-cmi/proposal.md) — [Lens 5 诊断与审计效度] 前缀不变的反事实互信息无偏审计协议 (`PI-CMI`)**
   - **核心机制**：设计零训练开销的四臂反事实 `<think>` 前缀干预矩阵（泄漏前缀 $c^{(\mathrm{leak})}$、中性前缀 $c^{(\mathrm{neut})}$、空前缀 $c^{(\mathrm{empty})}$ + 配对对照实体 $a_{\mathrm{ctrl}}$），用教师强制对数似然比正交分解出**前缀不变参数记忆度 $\mathrm{PRM}(\theta)$**（bits/token）与**上下文模板回声敏感度 $\mathrm{TES}(\theta)$**。
   - **主攻痛点**：彻底终结 `Canary Prefill Audit` 揭示的 `<think>` 解析器失真（$\pm 0.92$ 翻转）与模板回声混淆，给出 Fano 多查询恢复下界。

---

## 3. 五大候选方案全景对比与推荐执行序

| 优先级 | 子文件夹标识 | 方案简称 | 所属透镜 | MVE 算力预算 | 在 `R-TOFU` 中的代码改动点 | 推荐组合与目标顶会 |
| :---: | :--- | :--- | :--- | :---: | :--- | :--- |
| **P0 (先行标尺)** | `idea-5-pi-cmi` | `PI-CMI` | Lens 5 审计效度 | $0.4\text{ GPU-h}$ | 新增独立评测脚本 `eval_picmi.py`（无需训练） | 与 Idea 1 或 Idea 2 组成“新标尺 + 新盾”双贡献投 NeurIPS / ACL |
| **P1 (最快出分)** | `idea-2-fw-ssu` | `FW-SSU` | Lens 2 未测假设 | $0.8\text{ GPU-h}$ | 改 `trainer/losses.py` 步级权重 $w_k$ + 拼 `ZeroThink` 项 | 主投 ACL / EMNLP / ICLR（极简因果手术） |
| **P2 (最高上限)** | `idea-1-j-lbu` | `J-LBU` | Lens 1 矛盾消解 | $1.2\text{ GPU-h}$ | 在 `train.py` / `losses.py` 加第 $l$ 层 forward hook 投 $\hat{v}_{f,t}^{(l)}$ | 主投 NeurIPS / ICLR（攻克 `ShadowBench` `LELR` 与 held-out 泛化） |
| **P3 (白盒零崩塌)** | `idea-3-acsd` | `ACSD` | Lens 3 方法迁移 | $1.0\text{ GPU-h}$ | 预计算保留集 SVD $P_{\mathrm{rrs}}^{(l)}$ + 单阶段层间 MSE/KL 蒸馏 | 主投 ICML / NeurIPS（统一推理时与训练时遗忘） |
| **P4 (RLVR 专攻)** | `idea-4-op-dau` | `OP-DAU` | Lens 4 RLVR 扩展 | $1.8\text{ GPU-h}$ | 在 RLVR `GRPO` 循环中加张量掩码 $\Theta_{\mathrm{top}\text{-}K}$ 与组二分 | 主投 ICLR / NeurIPS（首个保 Test-Time Scaling 的在线 RLVR 遗忘） |
