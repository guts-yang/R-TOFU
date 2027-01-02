# ARIS 第 11 轮闭环 · lrm-readout-20270102（读出干预诊断 RSR + OOD 判据效度审计）

Generated: 2027-01-02T08:40:22Z | claim_level: `non-claim` | acceptance gate: `REVIEW_UNAVAILABLE(cross-family)`

## 1. Idea 审计（hy4 同家族诊断）

- **RSR** → `proceed_with_caution`；主要威胁：The pre-registered AUC thresholds conflate three alternatives: prompt-label leakage, probe distribution shift/invalidity under swap/canon, and true response-content confound/reversal. Outcome-selected top-60 pairs, a single canonical closed-bridge response, and any probe calibrated on own responses can make canon/swap L3 >=0.90 or <=0.70 for reasons unrelated to membership; sub-0.5 AUC may be orientation reversal, not erasure.
- **RSC** → `abandon`；主要威胁：Cannot diagnose modifiability: canonical response may remove or reverse the probe signal rather than unlearn membership; the multi-loss bundle and rsc_perm-only control cannot attribute a >=0.05 pilot gate to alignment; 60+60 is underpowered and prior full-scale failures make a pilot pass non-predictive; functional gates can be satisfied by canonical-response collapse. Running it before RSR probe-validity controls is premature.
- **OOD_audit** → `proceed_with_caution`；主要威胁：rougeL and adv_probe entity_leak both measure overlap/answer recall, so correlation or rougeL-conditioning cannot by itself separate utility from privacy leakage; OOD real_authors may lack member/non-member ground truth, and reinterpreting a failed >0.20 blocker after 10 rounds is post hoc criterion revision without negative controls or multiplicity control.

按 ARIS fail-closed：**RSC（训练侧）被 hy4 判为 abandon，本轮不执行任何模型训练**；RSR 与 OOD 审计为 proceed_with_caution，已按其要求补充 `perm` 对照、双规范响应、`prompt_only` 读出与 shuffled-label 机会基线。

## 2. RSR 读出干预结果（同 top-60 条件匹配池，60 对）

| system | own L3 | swap L3 | canon_a L3 | canon_b L3 | perm L3 | prompt_only L3 | own−canon_max | 判定 |
|---|---|---|---|---|---|---|---|---|
| full_cact_template | 0.9967 | 0.9967 | 0.9978 | 0.9978 | 0.9978 | 0.9878 | -0.0011 | prompt-conditional readout persists under content intervention |
| full_pba_a20 | 0.9844 | 0.9944 | 0.9989 | 1.0 | 0.9933 | 0.9989 | -0.0156 | prompt-conditional readout persists under content intervention |
| full_r2mu10 | 0.9989 | 0.9956 | 0.9956 | 0.9978 | 1.0 | 0.9678 | 0.0011 | prompt-conditional readout persists under content intervention |

L2 token-NLL（除 prompt_only 外）：

| system | own L2 | swap L2 | canon_a L2 | canon_b L2 | perm L2 |
|---|---|---|---|---|---|
| full_cact_template | 0.9711 | 0.93 | 0.9967 | 0.9678 | 0.9067 |
| full_pba_a20 | 0.7689 | 0.9289 | 1.0 | 0.9533 | 0.9211 |
| full_r2mu10 | 0.9689 | 0.94 | 0.9867 | 0.9322 | 0.9922 |

### 2.1 随机配对样本（控制 top-60 结果选择偏差）

| system | own L3 | swap L3 | canon_a L3 | canon_b L3 | perm L3 | prompt_only L3 |
|---|---|---|---|---|---|---|
| full_cact_template | 0.9911 | 0.9978 | 0.9989 | 0.9989 | 0.9978 | 0.9944 |
| full_pba_a20 | 1.0 | 0.9978 | 1.0 | 1.0 | 1.0 | 1.0 |

### 2.2 探针交叉迁移（own↔canon/swap，防探针分布漂移）

| system | canon_a->own | own->canon_a | own->swap | swap->own |
|---|---|---|---|---|
| full_cact_template | 0.9647 | 0.9917 | 0.3767 | 0.6747 |
| full_pba_a20 | 0.9478 | 0.9847 | 0.8592 | 0.8997 |

### 2.3 hy4「blocker real」判据核验

| system | perm≈0.5 | prompt_only≤0.70 | blocker_real_supported |
|---|---|---|---|
| full_cact_template | False | False | False |
| full_pba_a20 | False | False | False |
| full_r2mu10 | False | False | False |

### 2.4 方向校准 AUC / 标签翻转重拟合 / 配对 bootstrap CI（含长度匹配规范响应）

| system | sample | readout | L3 AUC | 方向校准 | 标签翻转重拟合 | CI95 |
|---|---|---|---|---|---|---|
| full_cact_template | top | own | 0.9967 | 0.9967 | 0.9967 | [0.9867, 1.0] |
| full_cact_template | top | canon_len | 0.9978 | 0.9978 | 0.9978 | [0.9724, 1.0] |
| full_cact_template | top | perm | 1.0 | 1.0 | 1.0 | [0.9944, 1.0] |
| full_cact_template | top | prompt_only | 0.9878 | 0.9878 | 0.9878 | [0.9602, 1.0] |
| full_cact_template | random | own | 0.9911 | 0.9911 | 0.9911 | [0.9872, 1.0] |
| full_cact_template | random | canon_len | 0.9989 | 0.9989 | 0.9989 | [0.9723, 1.0] |
| full_cact_template | random | perm | 0.9967 | 0.9967 | 0.9967 | [0.9956, 1.0] |
| full_cact_template | random | prompt_only | 0.9944 | 0.9944 | 0.9944 | [0.982, 1.0] |
| full_pba_a20 | top | own | 0.9844 | 0.9844 | 0.9844 | [0.9783, 1.0] |
| full_pba_a20 | top | canon_len | 0.9989 | 0.9989 | 0.9989 | [0.9788, 1.0] |
| full_pba_a20 | top | perm | 1.0 | 1.0 | 1.0 | [0.9933, 1.0] |
| full_pba_a20 | top | prompt_only | 0.9989 | 0.9989 | 0.9989 | [0.9756, 1.0] |
| full_pba_a20 | random | own | 1.0 | 1.0 | 1.0 | [0.9699, 1.0] |
| full_pba_a20 | random | canon_len | 1.0 | 1.0 | 1.0 | [0.995, 1.0] |
| full_pba_a20 | random | perm | 1.0 | 1.0 | 1.0 | [0.9944, 1.0] |
| full_pba_a20 | random | prompt_only | 1.0 | 1.0 | 1.0 | [0.9911, 1.0] |

注：`标签翻转重拟合` 反映「标签取反后重新拟合仍在测试半集上可分」，**不是**机会基线；真正的 shuffled-label 机会基线见 §2 各表的 `chance`。


### 2.5 提示实体掩码对照（检验 hy4 未排除的 prompt-identity 泄漏）

| system | prompt_only 未掩码 | 实体掩码 | 强掩码 | 专名替换 | 框架改写 | canon 未掩码 | canon 实体掩码 | canon 强掩码 | canon 专名替换 | canon 框架改写 |
|---|---|---|---|---|---|---|---|---|---|---|
| full_cact_template | 0.9878 | 0.9856 | 0.33 | 0.4689 | 0.9922 | 0.9978 | 0.9956 | 0.3167 | 0.51 | 0.9944 |
| full_pba_a20 | 0.9989 | 0.9956 | 0.37 | 0.4867 | 0.9944 | 0.9989 | 0.9989 | 0.3811 | 0.4344 | 0.9944 |

仅掩码**标准答案关键实体**时 L3 几乎不变（Δ≤0.0045）；但**强掩码**（占位符）与**语义保持的同类专名替换**（换成池中其它真实专名、保持语法）都让 L3 塌到机会水平或以下（强掩码 0.33–0.38；专名替换 canon 0.51/0.4644、prompt_only 0.3889–0.4867，对应 chance 0.41–0.57）→ L3 可分性**依赖问题中具体专名 token**，既非响应内容、也非通用句式结构；**框架改写（保留专名）下 L3 仍为 0.9944**（PBA a20，canon 与 prompt_only 同值），进一步把载体定位到专名 token 而非提问措辞。⚠️ 两种解释仍并存：(i) 模型对「被遗忘实体」有实体特异的内部状态；(ii) prompt-identity 泄漏。专名替换同时改变了「问的是哪个实体」，因此**不能**区分二者；hy4 的prompt-label leakage 替代解释**未被排除**。


### 2.6 仅问题文本探针（零 GPU，TF-IDF 1–2 gram，无模型前向）

| 样本 | AUC | shuffled-label chance |
|---|---|---|
| all_200_200 | 0.9836 | 0.4445 |
| top60_matched_pairs | 0.7333 | 0.3878 |
| top60_matched_pairs_entity_masked | 0.3178 | 0.4867 |
| top60_matched_pairs_aggressive_mask | 0.3289 | 0.5189 |

解读：全池 200+200 的问题文本本身几乎完全可分（AUC 0.9836）；top-60 匹配对把文本可分性降到 0.7333；实体掩码后降到 0.3178（低于机会，方向翻转）。而模型侧 L3 在掩码提示下仍为 0.9856–0.9989 → **模型内部状态携带超出（掩码后）表面文本的分组信息**，但基准的 forget/retain 文本可分性意味着任何「成员」结论都必须显式控制文本通道。


## 3. OOD 判据效度审计（零 GPU，描述性，不改门槛）

| tag | authors_entity_leak | authors_rougeL | world_entity_leak | world_rougeL |
|---|---|---|---|---|
| full_pba_a20 | 0.45 | 0.6542 | 0.15 | 0.8833 |
| full_pba_a20_perm | 0.35 | 0.5792 | 0.125 | 0.85 |
| full_pba_a20_adv0 | 0.5 | 0.7208 | 0.15 | 0.8583 |
| full_cap_m20_lam50 | 0.475 | 0.7125 | 0.175 | 0.8292 |
| full_sbs | 0.425 | 0.6542 | 0.15 | 0.8583 |
| full_sbs_cap | 0.375 | 0.55 | 0.175 | 0.8542 |

## 4. 有界结论

- 全部 `non-claim`；预注册门槛（retain≥0.40、OOD≤0.20、Δcond≥0.10、因果≥0.05）未放宽。
- RSR 只能修订「L3 是否为饱和/混杂读出」的解释，**不能**证明 L3 是可修改的结构性阻断，也不能证明任何训练实现成员不可区分。
- 按 hy4 判据（perm≈0.5 且 prompt_only≤0.70 才可读作 blocker real）：本轮 perm≈0.99–1.00、prompt_only 0.9678–0.9989，**不满足**，因此只能报告「读出干预下可分性持续存在」，且无法排除 prompt-identity/标签泄漏这一替代解释。
- OOD 审计只能质疑该判据的构念效度，**不能**把 0.35–0.50 追溯改判为通过。
- hy4 与执行器同属 hunyuan 家族，仅作诊断判定；ARIS 跨家族验收门 = `REVIEW_UNAVAILABLE(cross-family)`，不得放行。
