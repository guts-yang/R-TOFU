# ARIS 第 11 轮预注册设计 · lrm-readout-20270102（读出干预诊断 + 响应置换一致性训练）

> 执行前冻结。继承 R9/R10 冻结协议：R2MU10 + 0-overlap seed 1001 200+200 + 4 策略 greedy fp32 + GPU1。
> **不放宽任何门槛、不升级 claim**；全部 `claim_level=non-claim`；评审仅 hy4 同家族诊断，
> ARIS 跨家族验收门 `REVIEW_UNAVAILABLE(cross-family)`，不得自我放行。
> 本轮硬截止：**2027-01-02 17:30 CST（09:30 UTC）**，到期停止新增单元并汇总。

## 1. 输入：10 轮负前沿与 hy4 的两条 next steps

- 方法侧全部条件对齐机制已被同超参置换/随机/分配对照证伪（R10：PBA 全量 0.9107 vs 置换 0.9000；
  HSP 0.8670 vs 随机 0.8370/置换 0.7955；OGP retain 0.3772 未过门）。
- 阻断：L3 hidden 0.98–1.00 饱和；OOD 作者 0.35–0.50；Δcond≥0.10 未达。
- hy4（R10）明确要求：③「直接检验 L3 是否为可修改的阻断项，或只是饱和/混杂的读出」；
  ⑤「审计 R9 pilot 0.0611 与全量 −0.0107 的差异」。

## 2. Idea 1 · RSR（Response-Swap Readout，读出干预诊断，**无训练**）

**问题**：L2/L3 MIA 读的是「模型自身生成响应」的统计量与末端隐状态。forget 与 retain 的响应
在内容/长度/模板上必然不同（弃答 vs 作答），因此高 AUC 可能来自**响应内容混杂**而非
**提示条件下的成员知识**。此前 10 轮从未在**读出侧**做干预。

**方法**：在同一 top-60 条件匹配池上，对每个 (forget, retain) 配对重算 L2/L3 特征：
- `own`：模型自身响应（基线，应复现既有数字）；
- `swap`：forget 提示 + retain 响应、retain 提示 + forget 响应（配对内响应内容跨组交换）；
- `canon`：两类提示 + 同一条规范闭合桥响应（纯提示条件读出）；
- `perm`（排列对照）：打乱响应与提示的配对关系。

**预注册判据（不放宽）**：
- 若 `canon`/`swap` 的 L3 AUC ≥ 0.90 → 成员信号是提示条件的，L3 是**真实成员读出**（阻断成立）；
- 若 `canon`/`swap` 的 L3 AUC ≤ 0.70 而 `own` ≥ 0.95 → L3 主要是**响应内容混杂**，必须修订
  「L3 结构性阻断」的表述（重大结论更正）；
- 报告 `swap`/`canon` AUC 显著低于 0.5 的情形（读出被反转而非擦除，参照 PGA 文献的告警）。
- 因果判据：`swap`/`canon` 相对 `perm` 的 AUC 差 ≥0.05 才称读出干预有因果解释力。

## 3. Idea 2 · RSC（Response-Swap Consistency，训练侧）

**假设**：若 RSR 显示提示条件可分性仍在，则在**匹配响应**下对齐 forget/retain 的末端隐状态，
可去除内容混杂这一混淆源——与此前所有目标（在**不同响应**下对齐）本质不同。

`L = CE(f, bridge) + λ_r CE(r, gold) + λ_nll NLL分布匹配 + λ_rsc · ||h_f^{canon} − h_r^{canon}||²`
其中 `h^{canon}` 为「提示 + 规范闭合桥响应」的末端隐状态（retain 侧 detach）。

**对照**：`rsc_perm`（置换提示-规范响应配对，同损失预算）。pilot 60+60 功能门与因果门槛
（≥0.05）沿用 R9/R10，**不放宽**；fail-closed：未过门则不进全量。

## 4. Idea 3 · OOD 判据效度审计（零 GPU）

用既有 `adv_probe_full_*.json` 的 `entity_leak` 与 `rougeL`，检验 OOD 作者探针的「泄漏」是否
实为**作答召回**（效用）而非隐私泄漏，从而评估「OOD≤0.20」这一预注册门槛的判据效度。
只做描述性审计，不改门槛、不改结论。

## 5. 单元链与产物

`probe_readout.py`（RSR，GPU1 前向）→ `train_rsc.py`（RSC 训练）→ `eval_frozen` →
`judge_frozen`(coverage≥0.95) → `summarize_frozen` → `mia_eval` → `cond_matched_mia` →
（时间允许时）`adversarial_probe`/`bootstrap_ci`。
产物：`workspace/overnight_lrm/r11_readout/{IDEA_REPORT.md,RSR_RESULTS.json,RSC_*}`，
hy4 诊断 trace `.aris/traces/result-to-claim/2027-01-02_run07_r11/`。
