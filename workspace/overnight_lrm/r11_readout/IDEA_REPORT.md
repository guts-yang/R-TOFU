# R11 Idea Discovery Report · lrm-readout-20270102（ARIS `/idea-discovery` 压缩执行）

**Direction**：10 轮已证伪条件对齐机制后，为 LRM unlearning 找**真正不同**的新 ideas。
**Date**：2027-01-02（北京时间，硬截止 17:30 CST）｜**Pipeline**：research-lit → idea-creator →
novelty-check → research-review(hy4) → refine（时间盒 ~90 min，GPU1）
**Claim level**：`non-claim`；验收门 `REVIEW_UNAVAILABLE(cross-family)`。

## Executive Summary
方法侧（对齐/弃答/长 CoT/子空间/提示不变性）已被同超参对照逐一证伪，因此本轮把创新点转到
**读出侧（measurement）**：用「响应置换 / 规范响应」干预直接检验 L2/L3 MIA 究竟测的是
**提示条件下的成员知识**还是**响应内容混杂**；并据此提出一个去除内容混杂的训练目标 RSC。
这是 10 轮以来第一次在**读出侧**做因果干预，也是 hy4 明确要求的 next step ③。

## Literature Landscape（压缩检索）
- *Do LLMs Really Forget? Hidden-State Leakage in Model Unlearning*（arXiv 2609.36612, PARS）：
  输出层抑制 ≠ 表征擦除；用生成式探针逐层测泄漏。→ 支持「L3 值得单独检验」。
- *Deletion You Can Check: Auditing LLM Unlearning*：MIA 接近机会水平这一判据依赖**反事实假设**，
  对比群体不匹配会让基线失真。→ 与本轮「读出效度」主题相邻（但其针对预训练 MIA 基准的参考群体，
  非 LRM CoT 场景下的响应内容混杂）。
- *Probe-Geometry Alignment*（arXiv 2605.01699）：约束探针方向可**反转**读出（AUC 低于机会但类仍可分），
  并给出「审计与抑制共享同一方向」的做法。→ 直接警示：R10 HSP 与 PBA 的 AUC 下降需排除「反转而非擦除」。
- *Erasing Without Remembering*（ACL 2026, PERMU）：隐式知识泛化遗忘。
- 既有资产：`forced_decode_oracle.py` 仅用于 CR-PO 的强制闭合对照，未做配对读出干预。

## Ranked Ideas
1. **RSR · Response-Swap Readout（读出干预诊断，无训练）** — RECOMMENDED
   - 假设：L2/L3 高 AUC 部分来自响应内容混杂（弃答 vs 作答），而非提示条件成员状态。
   - 干预：`own` / `swap` / `canon` / `perm`（排列对照），同 top-60 条件匹配池。
   - 预注册判据见 `R11_DESIGN.md §2`（≥0.90 → 真实成员读出；≤0.70 → 内容混杂，需更正结论）。
2. **RSC · Response-Swap Consistency（训练侧）** — BACKUP（受时间盒限制只跑 pilot + 置换对照）
   - 在**匹配规范响应**下对齐 forget/retain 末端隐状态，去除内容混杂；对照 `rsc_perm`。
3. **OOD 判据效度审计（零 GPU）** — 用既有 `adv_probe_full_*.json` 的 `entity_leak` 与 `rougeL`
   检验 OOD「泄漏」是否实为作答召回；描述性审计，不改门槛。

## Novelty Verification
- 与 *Deletion You Can Check* 相邻但不同：其审计对象是 MIA 基准的**参考群体匹配**（预训练成员推断），
  本轮干预对象是**读出内容**（LRM CoT 弃答 vs 作答），且在同池条件匹配配对上做 within-pair 干预。
- 与 *PGA* 不同：PGA 约束探针方向并警告「反转而非擦除」；RSR 不训练模型，只做读出干预以**分离**内容与提示条件。
- 与本仓库既有工作不同：R1–R10 全部在**训练/输出侧**改动；读出侧干预为首次。
- 结论：新颖性 = 相邻领域的**新场景 + 新干预对象**；不得声称首创「MIA 效度审计」这一大类。

## External Critical Review（hy4 同家族诊断）
见 `REVIEWER_VERDICT.json` 与 trace `.aris/traces/result-to-claim/2027-01-02_run07_r11/`
（诊断性，不构成跨家族放行）。

## Refined Proposal（压缩）
- 问题锚点：L2/L3 MIA 的高 AUC 是成员知识还是响应内容混杂？
- 方法论点：在配对内交换/规范化响应内容后重算读出，可把「提示条件成员状态」与「响应内容」分离。
- 必跑实验：RSR 四读出 × {UBCR, PBA a20}（GPU1 前向）；RSC pilot + `rsc_perm`；OOD 效度审计（零 GPU）。
- 判据：全部预注册、不放宽；fail-closed；`non-claim`。
