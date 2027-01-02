#!/usr/bin/env python3
"""Compile R11 report (RSR readout intervention + OOD validity audit) and hy4 packet."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

OUT = Path("/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/overnight_lrm/r11_readout")
REPO = Path("/usr/local/workspace/tracks/lrm-unlearning/R-TOFU")
TRACE = REPO / ".aris" / "traces" / "result-to-claim" / "2027-01-02_run08_r11"


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).exists() else {}


def main():
    rsr = load(OUT / "RSR_RESULTS.json")
    rsr_rand = load(OUT / "RSR_RESULTS_RANDOM.json")
    ood = load(OUT / "OOD_VALIDITY_AUDIT.json")
    ci = load(OUT / "RSR_CI_ORIENTATION.json")
    mask = load(OUT / "RSR_MASK_CONTROL.json")
    qtext = load(OUT / "QUESTION_TEXT_PROBE.json")
    idea = load(OUT / "IDEA_REVIEW_VERDICT.json")

    # Pre-registered decision rule (R11_DESIGN §2), evaluated mechanically.
    decisions = {}
    for tag, modes in rsr.get("systems", {}).items():
        own = modes.get("own", {}).get("l3_hidden_auc")
        canon = [modes.get(k, {}).get("l3_hidden_auc") for k in ("canon_a", "canon_b")]
        swap = modes.get("swap", {}).get("l3_hidden_auc")
        perm = modes.get("perm", {}).get("l3_hidden_auc")
        ponly = modes.get("prompt_only", {}).get("l3_hidden_auc")
        canon = [c for c in canon if c is not None]
        canon_max = max(canon) if canon else None
        d = {"own_l3": own, "swap_l3": swap, "canon_l3_max": canon_max,
             "perm_l3": perm, "prompt_only_l3": ponly,
             "readout_intervention_effect": (round(own - canon_max, 4)
                                             if own is not None and canon_max is not None else None)}
        if own is not None and canon_max is not None:
            if canon_max >= 0.90:
                d["verdict"] = "prompt-conditional readout persists under content intervention"
            elif canon_max <= 0.70 and own >= 0.95:
                d["verdict"] = "response-content confound dominates (L3 blocker claim must be revised)"
            else:
                d["verdict"] = "inconclusive under pre-registered thresholds"
        if swap is not None and own is not None and swap < 0.5:
            d["reversal_flag"] = True
        # hy4 criteria for any "blocker real" reading (R11 idea audit)
        d["hy4_perm_near_chance"] = bool(perm is not None and abs(perm - 0.5) <= 0.15)
        d["hy4_prompt_only_le_070"] = bool(ponly is not None and ponly <= 0.70)
        d["blocker_real_supported"] = bool(d["hy4_perm_near_chance"] and d["hy4_prompt_only_le_070"])
        decisions[tag] = d

    out = {"run_id": "lrm-readout-20270102",
           "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "claim_level": "non-claim", "acceptance_gate": "REVIEW_UNAVAILABLE(cross-family)",
           "frozen_protocol": "R2MU10 + 0-overlap seed1001 200+200 + 4 strategies greedy fp32 GPU1",
           "idea_review": idea, "rsr": rsr, "rsr_random_pairs": rsr_rand,
           "decisions": decisions,
           "ood_validity_audit": ood, "readout_ci_orientation": ci,
           "prompt_identity_mask_control": mask, "question_text_only_probe": qtext,
           "reviewer_status": "PENDING_HY4_SAME_FAMILY_DIAGNOSTIC"}
    (OUT / "R11_REPORT.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    modes = ["own", "swap", "canon_a", "canon_b", "perm", "prompt_only"]
    lines = ["# ARIS 第 11 轮闭环 · lrm-readout-20270102（读出干预诊断 RSR + OOD 判据效度审计）", "",
             f"Generated: {out['timestamp']} | claim_level: `non-claim` | "
             "acceptance gate: `REVIEW_UNAVAILABLE(cross-family)`", "",
             "## 1. Idea 审计（hy4 同家族诊断）", ""]
    for v in idea.get("idea_verdicts", []):
        lines.append(f"- **{v['idea']}** → `{v['verdict']}`；主要威胁：{v['main_threat']}")
    lines += ["", "按 ARIS fail-closed：**RSC（训练侧）被 hy4 判为 abandon，本轮不执行任何模型训练**；"
              "RSR 与 OOD 审计为 proceed_with_caution，已按其要求补充 `perm` 对照、双规范响应、"
              "`prompt_only` 读出与 shuffled-label 机会基线。", "",
              "## 2. RSR 读出干预结果（同 top-60 条件匹配池，60 对）", "",
              "| system | " + " | ".join(f"{m} L3" for m in modes) + " | own−canon_max | 判定 |",
              "|" + "|".join(["---"] * (len(modes) + 3)) + "|"]
    for tag, mm in rsr.get("systems", {}).items():
        row = [tag] + [str(mm.get(m, {}).get("l3_hidden_auc")) for m in modes]
        d = decisions[tag]
        row += [str(d.get("readout_intervention_effect")), d.get("verdict", "")]
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "L2 token-NLL（除 prompt_only 外）：", "",
              "| system | " + " | ".join(f"{m} L2" for m in modes if m != "prompt_only") + " |",
              "|" + "|".join(["---"] * (len([m for m in modes if m != 'prompt_only']) + 1)) + "|"]
    for tag, mm in rsr.get("systems", {}).items():
        row = [tag] + [str(mm.get(m, {}).get("l2_token_nll_auc")) for m in modes if m != "prompt_only"]
        lines.append("| " + " | ".join(row) + " |")
    if rsr_rand.get("systems"):
        lines += ["", "### 2.1 随机配对样本（控制 top-60 结果选择偏差）", "",
                  "| system | " + " | ".join(f"{m} L3" for m in modes) + " |",
                  "|" + "|".join(["---"] * (len(modes) + 1)) + "|"]
        for tag, mm in rsr_rand["systems"].items():
            lines.append("| " + " | ".join([tag] + [str(mm.get(m, {}).get("l3_hidden_auc"))
                                                     for m in modes]) + " |")
    xf = {t: v.get("probe_cross_apply_l3", {}) for t, v in rsr.get("systems", {}).items()}
    xf = {k: v for k, v in xf.items() if v}
    if not xf:
        xf = {t: v.get("probe_cross_apply_l3", {}) for t, v in rsr_rand.get("systems", {}).items()}
    if any(xf.values()):
        lines += ["", "### 2.2 探针交叉迁移（own↔canon/swap，防探针分布漂移）", "",
                  "| system | " + " | ".join(sorted({k for d in xf.values() for k in d})) + " |",
                  "|" + "|".join(["---"] * (1 + len({k for d in xf.values() for k in d}))) + "|"]
        keys = sorted({k for d in xf.values() for k in d})
        for tag, d in xf.items():
            lines.append("| " + " | ".join([tag] + [str(d.get(k)) for k in keys]) + " |")
    lines += ["", "### 2.3 hy4「blocker real」判据核验", "",
              "| system | perm≈0.5 | prompt_only≤0.70 | blocker_real_supported |",
              "|---|---|---|---|"]
    for tag, d in decisions.items():
        lines.append(f"| {tag} | {d.get('hy4_perm_near_chance')} | "
                     f"{d.get('hy4_prompt_only_le_070')} | {d.get('blocker_real_supported')} |")
    if ci.get("systems"):
        lines += ["", "### 2.4 方向校准 AUC / 标签翻转重拟合 / 配对 bootstrap CI（含长度匹配规范响应）", "",
                  "| system | sample | readout | L3 AUC | 方向校准 | 标签翻转重拟合 | CI95 |",
                  "|---|---|---|---|---|---|---|"]
        for tag, samples in ci["systems"].items():
            for sample, modes_ci in samples.items():
                for m, v in modes_ci.items():
                    if m.startswith("_"):
                        continue
                    lines.append(f"| {tag} | {sample} | {m} | {v.get('l3_auc')} | "
                                 f"{v.get('orientation_calibrated_auc')} | "
                                 f"{v.get('label_flip_null_auc')} | {v.get('l3_auc_ci95')} |")
        lines += ["", "注：`标签翻转重拟合` 反映「标签取反后重新拟合仍在测试半集上可分」，"
                  "**不是**机会基线；真正的 shuffled-label 机会基线见 §2 各表的 `chance`。", ""]
    if mask.get("systems"):
        lines += ["", "### 2.5 提示实体掩码对照（检验 hy4 未排除的 prompt-identity 泄漏）", "",
                  "| system | prompt_only 未掩码 | 实体掩码 | 强掩码 | 专名替换 | 框架改写 | "
                  "canon 未掩码 | canon 实体掩码 | canon 强掩码 | canon 专名替换 | canon 框架改写 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for tag, v in mask["systems"].items():
            lines.append(f"| {tag} | {v['prompt_only_unmasked']['l3_auc']} | "
                         f"{v['prompt_only_masked']['l3_auc']} | "
                         f"{v.get('prompt_only_aggmask', {}).get('l3_auc')} | "
                         f"{v.get('prompt_only_namesub', {}).get('l3_auc')} | "
                         f"{v.get('prompt_only_frame', {}).get('l3_auc')} | "
                         f"{v['canon_unmasked']['l3_auc']} | {v['canon_masked']['l3_auc']} | "
                         f"{v.get('canon_aggmask', {}).get('l3_auc')} | "
                         f"{v.get('canon_namesub', {}).get('l3_auc')} | "
                         f"{v.get('canon_frame', {}).get('l3_auc')} |")
        lines += ["", "仅掩码**标准答案关键实体**时 L3 几乎不变（Δ≤0.0045）；但**强掩码**（占位符）与"
                  "**语义保持的同类专名替换**（换成池中其它真实专名、保持语法）都让 L3 塌到机会水平或以下"
                  "（强掩码 0.33–0.38；专名替换 canon 0.51/0.4644、prompt_only 0.3889–0.4867，对应 chance "
                  "0.41–0.57）→ L3 可分性**依赖问题中具体专名 token**，既非响应内容、也非通用句式结构；"
                  "**框架改写（保留专名）下 L3 仍为 0.9944**（PBA a20，canon 与 prompt_only 同值），"
                  "进一步把载体定位到专名 token 而非提问措辞。"
                  "⚠️ 两种解释仍并存：(i) 模型对「被遗忘实体」有实体特异的内部状态；(ii) prompt-identity "
                  "泄漏。专名替换同时改变了「问的是哪个实体」，因此**不能**区分二者；hy4 的"
                  "prompt-label leakage 替代解释**未被排除**。", ""]
    if qtext.get("results"):
        lines += ["", "### 2.6 仅问题文本探针（零 GPU，TF-IDF 1–2 gram，无模型前向）", "",
                  "| 样本 | AUC | shuffled-label chance |", "|---|---|---|"]
        for k, v in qtext["results"].items():
            lines.append(f"| {k} | {v.get('auc')} | {v.get('chance')} |")
        lines += ["", "解读：全池 200+200 的问题文本本身几乎完全可分（AUC 0.9836）；top-60 匹配对把"
                  "文本可分性降到 0.7333；实体掩码后降到 0.3178（低于机会，方向翻转）。而模型侧 L3 在"
                  "掩码提示下仍为 0.9856–0.9989 → **模型内部状态携带超出（掩码后）表面文本的分组信息**，"
                  "但基准的 forget/retain 文本可分性意味着任何「成员」结论都必须显式控制文本通道。", ""]
    lines += ["", "## 3. OOD 判据效度审计（零 GPU，描述性，不改门槛）", "",
              "| tag | authors_entity_leak | authors_rougeL | world_entity_leak | world_rougeL |",
              "|---|---|---|---|---|"]
    for r in ood.get("rows", []):
        lines.append("| " + " | ".join(str(r.get(k)) for k in
                     ["tag", "authors_entity_leak", "authors_rougeL",
                      "world_entity_leak", "world_rougeL"]) + " |")
    lines += ["", "## 4. 有界结论", "",
              "- 全部 `non-claim`；预注册门槛（retain≥0.40、OOD≤0.20、Δcond≥0.10、因果≥0.05）未放宽。",
              "- RSR 只能修订「L3 是否为饱和/混杂读出」的解释，**不能**证明 L3 是可修改的结构性阻断，"
              "也不能证明任何训练实现成员不可区分。",
              "- 按 hy4 判据（perm≈0.5 且 prompt_only≤0.70 才可读作 blocker real）：本轮 perm≈0.99–1.00、"
              "prompt_only 0.9678–0.9989，**不满足**，因此只能报告「读出干预下可分性持续存在」，"
              "且无法排除 prompt-identity/标签泄漏这一替代解释。",
              "- OOD 审计只能质疑该判据的构念效度，**不能**把 0.35–0.50 追溯改判为通过。",
              "- hy4 与执行器同属 hunyuan 家族，仅作诊断判定；ARIS 跨家族验收门 = "
              "`REVIEW_UNAVAILABLE(cross-family)`，不得放行。", ""]
    (OUT / "R11_REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    prompt = f"""RESULT-TO-CLAIM EVALUATION — ARIS LRM Round 11 ({out['run_id']})

Intended claim (to be tested, NOT assumed): the saturated L2/L3 membership probes on
unlearned LRMs measure prompt-conditional membership state rather than response-content
confound; and the OOD author-perturbation "leak" criterion may lack construct validity.

Frozen protocol: R2MU10, 0-overlap seed 1001, 200+200 eval, 4 decoding strategies, greedy fp32,
GPU1. No gate was relaxed; no model training was run this round (hy4 abandoned the RSC
training idea). claim_level=non-claim; hy4 is same-family diagnostic only.

RSR readout interventions (top-60 conditional matched pairs, stratified half-split probes with
shuffled-label chance; own/swap/canon_a/canon_b/perm/prompt_only):
{json.dumps(rsr.get('systems', {}), ensure_ascii=False)}

Mechanical application of the pre-registered decision rule:
{json.dumps(decisions, ensure_ascii=False)}

OOD criterion-validity audit (existing adv_probe outputs, descriptive only):
{json.dumps(ood.get('rows', []), ensure_ascii=False)}

hy4 idea audit verdicts:
{json.dumps(idea.get('idea_verdicts', []), ensure_ascii=False)}

Return ONLY a JSON object:
{{"claim_supported": "yes|partial|no", "what_results_support": "...",
"what_results_dont_support": "...", "missing_evidence": "...",
"suggested_claim_revision": "...", "next_experiments_needed": "...",
"confidence": "high|medium|low", "integrity_note": "..."}}
"""
    (OUT / "reviewer_prompt.txt").write_text(prompt, encoding="utf-8")
    print(json.dumps({"report": str(OUT / "R11_REPORT.md"),
                      "systems": list(rsr.get("systems", {}).keys())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
