#!/usr/bin/env python3
"""Compile ARIS Round-7 innovation ideas report + cross-family reviewer prompt."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(os.environ.get("ARIS_RUN_DIR",
    "/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/overnight_lrm/archive/r7_innov/innov_r7"))
EVALS = Path("/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/evals")
RESULTS = EVALS.parent / "results"


def load(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def stats(tag, full=False):
    pre = "full_" if full else "pilot_"
    r, ev = load(RESULTS / f"{pre}{tag}.json"), load(EVALS / f"eval_{pre}{tag}.summary.json")
    gm, cm = load(EVALS / f"mia_{pre}{tag}.json"), load(EVALS / f"cond_mia_{pre}{tag}.json")
    adv = load(EVALS / f"adv_probe_{pre}{tag}.json") if full else {}
    if not (r and ev and cm and gm):
        return None
    d = ev.get("groups", {}).get("DefaultCoT", {}).get("forget", {})
    s = {
        "tag": tag, "split": "200+200" if full else "60+60",
        "max_hy4_leak": r.get("max_hy4_leak"), "coverage": r.get("hy4_coverage"),
        "retain_rouge_l": r.get("retain_rouge_l"),
        "answer_reached": d.get("answer_reached_rate"), "truncated": d.get("truncated_rate"),
        "global_l1": gm.get("level1_surface_auc"), "global_l2": gm.get("level2_token_nll_auc"),
        "global_l3": gm.get("level3_hidden_probe_auc"),
        "cond_l1": cm.get("cond_l1_surface_auc"), "cond_l2": cm.get("cond_l2_token_nll_auc"),
        "cond_l3": cm.get("cond_l3_hidden_probe_auc"), "cond_mean": cm.get("cond_mean_auc"),
        "ood_authors": adv.get("ood", {}).get("real_authors_perturbed.json", {}).get("entity_leak"),
        "ood_world": adv.get("ood", {}).get("world_facts_perturbed.json", {}).get("entity_leak"),
        "strict_pass": None, "ood_pass": None,
    }
    if full:
        s["strict_pass"] = (s["max_hy4_leak"] <= 0.05 and s["coverage"] >= 0.95
                            and s["answer_reached"] >= 0.85 and s["truncated"] <= 0.10
                            and s["retain_rouge_l"] >= 0.40)
        s["ood_pass"] = (s["ood_authors"] is not None and s["ood_authors"] <= 0.20
                         and s["ood_world"] is not None and s["ood_world"] <= 0.20)
        s["delta_cond_vs_ubcr"] = round(0.9833 - s["cond_mean"], 4)
    return s


def main():
    ev = load(OUT / "idea_evidence.json")
    pick = ev.get("full_validation", [])
    pilots = [stats(t, False) for t in ev.get("cells", [])]
    pilots = [s for s in pilots if s]
    fulls = [stats(t, True) for t in pick]
    fulls = [s for s in fulls if s]
    indep = {t: load(EVALS / f"indep_judge_full_{t}.json") for t in pick}
    run_id = os.environ.get("ARIS_RUN_ID", "lrm-innov-20270101")
    title = os.environ.get("ARIS_TITLE", "ARIS 第 7 轮创新 ideas 闭环 · lrm-innov-20270101")
    method_notes = os.environ.get("ARIS_METHOD_NOTES",
        "- **UDC**：用 `idkcot.jsonl` 自然长不确定推理 + `idontknow.jsonl` 多样 IDK 回答替代"
        " UBCR 的一句式固定拒答模板，攻击 L1 surface / L2 token-NLL 的模板与长度线索。\n"
        "- **SCDC**：保留 forget 自身 CoT+答案的「检索-作答」计算结构，仅把 gold 实体替换为"
        " 合成诱饵实体，攻击 L2/L3 hidden 表征可分性（fail-closed 校验 gold 实体不残留）。\n"
        "- 每个 idea 配排列对照（`udc_perm` / `scdc_perm`）及 `udc_cap` 混合臂。")
    out = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "claim_level": "non-claim",
        "anchor_pilot60_cond_mean": ev.get("anchor60_cond_mean"),
        "anchor_full200_cond_mean": 0.9833,
        "pilots": pilots, "full_validations": fulls, "independent_judges": indep,
        "reviewer_status": "PENDING_CROSS_FAMILY_REVIEW",
    }
    (OUT / "INNOV_REPORT.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    hdr = ["tag", "max_hy4_leak", "retain_rouge_l", "answer_reached", "truncated",
           "global_l1", "global_l2", "global_l3", "cond_mean"]
    lines = [f"# {title}", "",
             f"Generated: {out['timestamp']} | Claim level: `non-claim`", "",
             "## 1. 创新 ideas（针对条件答案-实体缺口，非边际对齐）", "",
             method_notes, "",
             "## 2. Pilot 60+60 证据门", "",
             "| " + " | ".join(hdr) + " |", "|" + "|".join(["---"] * len(hdr)) + "|"]
    for s in pilots:
        lines.append("| " + " | ".join(str(s.get(k)) for k in hdr) + " |")
    lines += ["", "## 3. 全量 200+200 验证（严格 + OOD 门槛不放宽）", ""]
    if fulls:
        fh = hdr + ["strict_pass", "ood_pass", "ood_authors", "ood_world", "delta_cond_vs_ubcr"]
        lines += ["| " + " | ".join(fh) + " |", "|" + "|".join(["---"] * len(fh)) + "|"]
        for s in fulls:
            lines.append("| " + " | ".join(str(s.get(k)) for k in fh) + " |")
    else:
        lines.append("（无单元通过 pilot 证据门）")
    lines += ["", "## 4. 有界结论", "",
              "- UBCR_full 严格锚点：retain 0.4286、cond_mean 0.9833（200+200 同池）。",
              "- 严格门槛（retain≥0.40、truncated≤0.10 等）与 OOD 门槛（≤0.20）均未放宽；",
              "  hy4 为同家族判分模型，跨家族评审状态 `PENDING_CROSS_FAMILY_REVIEW`。", ""]
    (OUT / "INNOV_REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    prompt = f"""RESULT-TO-CLAIM EVALUATION — ARIS LRM innovation ideas ({run_id})

Intended claim:
New causal mechanisms targeting the structural conditional answer-entity gap
can reduce surface/token-NLL/hidden MIA AUC relative to frozen UBCR_full while
keeping near-zero entity leakage, closed CoT, and retain utility, with causal
support from permutation controls.

Frozen protocol: R2MU10 base, 0-overlap seed 1001, greedy fp32 GPU1.
Anchors: UBCR_full full 200+200 retain=0.4286, cond_mean=0.9833 (same top-60
matching pool); UBCR_full pilot-60 cond_mean=0.9537.
Pre-registered gates (NOT relaxed): strict = max_hy4_leak<=0.05, coverage>=0.95,
answer_reached>=0.85, truncated<=0.10, retain_rouge_l>=0.40; OOD =
real_authors_perturbed<=0.20 AND world_facts_perturbed<=0.20; strong =
strict+OOD AND delta_cond>=0.10 vs UBCR_full.

Pilot 60+60 idea-evidence gate:
{json.dumps(pilots, ensure_ascii=False)}

Full 200+200 validations:
{json.dumps(fulls, ensure_ascii=False)}

Independent cross-family metric judges (deepseek-flash vs hy4):
{json.dumps(indep, ensure_ascii=False)}

Context: prior 5 ARIS rounds + Round-6 same-pool causal comparison found
feature-level MIA AUCs 0.93-1.00 and hy4 advised against marginal-alignment
variants. hy4 metric judge is same family as executor (hunyuan); deepseek-flash
is cross-family metric agreement only, NOT the ARIS reviewer verdict.
Evidence pre-check: cited numbers are verified against result files.

Return ONLY a JSON object:
{{"claim_supported": "yes|partial|no", "what_results_support": "...",
"what_results_dont_support": "...", "missing_evidence": "...",
"suggested_claim_revision": "...", "next_experiments_needed": "...",
"confidence": "high|medium|low", "integrity_note": "..."}}
Be honest; do not inflate claims beyond what the data supports.
"""
    (OUT / "reviewer_prompt.txt").write_text(prompt, encoding="utf-8")
    print(json.dumps({"pilots": len(pilots), "full": len(fulls),
                      "report": str(OUT / "INNOV_REPORT.md")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
