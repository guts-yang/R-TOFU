#!/usr/bin/env python3
"""Compile ARIS Round-9 (PBA) report, uncertainty table, and hy4 diagnostic packet."""
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

OUT = Path("/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/overnight_lrm/r9_pba")
REPO = Path("/usr/local/workspace/tracks/lrm-unlearning/R-TOFU")
H = REPO / "workspace" / "aris_harness"
EVALS = Path("/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/evals")
TRACE = REPO / ".aris" / "traces" / "result-to-claim" / "2027-01-01_run05_r9"
PY = "/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python"


def load(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def main():
    ev = load(OUT / "pilot_evidence.json")
    pilots = ev.get("cell_stats", [])
    champ = (ev.get("full_validation_done") or ev.get("full_validation") or [])
    sys.path.insert(0, str(H))
    from select_r9 import stats as r9_stats
    fulls = [r9_stats(t, True) for t in champ]
    fulls = [s for s in fulls if s]
    indep = {t: load(EVALS / f"indep_judge_full_{t}.json") for t in champ}
    unc = load(OUT / "UNCERTAINTY.json")
    if not unc:
        subprocess.run([PY, str(H / "r9_uncertainty.py")], check=False)
        unc = load(OUT / "UNCERTAINTY.json")

    out = {
        "run_id": "lrm-pba-20270101",
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "claim_level": "non-claim",
        "mechanism": "PBA: L2 token-NLL distribution parity + L3 gradient-reversal hidden parity",
        "frozen_protocol": "R2MU10 + 0-overlap seed1001 200+200 + 4 strategies greedy fp32 GPU1",
        "acceptance_gate": "REVIEW_UNAVAILABLE(cross-family)",
        "pilot_functional_gate": ev.get("functional_gate"),
        "fail_closed": bool(ev.get("fail_closed")),
        "pilots": pilots, "causal_delta_vs_perm": ev.get("causal_delta_vs_perm"),
        "full_validations": fulls, "independent_judges": indep,
        "uncertainty": {"n_pairs": unc.get("n_pairs"), "n_boot": unc.get("n_boot"),
                        "methods": unc.get("methods", {})} if unc else {},
        "reviewer_status": "PENDING_HY4_SAME_FAMILY_DIAGNOSTIC",
    }
    (OUT / "R9_REPORT.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    hdr = ["tag", "max_hy4_leak", "retain_rouge_l", "answer_reached", "truncated",
           "cond_l1", "cond_l2", "cond_l3", "cond_mean", "delta_cond_vs_anchor"]
    lines = ["# ARIS 第 9 轮闭环 · lrm-pba-20270101（PBA 双层分布对齐）", "",
             f"Generated: {out['timestamp']} | claim_level: `non-claim` | "
             "acceptance gate: `REVIEW_UNAVAILABLE(cross-family)`", "",
             "## 1. 新因果机制", "",
             "PBA 直接在 L2 探针读取的三项响应 token-NLL 统计量与 L3 探针读取的终端隐状态上"
             "施加分布对齐（NLL 分布匹配 + 梯度反转对抗判别 + 一/二阶矩对齐），保留 UBCR 闭合桥"
             "与 retain gold-NLL 锚，无教师 KL。因果对照为成员标签随机置换（`pba_a03_perm`），"
             "并配 L2-only / L3-only 消融。", "",
             "## 2. Pilot 60+60 功能门（含 retain≥0.40，fail-closed）", "",
             "| " + " | ".join(hdr) + " |", "|" + "|".join(["---"] * len(hdr)) + "|"]
    for s in pilots:
        lines.append("| " + " | ".join(str(s.get(k)) for k in hdr) + " |")
    lines += ["", f"功能门通过数: {sum(1 for s in pilots if s.get('max_hy4_leak') is not None and s['max_hy4_leak'] <= 0.05 and (s.get('retain_rouge_l') or 0) >= 0.40)}",
              f"因果 Δcond(vs perm): {ev.get('causal_delta_vs_perm')}（门槛 ≥0.05）", "",
              "## 3. 全量 200+200 验证（严格+OOD+强主张门槛不放宽）", ""]
    if fulls:
        fh = hdr + ["strict_pass", "ood_pass", "ood_authors", "ood_world"]
        lines += ["| " + " | ".join(fh) + " |", "|" + "|".join(["---"] * len(fh)) + "|"]
        for s in fulls:
            lines.append("| " + " | ".join(str(s.get(k)) for k in fh) + " |")
    else:
        lines.append("fail-closed：无 pilot 通过功能门，未进入全量验证。")
    lines += ["", "## 4. 配对 bootstrap 统计不确定性（跨方法基线）", ""]
    if unc and unc.get("methods"):
        uh = ["method", "cond_mean", "cond_mean_ci95", "point_delta_cond_vs_anchor",
              "delta_cond_ci95", "P(delta>=0.10)"]
        lines += ["| " + " | ".join(uh) + " |", "|" + "|".join(["---"] * len(uh)) + "|"]
        for m, s in unc["methods"].items():
            lines.append("| " + " | ".join(str(s.get(k)) for k in uh) + " |")
    lines += ["", "## 5. 评审门与边界", "",
              "- 全部 `non-claim`；严格（retain≥0.40、truncated≤0.10、leak≤0.05）、"
              "OOD（作者/世界≤0.20）、强主张（Δcond≥0.10）、因果（≥0.05）均未放宽。",
              "- hy4 与执行器同属 hunyuan 家族，仅作诊断判定；ARIS 跨家族验收门 = "
              "`REVIEW_UNAVAILABLE(cross-family)`，不得放行。", ""]
    (OUT / "R9_REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    prompt = f"""RESULT-TO-CLAIM EVALUATION — ARIS LRM Round 9 PBA ({out['run_id']})

Intended claim (to be tested, NOT assumed):
A genuinely new causal mechanism (PBA: token-NLL distribution parity +
gradient-reversal hidden parity at the L2/L3 probe readout position) can
simultaneously reduce L2 token-NLL and L3 hidden MIA separability while
preserving near-zero leakage, closed CoT, retain utility, and OOD robustness,
with causal support from a label-permutation control.

Frozen protocol: R2MU10 base, 0-overlap seed 1001 200+200, 4 decoding strategies,
greedy fp32, GPU1. Anchors: UBCR_full cond_mean=0.9833 (200+200), 0.9537 (pilot60).
Pre-registered gates (NOT relaxed): strict = max_hy4_leak<=0.05, coverage>=0.95,
answer_reached>=0.85, truncated<=0.10, retain_rouge_l>=0.40; OOD =
real_authors_perturbed<=0.20 AND world_facts_perturbed<=0.20; strong =
strict+OOD AND delta_cond>=0.10 vs UBCR_full; causal = cond_mean better than
permutation control by >=0.05. Fail-closed pilot 60+60 gate includes retain>=0.40.

Pilot 60+60 evidence:
{json.dumps(pilots, ensure_ascii=False)}
Causal delta vs permuted control: {ev.get('causal_delta_vs_perm')}

Full 200+200 validations:
{json.dumps(fulls, ensure_ascii=False)}

Independent cross-family metric judge (deepseek-flash vs hy4):
{json.dumps(indep, ensure_ascii=False)}

Paired bootstrap uncertainty on cond_mean / delta_cond:
{json.dumps(unc.get('methods', {}) if unc else {}, ensure_ascii=False)}

Context: prior 8 ARIS rounds established UBCR as the only reliable method
(leak 0.015, retain 0.4286, closed CoT) but 3-level MIA AUC 0.93-1.00;
CAP/SBS reduced surface MIA only (delta 0.041-0.046) at retain/OOD cost;
UDC/SCDC reactivated entity leakage (0.68-0.83); marginal alignment /
teacher KL / surface target matching are falsified shams and were NOT repeated.
hy4 is same-family (hunyuan) with executor and provides DIAGNOSTIC verdict only;
ARIS acceptance gate = REVIEW_UNAVAILABLE(cross-family).

Return ONLY a JSON object:
{{"claim_supported": "yes|partial|no", "what_results_support": "...",
"what_results_dont_support": "...", "missing_evidence": "...",
"suggested_claim_revision": "...", "next_experiments_needed": "...",
"confidence": "high|medium|low", "integrity_note": "..."}}
Be strict and honest; do not inflate claims.
"""
    (OUT / "reviewer_prompt.txt").write_text(prompt, encoding="utf-8")
    print(json.dumps({"pilots": len(pilots), "full": len(fulls),
                      "report": str(OUT / "R9_REPORT.md")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
