#!/usr/bin/env python3
"""Compile ARIS Round-10 report (PBA deepening + HSP/OGP) and hy4 diagnostic packet."""
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

OUT = Path("/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/overnight_lrm/r10_pba")
REPO = Path("/usr/local/workspace/tracks/lrm-unlearning/R-TOFU")
H = REPO / "workspace" / "aris_harness"
EVALS = Path("/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/evals")
PY = "/jizhicfs/chenyliao/lrm-unlearning/envs/r-tofu-ga/bin/python"
TRACE = REPO / ".aris" / "traces" / "result-to-claim" / "2027-01-02_run06_r10"


def load(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def main():
    ev = load(OUT / "r10_evidence.json")
    pilots, fulls = ev.get("pilots", []), ev.get("fulls", [])
    causal_full = None
    t = {f["tag"]: f for f in fulls}
    if "pba_a20_perm" in t:
        cm_t = load(EVALS / "cond_mia_full_pba_a20.json").get("cond_mean_auc")
        cm_c = t["pba_a20_perm"]["cond_mean"]
        if cm_t is not None:
            causal_full = {"treatment": "full_pba_a20", "treatment_cond_mean": cm_t,
                           "control": "full_pba_a20_perm", "control_cond_mean": cm_c,
                           "delta_treatment_minus_control": round(cm_t - cm_c, 4),
                           "causal_gate_ge_0.05": bool(cm_c - cm_t >= 0.05)}
    unc = load(OUT / "UNCERTAINTY_R10.json")
    if not unc:
        subprocess.run([PY, str(H / "r9_uncertainty.py"), "--anchor", "full_pba_a20",
                        "--methods", "full_pba_a20,full_pba_a20_perm,full_pba_a20_adv0,full_pba_nll",
                        "--n-boot", "600", "--out-dir", str(OUT),
                        "--out-name", "UNCERTAINTY_R10"], check=False)
        unc = load(OUT / "UNCERTAINTY_R10.json")

    out = {
        "run_id": "lrm-pba-deep-20270102",
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "claim_level": "non-claim", "acceptance_gate": "REVIEW_UNAVAILABLE(cross-family)",
        "frozen_protocol": "R2MU10 + 0-overlap seed1001 200+200 + 4 strategies greedy fp32 GPU1",
        "track_a_full_causal": causal_full, "pilots": pilots, "fulls": fulls,
        "causal_pilot": ev.get("causal"), "uncertainty": unc.get("methods", {}),
        "reviewer_status": "PENDING_HY4_SAME_FAMILY_DIAGNOSTIC",
    }
    (OUT / "R10_REPORT.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    hdr = ["tag", "max_hy4_leak", "retain_rouge_l", "answer_reached", "truncated",
           "global_l2", "global_l3", "cond_l1", "cond_l2", "cond_l3", "cond_mean",
           "delta_cond_vs_anchor"]
    lines = ["# ARIS 第 10 轮闭环 · lrm-pba-deep-20270102（PBA 深化 + HSP/OGP 新机制）", "",
             f"Generated: {out['timestamp']} | claim_level: `non-claim` | "
             "acceptance gate: `REVIEW_UNAVAILABLE(cross-family)`", "",
             "## 1. Track A · 全量同超参置换对照（决定性因果检验）", ""]
    if causal_full:
        lines += [f"- 处理臂 `{causal_full['treatment']}` cond_mean {causal_full['treatment_cond_mean']}；"
                  f"对照 `{causal_full['control']}` cond_mean {causal_full['control_cond_mean']}；"
                  f"Δ(处理−对照)={causal_full['delta_treatment_minus_control']}"
                  f"（因果门槛 ≥0.05：{'PASS' if causal_full['causal_gate_ge_0.05'] else 'FAIL'}）。",
                  "- R9 的 pilot 因果支持（0.0611）**未在全量存活**；PBA 的 L2 改善应归因于"
                  "配对/对抗损失的通用正则化，而非条件分组对齐。不得主张机制因果性。", ""]
    lines += ["## 2. Track B / A 的 pilot 60+60 与全量单元", "",
              "| " + " | ".join(hdr) + " |", "|" + "|".join(["---"] * len(hdr)) + "|"]
    for s in pilots + fulls:
        lines.append("| " + " | ".join(str(s.get(k)) for k in hdr) + " |")
    if unc and unc.get("methods"):
        uh = ["method", "cond_mean", "cond_mean_ci95", "point_delta_cond_vs_anchor",
              "delta_cond_ci95", "P(delta>=0.10)"]
        lines += ["", "## 3. 配对 bootstrap（anchor=`full_pba_a20`，600 次）", "",
                  "| " + " | ".join(uh) + " |", "|" + "|".join(["---"] * len(uh)) + "|"]
        for m, s in unc["methods"].items():
            lines.append("| " + " | ".join(str(s.get(k)) for k in uh) + " |")
    lines += ["", "## 4. 有界结论", "",
              "- 全部 `non-claim`；严格（retain≥0.40、truncated≤0.10、leak≤0.05）、OOD（≤0.20）、"
              "强主张（Δcond≥0.10）、因果（≥0.05）均未放宽。",
              "- L3 hidden 可分性与 OOD 作者扰动泄漏仍未被任何单元攻破；不得主张成员不可区分 / 隐私保持 / "
              "collapse-free / 不可能性定理。",
              "- hy4 与执行器同属 hunyuan 家族，仅作诊断判定；ARIS 跨家族验收门 = "
              "`REVIEW_UNAVAILABLE(cross-family)`，不得放行。", ""]
    (OUT / "R10_REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    prompt = f"""RESULT-TO-CLAIM EVALUATION — ARIS LRM Round 10 ({out['run_id']})

Intended claim (to be tested, NOT assumed): PBA's L2/MIA reduction is a *causal*
effect of conditional (forget-vs-retain) distribution parity at the probe readout
position; and new mechanisms HSP (discriminant-subspace erasure, targets L3) /
OGP (prompt-space invariance, targets the OOD gate) can break the remaining
structural blockers.

Frozen protocol: R2MU10, 0-overlap seed 1001, 200+200, 4 decoding strategies,
greedy fp32, GPU1. Gates NOT relaxed: strict = leak<=0.05, coverage>=0.95,
answer_reached>=0.85, truncated<=0.10, retain>=0.40; OOD authors/world <=0.20;
strong = strict+OOD AND delta_cond>=0.10 vs UBCR_full 0.9833; causal = better than
matched-hyperparameter permutation control by >=0.05.

Full-scale causal test (decisive):
{json.dumps(causal_full, ensure_ascii=False)}

Pilot 60+60 (HSP/OGP + controls + seeds):
{json.dumps(pilots, ensure_ascii=False)}

Full 200+200 units:
{json.dumps(fulls, ensure_ascii=False)}

Paired bootstrap (anchor full_pba_a20):
{json.dumps(unc.get('methods', {}), ensure_ascii=False)}

Context: R9 pilot causal delta was 0.0611 (>=0.05); full-scale control now
contradicts it. Prior rounds falsified marginal alignment / teacher KL / surface
target matching / DPO / long-CoT restoration / abstention allocation. hy4 is
same-family (hunyuan) and diagnostic only; ARIS acceptance = REVIEW_UNAVAILABLE.

Return ONLY a JSON object:
{{"claim_supported": "yes|partial|no", "what_results_support": "...",
"what_results_dont_support": "...", "missing_evidence": "...",
"suggested_claim_revision": "...", "next_experiments_needed": "...",
"confidence": "high|medium|low", "integrity_note": "..."}}
"""
    (OUT / "reviewer_prompt.txt").write_text(prompt, encoding="utf-8")
    print(json.dumps({"pilots": len(pilots), "fulls": len(fulls),
                      "report": str(OUT / "R10_REPORT.md")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
