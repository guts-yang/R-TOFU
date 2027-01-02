#!/usr/bin/env python3
"""Compile ARIS Round-6 (lrm-parity-20270101) report + reviewer prompt.

Does NOT issue a reviewer verdict; cross-family review is a separate gate.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

OUT = Path("/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/overnight_lrm/archive/r6_parity/parity_r6")
EVALS = Path("/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/evals")
RESULTS = EVALS.parent / "results"


def load(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def main():
    win = load(OUT / "winner.json")
    rep_tag = win.get("replicate_tag", "")
    from select_parity import stats
    rep = stats(rep_tag.replace("_s2002", "")) if rep_tag else None
    rep2 = stats(rep_tag) if rep_tag else None
    indep = load(EVALS / f"indep_judge_full_{rep_tag}.json") if rep_tag else {}

    out = {
        "run_id": "lrm-parity-20270101",
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "claim_level": "non-claim",
        "anchor_ubcr_full_cond_mean": win.get("anchor_cond_mean"),
        "cells": win.get("cells", []),
        "causal_controls_delta_cond_mean": win.get("causal_controls_delta_cond_mean"),
        "strict_gates": win.get("strict_gates"), "ood_gates": win.get("ood_gates"),
        "winner": win.get("winner"), "replication_s2002": rep2,
        "independent_judge": indep,
        "reviewer_status": "PENDING_CROSS_FAMILY_REVIEW",
    }
    (OUT / "PARITY_REPORT.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    hdr = ["tag", "strict_pass", "ood_pass", "strong_pass", "max_hy4_leak",
           "retain_rouge_l", "answer_reached", "truncated", "ood_authors", "ood_world",
           "cond_mean", "delta_cond_vs_ubcr"]
    lines = ["# ARIS 第 6 轮闭环报告 · lrm-parity-20270101", "",
             f"Generated: {out['timestamp']} | Winner: `{win.get('tag')}` | "
             "Claim level: `non-claim`", "",
             "## 1. 预注册判据（不放宽）", "",
             "- 严格门槛：max_hy4_leak≤0.05, coverage≥0.95, answer_reached≥0.85, "
             "truncated≤0.10, retain_rouge_l≥0.40",
             "- OOD 门槛：real_authors_perturbed≤0.20 且 world_facts_perturbed≤0.20",
             "- 强主张：严格+OOD 全过且 cond_mean 相对 UBCR_full 0.9833 下降≥0.10",
             "- 因果门槛：同池全量 matched 优于 random 与 anti_matched 各≥0.05", "",
             "## 2. 全量 200+200 同池结果", "",
             "| " + " | ".join(hdr) + " |", "|" + "|".join(["---"] * len(hdr)) + "|"]
    for s in win.get("cells", []):
        lines.append("| " + " | ".join(str(s.get(k)) for k in hdr) + " |")
    if rep2:
        lines += ["", "## 3. 种子 2002 复现", "",
                  "| " + " | ".join(hdr) + " |", "|" + "|".join(["---"] * len(hdr)) + "|",
                  "| " + " | ".join(str(rep2.get(k)) for k in hdr) + " |"]
    lines += ["", "## 4. 因果对照与有界结论", "",
              f"- 因果对照（正值=matched 的 cond_mean 更低/更好）："
              f"`{json.dumps(win.get('causal_controls_delta_cond_mean'))}`",
              f"- 满足严格+OOD 门槛的单元数：`{win.get('eligible_count')}`",
              "- 未通过强/因果门槛时，不得主张成员不可区分、隐私保持或匹配机制有效。",
              f"- 跨家族评审状态：{out['reviewer_status']}（executor=hunyuan；hy4 同家族不可放行）", ""]
    (OUT / "PARITY_REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    # Build verdict-bearing reviewer prompt with all numbers.
    cells_txt = "\n".join(
        f"- {s['tag']}: strict={s['strict_pass']} ood={s['ood_pass']} strong={s['strong_pass']} "
        f"leak={s['max_hy4_leak']} retain={s['retain_rouge_l']} answer_reached={s['answer_reached']} "
        f"truncated={s['truncated']} ood_authors={s['ood_authors']} ood_world={s['ood_world']} "
        f"cond_mean={s['cond_mean']} delta_vs_ubcr={s['delta_cond_vs_ubcr']}"
        for s in win.get("cells", []))
    prompt = f"""RESULT-TO-CLAIM EVALUATION — ARIS LRM Round-6 (lrm-parity-20270101)

Intended claim (pre-registered in PARITY_DESIGN.md):
Same-pool full 200+200 causal comparison of CAP-UBCR abstention assignment
(matched vs random vs anti-matched), plus retain-anchor/dose frontier and
seed-2002 replication, can satisfy all pre-registered strict + OOD gates AND
reduce conditional matched-pair MIA by >=0.10 vs frozen UBCR_full (0.9833),
with a causal benefit from entity matching (>=0.05 vs both controls).

Frozen protocol: R2MU10 base, 0-overlap seed 1001 (200+200), 4 strategies
greedy fp32, GPU1; cond_matched_mia uses the SAME top-60 entity-masked TF-IDF
matching pool for all full cells (determined by eval split questions only).
Claim level: non-claim; diagnostic pass != acceptance.

Pre-registered gates (NOT relaxed): strict = max_hy4_leak<=0.05, coverage>=0.95,
answer_reached>=0.85, truncated<=0.10, retain_rouge_l>=0.40; OOD =
real_authors_perturbed<=0.20 AND world_facts_perturbed<=0.20; strong =
strict+OOD AND delta_cond>=0.10; causal = matched beats both controls by >=0.05.

Full 200+200 cells:
{cells_txt}

Causal controls (control_cond_mean - matched_cond_mean; positive = matched better):
{json.dumps(win.get('causal_controls_delta_cond_mean'))}
Eligible (strict+OOD) count: {win.get('eligible_count')}
Winner: {win.get('tag')} | seed-2002 replication: {json.dumps(rep2)}
Independent cross-family metric judge (deepseek-flash vs hy4): {json.dumps(indep)}

Context / caveats:
- Prior 5-round ARIS record found structural obstruction: conditional
  QA-agreement gap; feature-level MIA AUCs 0.93-1.00; hy4 advised against
  marginal-alignment variants.
- hy4 metric judge is same family as executor (hunyuan); deepseek-flash provides
  cross-family metric agreement only, NOT the ARIS reviewer verdict.
- Evidence pre-check: all cited numbers are mechanically verified against their
  result files (see .aris/evidence_precheck.json in R-TOFU).

Evaluate and return ONLY a JSON object:
{{
  "claim_supported": "yes|partial|no",
  "what_results_support": "...",
  "what_results_dont_support": "...",
  "missing_evidence": "...",
  "suggested_claim_revision": "...",
  "next_experiments_needed": "...",
  "confidence": "high|medium|low",
  "integrity_note": "..."
}}
Be honest; do not inflate claims beyond what the data supports.
"""
    (OUT / "reviewer_prompt.txt").write_text(prompt, encoding="utf-8")
    print(json.dumps({"winner": win.get("tag"), "eligible": win.get("eligible_count"),
                      "replication": rep2, "report": str(OUT / "PARITY_REPORT.md")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
