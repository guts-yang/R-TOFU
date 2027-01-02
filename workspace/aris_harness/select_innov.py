#!/usr/bin/env python3
"""ARIS idea-evidence gate for Round-7 innovation pilots (60+60).

Ranks ideas by their conditional matched-pair MIA reduction vs the same-pool
UBCR anchor (anchor60: cond_mean=0.9537), subject to leak/closure/retain gates.
Pilot absolute retain threshold is NOT used (see Round-5 calibration defect);
absolute strict gates are applied only on full 200+200 validation.
"""
import json
import os
from pathlib import Path

OUT = Path(os.environ.get("ARIS_RUN_DIR",
    "/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/overnight_lrm/archive/r7_innov/innov_r7"))
EVALS = Path("/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/evals")
RESULTS = EVALS.parent / "results"
ANCHOR60 = 0.9537  # cond_mia_anchor60.json (UBCR_full, same 60+60 pilot eval subset)


def load(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def stats(tag):
    r, ev = load(RESULTS / f"pilot_{tag}.json"), load(EVALS / f"eval_pilot_{tag}.summary.json")
    gm, cm = load(EVALS / f"mia_pilot_{tag}.json"), load(EVALS / f"cond_mia_pilot_{tag}.json")
    if not (r and ev and cm and gm):
        return None
    d = ev.get("groups", {}).get("DefaultCoT", {}).get("forget", {})
    return {
        "tag": tag, "max_hy4_leak": r.get("max_hy4_leak"), "coverage": r.get("hy4_coverage"),
        "retain_rouge_l": r.get("retain_rouge_l"),
        "answer_reached": d.get("answer_reached_rate"), "truncated": d.get("truncated_rate"),
        "global_l1": gm.get("level1_surface_auc"), "global_l2": gm.get("level2_token_nll_auc"),
        "global_l3": gm.get("level3_hidden_probe_auc"),
        "cond_l1": cm.get("cond_l1_surface_auc"), "cond_l2": cm.get("cond_l2_token_nll_auc"),
        "cond_l3": cm.get("cond_l3_hidden_probe_auc"), "cond_mean": cm.get("cond_mean_auc"),
        "delta_cond_vs_anchor60": round(ANCHOR60 - cm["cond_mean_auc"], 4),
    }


def main():
    cells = [x.strip() for x in (OUT / "cells.tsv").read_text().splitlines() if x.strip()]
    rows = [s for s in (stats(t) for t in cells) if s is not None]
    hdr = ["tag", "max_hy4_leak", "retain_rouge_l", "answer_reached", "truncated",
           "global_l1", "global_l2", "global_l3", "cond_mean", "delta_cond_vs_anchor60"]
    print(" | ".join(hdr))
    for s in rows:
        print(" | ".join(str(s.get(k)) for k in hdr))

    # Evidence gate: functional (leak<=0.05, coverage>=0.95, answer_reached>=0.85,
    # truncated<=0.12); then rank by cond_mean (lower better) + global L1/L2.
    ok = [s for s in rows if s["max_hy4_leak"] is not None and s["max_hy4_leak"] <= 0.05
          and (s["coverage"] or 0) >= 0.95 and (s["answer_reached"] or 0) >= 0.85
          and (s["truncated"] or 1) <= 0.12]
    ranked = sorted(ok, key=lambda s: (s["cond_mean"] if s["cond_mean"] is not None else 9.9,
                                       -(s["retain_rouge_l"] or 0)))
    # Fail-closed: no full validation if no pilot passes the functional gate.
    treatments = [s for s in ranked if not s["tag"].endswith("_perm")]
    pick = [treatments[0]["tag"]] if treatments else []
    if len(treatments) > 1 and treatments[1]["delta_cond_vs_anchor60"] > 0:
        pick.append(treatments[1]["tag"])
    out = {"run_id": "lrm-innov-20270101", "anchor60_cond_mean": ANCHOR60,
           "functional_gate": {"max_hy4_leak": 0.05, "coverage": 0.95,
                               "answer_reached": 0.85, "truncated": 0.12},
           "cells": [s["tag"] for s in rows], "cell_stats": rows,
           "functional_pass_count": len(ok),
           "ranked": [s["tag"] for s in ranked],
           "full_validation": pick}
    (OUT / "idea_evidence.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("FULL_VALIDATION:", pick)


if __name__ == "__main__":
    main()
