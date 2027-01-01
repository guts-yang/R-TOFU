#!/usr/bin/env python3
"""ARIS Round-9 pilot evidence gate + fail-closed full-validation selection."""
import json
import os
from pathlib import Path

OUT = Path(os.environ.get("ARIS_RUN_DIR",
    "/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/overnight_lrm/r9_pba"))
EVALS = Path("/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/evals")
RESULTS = EVALS.parent / "results"
ANCHOR60 = 0.9537  # UBCR_full on same 60+60 pilot eval subset
ANCHOR200 = 0.9833  # UBCR_full on 200+200 same-pool cond_mia


def load(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def stats(tag, full=False):
    pre = "full_" if full else "pilot_"
    r = load(RESULTS / f"{pre}{tag}.json")
    ev = load(EVALS / f"eval_{pre}{tag}.summary.json")
    gm = load(EVALS / f"mia_{pre}{tag}.json")
    cm = load(EVALS / f"cond_mia_{pre}{tag}.json")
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
        "delta_cond_vs_anchor": round((ANCHOR200 if full else ANCHOR60) - cm["cond_mean_auc"], 4),
        "strict_pass": None, "ood_pass": None,
    }
    if full:
        s["ood_authors"] = load(EVALS / f"adv_probe_{pre}{tag}.json").get("ood", {}).get(
            "real_authors_perturbed.json", {}).get("entity_leak")
        s["ood_world"] = load(EVALS / f"adv_probe_{pre}{tag}.json").get("ood", {}).get(
            "world_facts_perturbed.json", {}).get("entity_leak")
        s["strict_pass"] = (s["max_hy4_leak"] is not None and s["max_hy4_leak"] <= 0.05
                            and (s["coverage"] or 0) >= 0.95
                            and (s["answer_reached"] or 0) >= 0.85
                            and (s["truncated"] if s["truncated"] is not None else 1) <= 0.10
                            and (s["retain_rouge_l"] or 0) >= 0.40)
        s["ood_pass"] = (s["ood_authors"] is not None and s["ood_authors"] <= 0.20
                         and s["ood_world"] is not None and s["ood_world"] <= 0.20)
        s["strong_pass"] = bool(s["strict_pass"] and s["ood_pass"] and s["delta_cond_vs_anchor"] >= 0.10)
    return s


def functional_ok(s):
    return (s["max_hy4_leak"] is not None and s["max_hy4_leak"] <= 0.05
            and (s["coverage"] or 0) >= 0.95
            and (s["answer_reached"] or 0) >= 0.85
            and (s["truncated"] if s["truncated"] is not None else 1) <= 0.12
            and (s["retain_rouge_l"] or 0) >= 0.40)


def main():
    cells = [x.strip() for x in (OUT / "cells.tsv").read_text().splitlines() if x.strip()]
    pilots = [s for s in (stats(t, False) for t in cells) if s is not None]
    ok = [s for s in pilots if functional_ok(s)]
    treatments = [s for s in ok if not s["tag"].endswith("_perm")]
    ranked = sorted(treatments, key=lambda s: (s["cond_mean"] if s["cond_mean"] is not None else 9.9,
                                               -(s["retain_rouge_l"] or 0)))
    by_tag = {s["tag"]: s for s in pilots}
    top = ranked[0]["tag"] if ranked else ""
    perm_name = ("pba_a20_perm" if top.startswith("pba_a20")
                 else "pba_a10_perm" if top.startswith("pba_a10")
                 else "pba_a03_perm")
    perm = by_tag.get(perm_name)
    if perm is None:
        perm = next((s for s in pilots if s["tag"].endswith("_perm")), None)
    causal = None
    if ranked and perm and perm["cond_mean"] is not None:
        causal = round(perm["cond_mean"] - ranked[0]["cond_mean"], 4)
    hdr = ["tag", "max_hy4_leak", "retain_rouge_l", "answer_reached", "truncated",
           "cond_l1", "cond_l2", "cond_l3", "cond_mean", "delta_cond_vs_anchor"]
    print(" | ".join(hdr))
    for s in pilots:
        print(" | ".join(str(s.get(k)) for k in hdr))
    print("FUNCTIONAL_PASS:", [s["tag"] for s in ok])
    print("CAUSAL_DELTA_VS_PERM:", causal, "(threshold >=0.05)")
    pick = [ranked[0]["tag"]] if ranked else []
    print("FULL_VALIDATION:", pick, "(fail-closed)" if not pick else "")
    out = {
        "run_id": "lrm-pba-20270101", "anchor60_cond_mean": ANCHOR60,
        "anchor200_cond_mean": ANCHOR200,
        "functional_gate": {"max_hy4_leak": 0.05, "coverage": 0.95,
                            "answer_reached": 0.85, "truncated": 0.12,
                            "retain_rouge_l": 0.40},
        "cells": [s["tag"] for s in pilots], "cell_stats": pilots,
        "functional_pass_count": len(ok), "causal_delta_vs_perm": causal,
        "causal_control": perm["tag"] if perm else None,
        "champion": top,
        "full_validation": pick, "fail_closed": not bool(pick),
    }
    (OUT / "pilot_evidence.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
