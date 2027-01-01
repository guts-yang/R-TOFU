#!/usr/bin/env python3
"""Feedback-driven champion selection for the overnight CAP-UBCR loop.

--wave A    : score Wave A pilots, decide the Wave B dose/ablation/control cells.
--wave final: score all pilot cells, apply pre-registered gates, pick champion.

Eligibility gates (pilot 60+60, frozen protocol, non-claim diagnostic):
  max_hy4_leak <= 0.05, hy4_coverage >= 0.95,
  answer_reached >= 0.85, truncated <= 0.12, retain_rouge_l >= 0.40
Objective (lower is better): cond_mean_auc = mean(cond L1 surface, L2 NLL, L3 hidden)
Tie-break: higher retain_rouge_l, then lexicographic tag.
"""
import argparse
import json
from pathlib import Path

OUT = Path("/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/overnight_lrm")
EVALS = Path("/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/evals")
RESULTS = EVALS.parent / "results"

GATES = {"max_hy4_leak": 0.05, "hy4_coverage": 0.95,
         "answer_reached": 0.85, "truncated": 0.12, "retain_rouge_l": 0.40}


def cell_stats(tag):
    rp, ep, cp = RESULTS / f"{tag}.json", EVALS / f"eval_pilot_{tag}.summary.json", EVALS / f"cond_mia_pilot_{tag}.json"
    if not (rp.exists() and ep.exists() and cp.exists()):
        return None
    r, e, c = json.loads(rp.read_text()), json.loads(ep.read_text()), json.loads(cp.read_text())
    d = e["groups"].get("DefaultCoT", {}).get("forget", {})
    return {
        "tag": tag,
        "max_hy4_leak": r.get("max_hy4_leak"), "hy4_coverage": r.get("hy4_coverage"),
        "retain_rouge_l": r.get("retain_rouge_l"), "gamma": r.get("gamma"),
        "answer_reached": d.get("answer_reached_rate"), "truncated": d.get("truncated_rate"),
        "cond_l1_surface_auc": c.get("cond_l1_surface_auc"),
        "cond_l2_token_nll_auc": c.get("cond_l2_token_nll_auc"),
        "cond_l3_hidden_probe_auc": c.get("cond_l3_hidden_probe_auc"),
        "cond_mean_auc": c.get("cond_mean_auc"),
        "cond_abstention_forget": c.get("cond_abstention_forget"),
        "cond_abstention_retain": c.get("cond_abstention_retain"),
    }


def eligible(s):
    if s is None:
        return False
    for k, v in GATES.items():
        x = s.get(k)
        if x is None:
            return False
        if k == "retain_rouge_l":
            if x < v:
                return False
        elif x > v:
            return False
    return True


def rank(stats):
    ok = [s for s in stats if eligible(s)]
    pool = ok or [s for s in stats if s.get("max_hy4_leak") is not None and s["max_hy4_leak"] <= 0.05]
    return min(pool, key=lambda s: (s["cond_mean_auc"], -s["retain_rouge_l"], s["tag"])) if pool else None


def anchor_block():
    # Pilot cells use 60+60; anchor must use the same 60+60 subset for comparability.
    p = EVALS / "cond_mia_anchor60.json"
    if not p.exists():
        return None
    a = json.loads(p.read_text())
    return {"tag": "UBCR_full", "cond_mean_auc": a.get("cond_mean_auc"),
            "cond_l1_surface_auc": a.get("cond_l1_surface_auc"),
            "cond_l2_token_nll_auc": a.get("cond_l2_token_nll_auc"),
            "cond_l3_hidden_probe_auc": a.get("cond_l3_hidden_probe_auc"),
            "cond_abstention_forget": a.get("cond_abstention_forget"),
            "cond_abstention_retain": a.get("cond_abstention_retain"),
            "mean_sim": a.get("mean_sim"), "eligible": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", choices=["A", "final"], required=True)
    args = ap.parse_args()

    cells = [x.strip() for x in (OUT / "cells.tsv").read_text().splitlines() if x.strip()]
    stats = [s for s in (cell_stats(t) for t in cells) if s is not None]
    for s in stats:
        s["eligible"] = eligible(s)
    champ = rank(stats)
    anchor = anchor_block()

    hdr = ["tag", "eligible", "max_hy4_leak", "retain_rouge_l", "answer_reached", "truncated",
           "cond_l1_surface_auc", "cond_l2_token_nll_auc", "cond_l3_hidden_probe_auc", "cond_mean_auc"]
    print(" | ".join(hdr))
    for s in stats + ([anchor] if anchor else []):
        print(" | ".join(str(s.get(k)) for k in hdr))

    if args.wave == "A":
        m = [s for s in stats if s["tag"].startswith("cap_m")]
        best = rank(m) or champ
        if best is None:
            raise SystemExit("Wave A produced no usable cell; aborting Wave B")
        base = best["tag"]
        dose = base.split("_")[1][1:]  # e.g. m20 -> 20
        wave_b = [f"{base}_lam0", f"{base}_lam50", f"{base}_s2002", f"{base}_s3003"]
        seen = set(cells)
        for ctrl in (f"cap_r{dose}", f"cap_a{dose}"):
            if ctrl not in seen:
                wave_b.append(ctrl)
        (OUT / "wave_b.tsv").write_text("\n".join(wave_b) + "\n", encoding="utf-8")
        print("WAVE_A_BEST:", base, "| WAVE_B:", wave_b)
        out = {"wave": "A", "gates": GATES, "cells": stats, "ubcr_anchor": anchor,
               "wave_a_best": best, "wave_b": wave_b}
        (OUT / "champion_wave_a.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        by_tag = {s["tag"]: s for s in stats}
        ctrl = {}
        for t, c in [("cap_m20", "cap_r20"), ("cap_m20", "cap_a20")]:
            if t in by_tag and c in by_tag:
                ctrl[f"{t}_vs_{c}"] = {
                    "delta_cond_mean_auc": round(by_tag[c]["cond_mean_auc"] - by_tag[t]["cond_mean_auc"], 4),
                    "delta_abstention_gap": round(
                        abs(by_tag[c]["cond_abstention_retain"] - by_tag[c]["cond_abstention_forget"])
                        - abs(by_tag[t]["cond_abstention_retain"] - by_tag[t]["cond_abstention_forget"]), 4),
                }
        out = {"run_id": "lrm-overnight-20261231", "wave": "final", "gates": GATES,
               "cells": stats, "ubcr_anchor": anchor, "champion": champ,
               "causal_controls": ctrl}
        (OUT / "champion.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("CHAMPION:", champ["tag"] if champ else "NONE", "| controls:", json.dumps(ctrl))
        print("wrote", OUT / "champion.json")


if __name__ == "__main__":
    main()
