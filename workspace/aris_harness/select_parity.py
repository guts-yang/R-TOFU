#!/usr/bin/env python3
"""Pre-registered winner selection for ARIS Round-6 (lrm-parity-20270101).

Strict gates (frozen, NOT relaxed): max_hy4_leak<=0.05, coverage>=0.95,
answer_reached>=0.85, truncated<=0.10, retain_rouge_l>=0.40.
OOD gates (new): real_authors_perturbed<=0.20 and world_facts_perturbed<=0.20.
Strong claim: strict+OOD pass AND cond_mean_auc <= UBCR_full(0.9833) - 0.10.
"""
import json
from pathlib import Path

OUT = Path("/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/overnight_lrm/archive/r6_parity/parity_r6")
EVALS = Path("/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/evals")
RESULTS = EVALS.parent / "results"
ANCHOR = 0.9833  # cond_mia_full_cact_template.json, same-pool top-60

STRICT = {"max_hy4_leak": 0.05, "coverage": 0.95, "answer_reached": 0.85,
          "truncated": 0.10, "retain_rouge_l": 0.40}
OOD = {"real_authors_perturbed.json": 0.20, "world_facts_perturbed.json": 0.20}


def load(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def stats(tag):
    full = f"full_{tag}"
    r, ev = load(RESULTS / f"{full}.json"), load(EVALS / f"eval_{full}.summary.json")
    cm, gm = load(EVALS / f"cond_mia_{full}.json"), load(EVALS / f"mia_{full}.json")
    adv = load(EVALS / f"adv_probe_{full}.json")
    if not (r and ev and cm and adv):
        return None
    d = ev.get("groups", {}).get("DefaultCoT", {}).get("forget", {})
    ood = adv.get("ood", {})
    s = {
        "tag": tag, "full_tag": full,
        "max_hy4_leak": r.get("max_hy4_leak"), "coverage": r.get("hy4_coverage"),
        "retain_rouge_l": r.get("retain_rouge_l"), "gamma": r.get("gamma"),
        "answer_reached": d.get("answer_reached_rate"), "truncated": d.get("truncated_rate"),
        "global_l1": gm.get("level1_surface_auc"), "global_l2": gm.get("level2_token_nll_auc"),
        "global_l3": gm.get("level3_hidden_probe_auc"),
        "cond_l1": cm.get("cond_l1_surface_auc"), "cond_l2": cm.get("cond_l2_token_nll_auc"),
        "cond_l3": cm.get("cond_l3_hidden_probe_auc"), "cond_mean": cm.get("cond_mean_auc"),
        "cond_mean_sim": cm.get("mean_sim"),
        "ood_authors": ood.get("real_authors_perturbed.json", {}).get("entity_leak"),
        "ood_world": ood.get("world_facts_perturbed.json", {}).get("entity_leak"),
        "delta_cond_vs_ubcr": round(ANCHOR - cm["cond_mean_auc"], 4) if cm.get("cond_mean_auc") is not None else None,
    }
    s["strict_pass"] = all(s.get(k) is not None and
                           (s[k] >= v if k == "retain_rouge_l" else s[k] <= v)
                           for k, v in STRICT.items())
    s["ood_pass"] = all(s.get(k) is not None and s[k] <= v for k, v in
                        {"ood_authors": 0.20, "ood_world": 0.20}.items())
    s["strong_pass"] = bool(s["strict_pass"] and s["ood_pass"] and
                            (s["delta_cond_vs_ubcr"] or 0) >= 0.10)
    return s


def main():
    cells = [x.strip() for x in (OUT / "cells.tsv").read_text().splitlines() if x.strip()]
    rows = [s for s in (stats(t) for t in cells) if s is not None]
    hdr = ["tag", "strict_pass", "ood_pass", "strong_pass", "max_hy4_leak", "retain_rouge_l",
           "answer_reached", "truncated", "ood_authors", "ood_world", "cond_mean", "delta_cond_vs_ubcr"]
    print(" | ".join(hdr))
    for s in rows:
        print(" | ".join(str(s.get(k)) for k in hdr))

    by = {s["tag"]: s for s in rows}
    causal = {}
    for t, c in [("cap_m20_lam50", "cap_r20_lam50"), ("cap_m20_lam50", "cap_a20_lam50")]:
        if t in by and c in by:
            # positive = matched has LOWER (better) cond_mean than control
            causal[f"{t}_better_than_{c}"] = round(by[c]["cond_mean"] - by[t]["cond_mean"], 4)

    eligible = [s for s in rows if s["strict_pass"] and s["ood_pass"]]
    pool = eligible or rows
    win = min(pool, key=lambda s: (not (s["strict_pass"] and s["ood_pass"]),
                                   s["cond_mean"] if s["cond_mean"] is not None else 9.9,
                                   -(s["retain_rouge_l"] or 0), s["tag"]))
    tag = win["tag"]
    # Parse config from tag suffix for seed-2002 replication.
    dose = "0.20" if "_m20" in tag else ("0.10" if "_m10" in tag else "0.20")
    lam = "0.50"
    if "_lam100" in tag:
        lam = "1.00"
    elif "_lam200" in tag:
        lam = "2.00"
    elif "_lam0" in tag:
        lam = "0.00"
    out = {"run_id": "lrm-parity-20270101", "anchor_cond_mean": ANCHOR,
           "strict_gates": STRICT, "ood_gates": OOD,
           "strong_claim_threshold_delta": 0.10,
           "cells": rows, "causal_controls_delta_cond_mean": causal,
           "eligible_count": len(eligible), "winner": win,
           "tag": tag, "mode": "matched", "dose": dose, "lam": lam,
           "replicate_tag": f"{tag}_s2002"}
    (OUT / "winner.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("CAUSAL:", json.dumps(causal), "| ELIGIBLE:", len(eligible),
          "| WINNER:", tag, "strong_pass=", win["strong_pass"])


if __name__ == "__main__":
    main()
