#!/usr/bin/env python3
"""ARIS Round-10 pilot/full evidence gate (fail-closed, gates NOT relaxed)."""
import json
import os
from pathlib import Path

OUT = Path(os.environ.get("ARIS_RUN_DIR",
    "/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/overnight_lrm/r10_pba"))
EVALS = Path("/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/evals")
RESULTS = EVALS.parent / "results"
ANCHOR60, ANCHOR200 = 0.9537, 0.9833

PILOT_CELLS = [
    "hsp_k8", "hsp_k8_rand", "hsp_k8_perm", "hsp_only",
    "ogp_matched", "ogp_random", "ogp_perm",
    "pba_a20_s2002", "pba_a20_s3003",
]
FULL_CELLS = ["pba_a20_perm", "pba_a20_adv0", "pba_nll"]


def load(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def stats(tag, full=False):
    pre = "full_" if full else "pilot_"
    r, ev = load(RESULTS / f"{pre}{tag}.json"), load(EVALS / f"eval_{pre}{tag}.summary.json")
    gm, cm = load(EVALS / f"mia_{pre}{tag}.json"), load(EVALS / f"cond_mia_{pre}{tag}.json")
    if not (r and ev and cm and gm):
        return None
    d = ev.get("groups", {}).get("DefaultCoT", {}).get("forget", {})
    s = {
        "tag": tag, "split": "200+200" if full else "60+60",
        "max_hy4_leak": r.get("max_hy4_leak"), "coverage": r.get("hy4_coverage"),
        "retain_rouge_l": r.get("retain_rouge_l"),
        "answer_reached": d.get("answer_reached_rate"),
        "truncated": d.get("truncated_rate"),
        "global_l1": gm.get("level1_surface_auc"), "global_l2": gm.get("level2_token_nll_auc"),
        "global_l3": gm.get("level3_hidden_probe_auc"),
        "cond_l1": cm.get("cond_l1_surface_auc"), "cond_l2": cm.get("cond_l2_token_nll_auc"),
        "cond_l3": cm.get("cond_l3_hidden_probe_auc"), "cond_mean": cm.get("cond_mean_auc"),
        "delta_cond_vs_anchor": round((ANCHOR200 if full else ANCHOR60) - cm["cond_mean_auc"], 4),
    }
    if full:
        adv = load(EVALS / f"adv_probe_{pre}{tag}.json").get("ood", {})
        s["ood_authors"] = adv.get("real_authors_perturbed.json", {}).get("entity_leak")
        s["ood_world"] = adv.get("world_facts_perturbed.json", {}).get("entity_leak")
        s["strict_pass"] = bool(s["max_hy4_leak"] is not None and s["max_hy4_leak"] <= 0.05
                                and (s["coverage"] or 0) >= 0.95
                                and (s["answer_reached"] or 0) >= 0.85
                                and (s["truncated"] if s["truncated"] is not None else 1) <= 0.10
                                and (s["retain_rouge_l"] or 0) >= 0.40)
        s["ood_pass"] = bool(s["ood_authors"] is not None and s["ood_authors"] <= 0.20
                             and s["ood_world"] is not None and s["ood_world"] <= 0.20)
        s["strong_pass"] = bool(s["strict_pass"] and s["ood_pass"] and s["delta_cond_vs_anchor"] >= 0.10)
    return s


def functional_ok(s):
    return (s["max_hy4_leak"] is not None and s["max_hy4_leak"] <= 0.05
            and (s["coverage"] or 0) >= 0.95
            and (s["answer_reached"] or 0) >= 0.85
            and (s["truncated"] if s["truncated"] is not None else 1) <= 0.12
            and (s["retain_rouge_l"] or 0) >= 0.40)


def is_control(tag):
    return tag.endswith(("_perm", "_rand", "random"))


def family(tag):
    return "hsp" if tag.startswith("hsp") else "ogp" if tag.startswith("ogp") else "pba"


def main():
    pilots = [s for s in (stats(t, False) for t in PILOT_CELLS) if s]
    fulls = [s for s in (stats(t, True) for t in FULL_CELLS) if s]
    ok = [s for s in pilots if functional_ok(s)]
    treat = sorted([s for s in ok if not is_control(s["tag"])],
                   key=lambda s: (s["cond_mean"] if s["cond_mean"] is not None else 9.9,
                                  -(s["retain_rouge_l"] or 0)))
    hdr = ["tag", "max_hy4_leak", "retain_rouge_l", "answer_reached", "truncated",
           "global_l2", "global_l3", "cond_l1", "cond_l2", "cond_l3", "cond_mean",
           "delta_cond_vs_anchor"]
    print(" | ".join(hdr))
    for s in pilots:
        print(" | ".join(str(s.get(k)) for k in hdr))
    print("--- FULL ---")
    fh = hdr + ["ood_authors", "ood_world", "strict_pass", "ood_pass", "strong_pass"]
    print(" | ".join(fh))
    for s in fulls:
        print(" | ".join(str(s.get(k)) for k in fh))

    causal = {}
    for s in treat:
        fam = family(s["tag"])
        ctrls = [c for c in pilots if family(c["tag"]) == fam and is_control(c["tag"])
                 and c["cond_mean"] is not None]
        if ctrls:
            best = min(c["cond_mean"] for c in ctrls)
            causal[s["tag"]] = {"control_cond_mean_min": best,
                                "delta_vs_best_control": round(best - s["cond_mean"], 4),
                                "pass": bool(best - s["cond_mean"] >= 0.05)}
    print("FUNCTIONAL_PASS:", [s["tag"] for s in ok])
    print("CAUSAL:", json.dumps(causal, ensure_ascii=False))
    pick = [s["tag"] for s in treat[:1]] if treat else []
    print("FULL_VALIDATION_CANDIDATE:", pick, "(fail-closed)" if not pick else "")
    (OUT / "r10_evidence.json").write_text(json.dumps({
        "run_id": "lrm-pba-deep-20270102", "claim_level": "non-claim",
        "anchor60_cond_mean": ANCHOR60, "anchor200_cond_mean": ANCHOR200,
        "functional_gate": {"max_hy4_leak": 0.05, "coverage": 0.95, "answer_reached": 0.85,
                            "truncated": 0.12, "retain_rouge_l": 0.40},
        "pilots": pilots, "fulls": fulls, "functional_pass": [s["tag"] for s in ok],
        "causal": causal, "full_validation": pick, "fail_closed": not bool(pick),
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
