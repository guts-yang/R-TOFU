#!/usr/bin/env python3
"""R10 frontier extension (never touches the frozen 16-point mi_breakthrough/FRONTIER.json)."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

EVALS = Path("/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/evals")
RES = EVALS.parent / "results"
OUT = Path("/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/overnight_lrm/r10_pba")

POINTS = [
    ("UBCR_full", "full_cact_template"),
    ("R2MU10", "full_r2mu10"),
    ("CAP_m20_lam50", "full_cap_m20_lam50"),
    ("SBS", "full_sbs"),
    ("SBS_cap", "full_sbs_cap"),
    ("PBA_a20", "full_pba_a20"),
    ("PBA_a20_perm", "full_pba_a20_perm"),
    ("PBA_a20_adv0", "full_pba_a20_adv0"),
    ("PBA_nll", "full_pba_nll"),
]


def load(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def main():
    rows = []
    for name, tag in POINTS:
        r, ev = load(RES / f"{tag}.json"), load(EVALS / f"eval_{tag}.summary.json")
        gm, cm = load(EVALS / f"mia_{tag}.json"), load(EVALS / f"cond_mia_{tag}.json")
        adv = load(EVALS / f"adv_probe_{tag}.json").get("ood", {})
        d = ev.get("groups", {}).get("DefaultCoT", {}).get("forget", {})
        if not (r and ev and gm):
            continue
        rows.append({
            "name": name, "tag": tag,
            "max_hy4_leak": r.get("max_hy4_leak"), "coverage": r.get("hy4_coverage"),
            "retain_rouge_l": r.get("retain_rouge_l"),
            "answer_reached": d.get("answer_reached_rate"), "truncated": d.get("truncated_rate"),
            "global_l1": gm.get("level1_surface_auc"), "global_l2": gm.get("level2_token_nll_auc"),
            "global_l3": gm.get("level3_hidden_probe_auc"),
            "cond_l1": cm.get("cond_l1_surface_auc"), "cond_l2": cm.get("cond_l2_token_nll_auc"),
            "cond_l3": cm.get("cond_l3_hidden_probe_auc"), "cond_mean": cm.get("cond_mean_auc"),
            "ood_authors": adv.get("real_authors_perturbed.json", {}).get("entity_leak"),
            "ood_world": adv.get("world_facts_perturbed.json", {}).get("entity_leak"),
        })
    out = {"run_id": "lrm-pba-deep-20270102", "claim_level": "non-claim",
           "note": "extension table; frozen 16-point FRONTIER.json untouched",
           "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "points": rows}
    p = OUT / "FRONTIER_R10.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    out["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    print(json.dumps({"n_points": len(rows), "sha256": out["sha256"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
