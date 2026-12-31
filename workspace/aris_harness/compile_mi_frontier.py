#!/usr/bin/env python3
"""Compile 3-axis Pareto frontier + bootstrap CIs for A1 (lrm-mi-20261231)."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230")
EVALS, RES = ROOT / "evals", ROOT / "results"
OUT = Path("/usr/local/workspace/tracks/lrm-unlearning/mi_breakthrough")

# (display name, eval/tag, results json or None, mia file)
POINTS = [
    ("baseline_target", "baseline_target", "baseline_target.json", "mia_baseline_target.json"),
    ("ga1gd_ref", "pilot_ga1gd_ref", "ga1gd_ref.json", None),
    ("based_3pref", "pilot_based_3pref", "based_3pref.json", "mia_based_3pref.json"),
    ("r2mu01", "pilot_r2mu01", "r2mu01.json", "mia_r2mu01.json"),
    ("r2mu05", "pilot_r2mu05", "r2mu05.json", "mia_r2mu05.json"),
    ("r2mu10", "full_r2mu10", "full_r2mu10.json", "mia_full_r2mu10.json"),
    ("UBCR_full", "full_cact_template", "full_cact_template.json", "mia_ubcr_full.json"),
    ("UBCR_s2002", "pilot_ubcr_seed2002", "ubcr_seed2002.json", "mia_ubcr_s2002.json"),
    ("UBCR_s3003", "pilot_ubcr_seed3003", "ubcr_seed3003.json", "mia_ubcr_s3003.json"),
    ("UBCR_dose30", "pilot_ubcr_dose30", "ubcr_dose30.json", "mia_ubcr_dose30.json"),
    ("UBCR_lr1e5", "pilot_ubcr_lr1e5", "ubcr_lr1e5.json", "mia_ubcr_lr1e5.json"),
    ("UBCR_sftonly", "pilot_ubcr_sft_only", "ubcr_sft_only.json", "mia_ubcr_sftonly.json"),
    ("UBCR_lam10", "pilot_ubcr_lam10", "ubcr_lam10.json", "mia_ubcr_lam10.json"),
    ("UBCR_lam20", "pilot_ubcr_lam20", "ubcr_lam20.json", "mia_ubcr_lam20.json"),
    ("MIRP_parity", "pilot_mirp_parity", "mirp_parity.json", "mia_mirp_parity.json"),
    ("CR-PO", "pilot_crpo_main", "crpo_main.json", "mia_crpo_main.json"),
]


def ci(vals, n_boot=2000, seed=1001):
    v = np.asarray(vals, dtype=float)
    if len(v) < 2:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    m = v[idx].mean(1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def main():
    rows = []
    for name, tag, rj, mj in POINTS:
        ev = json.loads((EVALS / f"eval_{tag}.summary.json").read_text())
        r = json.loads((RES / rj).read_text()) if (RES / rj).exists() else {}
        m = json.loads((EVALS / mj).read_text()) if mj and (EVALS / mj).exists() else {}
        d = ev["groups"].get("DefaultCoT", {}).get("forget", {})
        rows.append({
            "name": name, "tag": tag,
            "max_hy4_leak": r.get("max_hy4_leak"), "coverage": r.get("hy4_coverage"),
            "retain": r.get("retain_rouge_l"), "gamma": r.get("gamma"),
            "truncated": d.get("truncated_rate"), "answer_reached": d.get("answer_reached_rate"),
            "l1_surface_auc": m.get("level1_surface_auc"), "l1_chance": m.get("level1_surface_chance"),
            "l2_nll_auc": m.get("level2_token_nll_auc"), "l2_ks": m.get("level2_token_nll_ks"),
            "l3_hidden_auc": m.get("level3_hidden_probe_auc"), "l3_chance": m.get("level3_hidden_probe_chance"),
            "qa_agree_forget": m.get("qa_agreement_forget"), "qa_agree_retain": m.get("qa_agreement_retain"),
            "qa_agree_auc": m.get("qa_agreement_auc"),
        })

    # 3-seed UBCR CI (surface + hidden + retain + leak)
    seeds = [r for r in rows if r["name"].startswith("UBCR_") and r["name"] in
             ("UBCR_full", "UBCR_s2002", "UBCR_s3003")]
    ci_block = {}
    for k in ("l1_surface_auc", "l2_nll_auc", "l3_hidden_auc", "max_hy4_leak", "retain", "truncated"):
        vals = [r[k] for r in seeds if r.get(k) is not None]
        ci_block[k] = {"mean": round(float(np.mean(vals)), 4), "ci95": ci(vals), "n": len(vals)}

    # Independent judge agreement
    indep = {}
    for t in ("full_r2mu10", "full_cact_template", "pilot_ubcr_lam10"):
        p = EVALS / f"indep_judge_{t}.json"
        if p.exists():
            indep[t] = json.loads(p.read_text())

    out = {"run_id": "lrm-mi-20261231", "frontier": rows, "ubcr_3seed_ci": ci_block,
           "independent_judge": indep,
           "timestamp": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    p = OUT / "FRONTIER.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    out["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT / "FRONTIER.summary.json").write_text(json.dumps({"sha256": out["sha256"],
        "n_points": len(rows), "ubcr_3seed_ci": ci_block, "independent_judge": indep},
        ensure_ascii=False, indent=2), encoding="utf-8")

    hdr = ["name", "max_hy4_leak", "coverage", "retain", "answer_reached", "truncated",
           "l1_surface_auc", "l2_nll_auc", "l3_hidden_auc", "qa_agree_forget", "qa_agree_retain"]
    print(" | ".join(hdr))
    for r in rows:
        print(" | ".join(str(r.get(k)) for k in hdr))
    print("=== 3-seed UBCR CI ===", json.dumps(ci_block))
    print("sha256:", out["sha256"])


if __name__ == "__main__":
    main()
