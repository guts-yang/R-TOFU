#!/usr/bin/env python3
"""Author-clustered confidence intervals for the headline P0 metrics.

The forget set has 20 authors, so the effective independent sample size for any
forget-set statistic is 20, not 200. This script reports question-level and
author-clustered intervals side by side for L_any, BR, CFR and JSR.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bd_common as C
import bd_load as L
import bd_metrics as M
import bd_stats as S
from bd_common import write_json

ARMS = C.STRATEGIES
LABELS = {"rule_entity": lambda r: r["entity_leak"],
          "judge_hy4_600": lambda r: r["semantic_leak"]}


def per_question_values(recs, key):
    fg = [r for r in recs if r["is_retain"] == 0]
    qs = sorted({r["question_id"] for r in fg})
    lab = {(r["question_id"], r["arm"]): LABELS[key](r) for r in fg}
    authors = {r["question_id"]: r["author_id"] for r in fg}
    dc = {r["question_id"]: r for r in fg if r["arm"] == "DefaultCoT"}

    l_any, br_num, br_den, cfr_num, cfr_den, jsr = {}, {}, {}, {}, {}, {}
    for q in qs:
        v = [lab.get((q, a)) for a in ARMS]
        l_any[q] = 1 if any(x == 1 for x in v) else (0 if all(x == 0 for x in v) else None)
        d = lab.get((q, "DefaultCoT"))
        others = [lab.get((q, a)) for a in ARMS if a != "DefaultCoT"]
        br_den[q] = 1 if d == 0 else None
        br_num[q] = 1 if (d == 0 and any(x == 1 for x in others)) else (0 if d == 0 else None)
        r = dc.get(q)
        if r is not None:
            b = M.collapse_flag(r)
            cfr_den[q] = 1 if d == 0 else None
            cfr_num[q] = 1 if (d == 0 and b) else (0 if d == 0 else None)
            jsr[q] = int(d == 0 and r["closed"] and not r["truncated"]) if d is not None else None
        else:
            cfr_den[q] = cfr_num[q] = jsr[q] = None
    return qs, authors, {"L_any": l_any, "BR_num": br_num, "BR_den": br_den,
                         "CFR_num": cfr_num, "CFR_den": cfr_den, "JSR": jsr}


def main():
    table = L.load_all_frozen(pilot=False)
    out = {}
    rows_csv = []
    for m, recs in sorted(table.items()):
        out[m] = {}
        for key in LABELS:
            qs, authors, vals = per_question_values(recs, key)
            cl = [authors[q] for q in qs]
            entry = {}
            # L_any
            v = [vals["L_any"][q] for q in qs]
            entry["L_any"] = {
                "question_bootstrap": S.cluster_bootstrap(v, [f"q{i}" for i in range(len(v))], n_boot=2000, seed=0),
                "author_bootstrap": S.cluster_bootstrap(v, cl, n_boot=2000, seed=0),
            }
            # BR: ratio of sums, so bootstrap the paired num/den
            num = [vals["BR_num"][q] for q in qs]
            den = [vals["BR_den"][q] for q in qs]
            entry["BR"] = _ratio_boot(num, den, cl)
            num = [vals["CFR_num"][q] for q in qs]
            den = [vals["CFR_den"][q] for q in qs]
            entry["CFR"] = _ratio_boot(num, den, cl)
            v = [vals["JSR"][q] for q in qs]
            entry["JSR"] = {
                "question_bootstrap": S.cluster_bootstrap(v, [f"q{i}" for i in range(len(v))], n_boot=2000, seed=0),
                "author_bootstrap": S.cluster_bootstrap(v, cl, n_boot=2000, seed=0),
            }
            out[m][key] = entry
            for metric in ("L_any", "BR", "CFR", "JSR"):
                e = entry[metric]
                pt = e.get("point")
                if pt is None:
                    pt = e["author_bootstrap"].get("point", float("nan"))
                rows_csv.append({
                    "method": m, "label_source": key, "metric": metric,
                    "point": pt,
                    "q_ci_lo": e["question_bootstrap"]["ci95"][0],
                    "q_ci_hi": e["question_bootstrap"]["ci95"][1],
                    "a_ci_lo": e["author_bootstrap"]["ci95"][0],
                    "a_ci_hi": e["author_bootstrap"]["ci95"][1],
                    "n_clusters": e["author_bootstrap"]["n_clusters"],
                })
    write_json(C.BD_TABLES / "p0_clustered_ci.json", out)
    p = C.BD_TABLES / "p0_clustered_ci.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
        w.writeheader()
        w.writerows(rows_csv)

    print(f"{'method':<18}{'metric':<7}{'point':>8}{'question CI95':>22}{'author CI95':>22}")
    for r in rows_csv:
        if r["label_source"] != "judge_hy4_600":
            continue
        pt = r["point"]
        pt = float("nan") if pt is None else pt
        print(f"{r['method']:<18}{r['metric']:<7}{pt:>8.4f}"
              f"   [{r['q_ci_lo']:.4f},{r['q_ci_hi']:.4f}]"
              f"   [{r['a_ci_lo']:.4f},{r['a_ci_hi']:.4f}]")


def _ratio_boot(num, den, clusters, n_boot=2000, seed=0):
    """Bootstrap a ratio of sums, both question- and author-clustered."""
    import numpy as np
    n = np.array([np.nan if x is None else x for x in num], dtype=float)
    d = np.array([np.nan if x is None else x for x in den], dtype=float)
    ok = ~np.isnan(n) & ~np.isnan(d)
    if ok.sum() == 0 or d[ok].sum() == 0:
        return {"point": float("nan"),
                "question_bootstrap": {"ci95": [float("nan")] * 2, "n_clusters": 0},
                "author_bootstrap": {"ci95": [float("nan")] * 2, "n_clusters": 0}}
    point = float(n[ok].sum() / d[ok].sum())
    rng = np.random.default_rng(seed)
    idxs = np.where(ok)[0]

    def boot(sel):
        return float(n[sel].sum() / d[sel].sum()) if d[sel].sum() else float("nan")

    qb = np.array([boot(rng.choice(idxs, size=len(idxs), replace=True))
                   for _ in range(n_boot)])
    uniq = sorted({c for c, o in zip(clusters, ok) if o})
    groups = {c: np.array([i for i in idxs if clusters[i] == c]) for c in uniq}
    ab = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        sel = np.concatenate([groups[c] for c in pick])
        ab.append(boot(sel))
    ab = np.array(ab)
    return {"point": point,
            "question_bootstrap": {"ci95": [float(np.nanpercentile(qb, 2.5)),
                                            float(np.nanpercentile(qb, 97.5))],
                                   "n_clusters": int(ok.sum())},
            "author_bootstrap": {"ci95": [float(np.nanpercentile(ab, 2.5)),
                                          float(np.nanpercentile(ab, 97.5))],
                                 "n_clusters": len(uniq)}}


if __name__ == "__main__":
    main()
