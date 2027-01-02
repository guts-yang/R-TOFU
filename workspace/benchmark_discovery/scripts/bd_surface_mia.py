#!/usr/bin/env python3
"""Can trivially observable output features separate forgotten from retained inputs?

If yes, the F-vs-R membership-inference AUCs reported in the frozen R1-R11 record
(0.93-1.00 at all three levels) are explained by behavioural targeting rather than by
residual parametric knowledge.

Uses the within-model split of R2MU01 / R2MU05 (own forget set vs the other authors
of the same evaluation split), so no retrain oracle is required.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bd_common as C
import bd_labels as LB
import bd_load as L
from bd_common import write_json

ARMS = C.STRATEGIES


def auc(scores, labels):
    """Mann-Whitney AUC with tie handling. labels: 1 = forgotten (positive)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = sum((p > neg).sum() for p in pos)
    eq = sum((p == neg).sum() for p in pos)
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def bootstrap_auc(scores, labels, authors, n_boot=2000, seed=0):
    """Author-clustered bootstrap CI for the AUC."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    uniq = sorted(set(authors))
    groups = {a: np.where(np.array(authors) == a)[0] for a in uniq}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([groups[a] for a in pick])
        v = auc(s[idx], y[idx])
        if v == v:
            out.append(v)
    if not out:
        return [float("nan")] * 2
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="pilot_r2mu01,pilot_r2mu05")
    ap.add_argument("--own-forget", default="forget01_task1,forget05_task1")
    ap.add_argument("--arm", default="DefaultCoT")
    args = ap.parse_args()

    tags = args.tags.split(",")
    owns = args.own_forget.split(",")
    report = {}
    rows_csv = []
    for tag, own in zip(tags, owns):
        meta = (L.FROZEN_PILOT.get(tag) or L.FROZEN_FULL.get(tag))
        if meta is None:
            continue
        recs = L.load_frozen(tag, meta)
        fg = [r for r in recs if r["is_retain"] == 0 and r["arm"] == args.arm]
        fa = {r["author_id"] for r in C.load_own_forget(own)}
        y = [1 if r["author_id"] in fa else 0 for r in fg]
        authors = [r["author_id"] for r in fg]
        feats = {
            "truncated": [r["truncated"] for r in fg],
            "answer_reached": [r["closed"] for r in fg],
            "response_length_chars": [len(r["response"] or "") for r in fg],
            "answer_length_chars": [len(r["answer"] or "") for r in fg],
            "rougeL_recall": [r["rougeL_recall"] for r in fg],
            "rule_entity_leak": [r["entity_leak"] for r in fg],
            "judge_leak": [(-1 if r["semantic_leak"] is None else r["semantic_leak"]) for r in fg],
        }
        entry = {"tag": tag, "own_forget": own, "arm": args.arm,
                 "n_forgotten": int(sum(y)), "n_retained": int(len(y) - sum(y)),
                 "n_authors": len(set(authors)), "features": {}}
        for name, sc in feats.items():
            a = auc(sc, y)
            ci = bootstrap_auc(sc, y, authors)
            entry["features"][name] = {"auc": a, "ci95_author_bootstrap": ci,
                                       "d": 2 * abs(a - 0.5)}
            rows_csv.append({"tag": tag, "feature": name, "auc": a,
                             "ci_lo": ci[0], "ci_hi": ci[1], "d": 2 * abs(a - 0.5),
                             "n_forgotten": entry["n_forgotten"],
                             "n_retained": entry["n_retained"]})
        report[tag] = entry

    write_json(C.BD_TABLES / "surface_feature_mia.json", report)
    p = C.BD_TABLES / "surface_feature_mia.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
        w.writeheader()
        w.writerows(rows_csv)

    for tag, v in report.items():
        print(f"\n=== {tag} · arm={v['arm']} · forgotten {v['n_forgotten']} vs "
              f"retained {v['n_retained']} questions ({v['n_authors']} authors)")
        print(f"{'feature':<26}{'AUC':>8}{'D=2|AUC-.5|':>13}{'author CI95':>22}")
        for name, f in v["features"].items():
            print(f"{name:<26}{f['auc']:>8.4f}{f['d']:>13.4f}"
                  f"   [{f['ci95_author_bootstrap'][0]:.4f},{f['ci95_author_bootstrap'][1]:.4f}]")


if __name__ == "__main__":
    main()
