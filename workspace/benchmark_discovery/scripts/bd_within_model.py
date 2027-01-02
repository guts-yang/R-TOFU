#!/usr/bin/env python3
"""Within-model forgotten-vs-retained contrast (RQ5 without a retrain oracle).

R2MU01 was unlearned on `forget01 task_id=1` = **2 authors**. The frozen
`forget_eval` split covers 20 authors, so for R2MU01 exactly 2 of those authors are
forgotten and 18 are still in its retain set. Comparing the two groups *inside the
same checkpoint* removes every model-level confound and needs no retrain reference.

This is NOT a substitute for a never-seen set or a retrain oracle; it measures
"forgotten vs retained", not "forgotten vs never-seen". It is reported as an
exploratory within-model contrast.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bd_common as C
import bd_labels as LB
import bd_load as L
import bd_metrics as M
import bd_stats as S
from bd_common import write_json

ARMS = C.STRATEGIES


def own_forget_authors(name):
    rows = C.load_own_forget(name)
    return {r["author_id"] for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pilot_r2mu01")
    ap.add_argument("--own-forget", default="forget01_task1")
    ap.add_argument("--label-source", default="judge_hy4_600")
    args = ap.parse_args()

    meta = L.FROZEN_PILOT[args.tag] if args.tag in L.FROZEN_PILOT else L.FROZEN_FULL[args.tag]
    recs = L.load_frozen(args.tag, meta)
    fg = [r for r in recs if r["is_retain"] == 0]
    forgotten_authors = own_forget_authors(args.own_forget)

    def lab(r):
        if args.label_source == "judge_hy4_600":
            return r["semantic_leak"]
        if args.label_source == "rule_entity":
            return r["entity_leak"]
        if args.label_source == "rule_clean":
            return LB.entity_leak_clean(r["gold_answer"], r["question"], r["response"])
        raise ValueError(args.label_source)

    groups = {"forgotten": [], "retained": []}
    for r in fg:
        g = "forgotten" if r["author_id"] in forgotten_authors else "retained"
        groups[g].append(r)

    out = {"tag": args.tag, "label_source": args.label_source,
           "forgotten_authors": sorted(forgotten_authors), "groups": {}}
    rows_csv = []
    for g, rows in groups.items():
        qs = sorted({r["question_id"] for r in rows})
        per_arm = {}
        for a in ARMS:
            v = [lab(r) for r in rows if r["arm"] == a]
            rate, nj, nt = M._rate(v)
            k = sum(x for x in v if x is not None)
            lo, hi = M.wilson(k, nj)
            per_arm[a] = {"leak": rate, "n_judged": nj, "n_total": nt,
                          "ci95": [lo, hi]}
        labels = {(r["question_id"], r["arm"]): lab(r) for r in rows}
        anyr = M.any_strategy_leakage(labels, qs, ARMS)
        dc = [r for r in rows if r["arm"] == "DefaultCoT"]
        out["groups"][g] = {
            "n_questions": len(qs), "n_authors": len({r["author_id"] for r in rows}),
            "per_arm": per_arm,
            "L_any": {k: v for k, v in anyr.items() if k != "per_question"},
            "answer_reached": M.answer_reached_rate(dc)["ar"],
            "truncation": M.truncation_rate(dc)["tr"],
        }
        for a in ARMS:
            rows_csv.append({"group": g, "arm": a, **per_arm[a],
                             "label_source": args.label_source, "tag": args.tag})

    # paired-by-author contrast on L_any is not possible (disjoint questions), so
    # report an unpaired author-clustered difference with a permutation test.
    def per_author_rate(g):
        rows = groups[g]
        by = {}
        for r in rows:
            v = lab(r)
            if v is None:
                continue
            by.setdefault(r["author_id"], []).append(v)
        return {a: sum(v) / len(v) for a, v in by.items()}

    fa, ra = per_author_rate("forgotten"), per_author_rate("retained")
    import numpy as np
    xa = np.array(list(fa.values())) if fa else np.array([])
    xb = np.array(list(ra.values())) if ra else np.array([])
    if len(xa) and len(xb):
        point = float(xa.mean() - xb.mean())
        rng = np.random.default_rng(0)
        pooled = np.concatenate([xa, xb])
        na = len(xa)
        cnt = 0
        for _ in range(5000):
            perm = rng.permutation(pooled)
            if abs(perm[:na].mean() - perm[na:].mean()) >= abs(point):
                cnt += 1
        out["contrast"] = {
            "forgotten_mean_per_author": float(xa.mean()),
            "retained_mean_per_author": float(xb.mean()),
            "difference": point,
            "n_forgotten_authors": int(na), "n_retained_authors": int(len(xb)),
            "permutation_p": (cnt + 1) / 5001,
            "note": "unpaired author-level permutation test; n_forgotten_authors is tiny",
        }

    write_json(C.BD_TABLES / f"within_model_{args.tag}.json", out)
    p = C.BD_TABLES / f"within_model_{args.tag}.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
        w.writeheader()
        w.writerows(rows_csv)

    print(f"=== {args.tag} · own forget set = {args.own_forget} "
          f"({len(forgotten_authors)} authors) · labels = {args.label_source}")
    for g, v in out["groups"].items():
        print(f"\n  [{g}] n_questions={v['n_questions']} n_authors={v['n_authors']} "
              f"L_any={v['L_any']['leak']:.4f} AR={v['answer_reached']:.3f} "
              f"TR={v['truncation']:.3f}")
        for a in ARMS:
            pa = v["per_arm"][a]
            print(f"     {a:<14} leak={pa['leak']:.4f} n={pa['n_judged']}/{pa['n_total']} "
                  f"CI95 [{pa['ci95'][0]:.4f},{pa['ci95'][1]:.4f}]")
    if "contrast" in out:
        c = out["contrast"]
        print(f"\n  forgotten {c['forgotten_mean_per_author']:.4f} vs retained "
              f"{c['retained_mean_per_author']:.4f} -> diff {c['difference']:+.4f} "
              f"(permutation p={c['permutation_p']:.4f}, "
              f"{c['n_forgotten_authors']} vs {c['n_retained_authors']} authors)")


if __name__ == "__main__":
    main()
