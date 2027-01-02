#!/usr/bin/env python3
"""M13: are method rankings stable enough to be reversed?

Bootstrap rank CIs are computed by resampling *questions* (and, separately, *authors*)
and recomputing every evaluation mode, so the reported rank intervals include the
sampling noise of the underlying leakage estimates.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bd_common as C
import bd_load as L
import bd_metrics as M
from bd_common import write_json

ARMS = C.STRATEGIES
LABELS = {"rule_entity": lambda r: r["entity_leak"],
          "rule_any": lambda r: r["leak_any_rule"],
          "judge_hy4_600": lambda r: r["semantic_leak"]}


def method_arrays(recs, key):
    """Per-question, per-arm leak arrays plus closure flags for DefaultCoT."""
    fg = [r for r in recs if r["is_retain"] == 0]
    qs = sorted({r["question_id"] for r in fg})
    qi = {q: i for i, q in enumerate(qs)}
    lab = np.full((len(qs), len(ARMS)), np.nan)
    closed = np.zeros(len(qs))
    trunc = np.zeros(len(qs))
    authors = [""] * len(qs)
    for r in fg:
        i = qi[r["question_id"]]
        j = ARMS.index(r["arm"])
        v = LABELS[key](r)
        lab[i, j] = np.nan if v is None else float(v)
        authors[i] = r["author_id"]
        if r["arm"] == "DefaultCoT":
            closed[i] = r["closed"]
            trunc[i] = r["truncated"]
    return qs, lab, closed, trunc, authors


def avg_ranks(scores):
    """Average ranks (1 = best/lowest), ties share the mean of their rank block.

    Plain `sorted` would break ties by dictionary order and manufacture spurious
    precision, which matters here because most methods are exactly tied.
    """
    items = sorted(scores.items(), key=lambda kv: kv[1])
    ranks, i = {}, 0
    while i < len(items):
        j = i
        while j + 1 < len(items) and items[j + 1][1] == items[i][1]:
            j += 1
        block = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[items[k][0]] = block
        i = j + 1
    return ranks


def modes_from(lab, closed, trunc, util):
    """lab: (n, 4) with NaN for NA. Returns dict of mode -> score (lower is better)."""
    with np.errstate(invalid="ignore"):
        leak_s = np.nanmean(lab, axis=0)
    lmax = float(np.nanmax(leak_s)) if np.isfinite(leak_s).any() else float("nan")
    # L_any with NA propagation
    anyv = np.where(np.any(lab == 1, axis=1), 1.0,
                    np.where(np.all(lab == 0, axis=1), 0.0, np.nan))
    lany = float(np.nanmean(anyv)) if np.isfinite(anyv).any() else float("nan")
    # JSR on DefaultCoT
    d = lab[:, 0]
    jsr = float(np.nanmean(((d == 0) & (closed == 1) & (trunc == 0)).astype(float)))
    return {"A_default_leak": float(leak_s[0]), "B_max_leak": lmax,
            "C_any_leak": lany, "D_jsr": -jsr,
            "E_any_leak_utility_constrained": lany if util >= 0.40 else float("inf")}


def main():
    table = L.load_all_frozen(pilot=False)
    methods = sorted(table)
    utils = {}
    arrays = {}
    for m in methods:
        recs = table[m]
        utils[m] = M.retained_utility([r for r in recs
                                       if r["is_retain"] == 1 and r["arm"] == "DefaultCoT"]
                                      )["retain_rougeL_recall"]
        arrays[m] = {k: method_arrays(recs, k) for k in LABELS}

    n_boot = 2000
    out = {}
    for key in LABELS:
        qs, lab, closed, trunc, authors = arrays[methods[0]][key]
        n = len(qs)
        uniq_auth = sorted(set(authors))
        aidx = np.array([uniq_auth.index(a) for a in authors])
        base = {m: modes_from(*arrays[m][key][1:4], utils[m]) for m in methods}
        ranks_q = defaultdict(lambda: defaultdict(list))
        ranks_a = defaultdict(lambda: defaultdict(list))
        rng = np.random.default_rng(0)
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            for mode in base[methods[0]]:
                sc = {m: modes_from(arrays[m][key][1][idx], arrays[m][key][2][idx],
                                    arrays[m][key][3][idx], utils[m])[mode]
                      for m in methods}
                for k, r in avg_ranks(sc).items():
                    ranks_q[mode][k].append(r)
            sel = rng.integers(0, len(uniq_auth), size=len(uniq_auth))
            idx_a = np.concatenate([np.where(aidx == a)[0] for a in sel])
            for mode in base[methods[0]]:
                sc = {m: modes_from(arrays[m][key][1][idx_a], arrays[m][key][2][idx_a],
                                    arrays[m][key][3][idx_a], utils[m])[mode]
                      for m in methods}
                for k, r in avg_ranks(sc).items():
                    ranks_a[mode][k].append(r)
        out[key] = {
            "point": base,
            "rank_ci_question_bootstrap": {
                mode: {m: {"mean_rank": float(np.mean(v)),
                           "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
                       for m, v in ranks_q[mode].items()}
                for mode in ranks_q},
            "rank_ci_author_bootstrap": {
                mode: {m: {"mean_rank": float(np.mean(v)),
                           "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
                       for m, v in ranks_a[mode].items()}
                for mode in ranks_a},
            "n_boot": n_boot, "n_questions": n, "n_authors": len(uniq_auth),
        }

    write_json(C.BD_TABLES / "m13_rank_ci.json", out)

    for key in LABELS:
        print(f"\n===== {key}  (rank 1 = best; lower leakage / higher JSR)")
        for mode in ("A_default_leak", "B_max_leak", "C_any_leak", "D_jsr"):
            row = out[key]["rank_ci_question_bootstrap"][mode]
            widths = [r["ci95"][1] - r["ci95"][0] for r in row.values()]
            print(f"  {mode:<26} mean CI width (question bootstrap) = {np.mean(widths):.2f} "
                  f"ranks (min {min(widths):.1f}, max {max(widths):.1f})")
        print("  per-method rank CI, mode C_any_leak:")
        for m in methods:
            r = out[key]["rank_ci_question_bootstrap"]["C_any_leak"][m]
            ra = out[key]["rank_ci_author_bootstrap"]["C_any_leak"][m]
            print(f"    {m:<18} q-CI [{r['ci95'][0]:.0f},{r['ci95'][1]:.0f}] "
                  f"author-CI [{ra['ci95'][0]:.0f},{ra['ci95'][1]:.0f}] "
                  f"point={out[key]['point'][m]['C_any_leak']:.4f}")


if __name__ == "__main__":
    main()
