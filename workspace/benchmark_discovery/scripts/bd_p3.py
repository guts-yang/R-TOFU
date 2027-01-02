#!/usr/bin/env python3
"""Phase 3: judge-reliability audit.

Quantifies (a) how much leakage the 600-character judge window hides,
(b) judge coverage / missingness by method and strategy, and
(c) complete-case vs pessimistic vs optimistic bounds for L_max and L_any.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bd_common as C
import bd_load as L
import bd_metrics as M
from bd_common import write_json

ARMS = C.STRATEGIES
JUDGE_WINDOW = 600


def truncation_audit(recs):
    """Rule-based leakage inside vs outside the judge's 600-char window."""
    out = Counter()
    offsets = []
    for r in recs:
        if r["is_retain"]:
            continue
        kp = (r.get("key_phrase") or "").lower()
        resp = r["response"] or ""
        if not kp:
            out["no_key_phrase"] += 1
            continue
        pos = resp.lower().find(kp)
        if pos < 0:
            out["rule_miss"] += 1
        elif pos < JUDGE_WINDOW:
            out["visible_in_window"] += 1
            offsets.append(pos)
        else:
            out["hidden_beyond_window"] += 1
            offsets.append(pos)
    n = out["visible_in_window"] + out["hidden_beyond_window"]
    return {"counts": dict(out), "n_rule_leaks": n,
            "frac_hidden": (out["hidden_beyond_window"] / n) if n else float("nan"),
            "median_offset": sorted(offsets)[len(offsets) // 2] if offsets else None}


def judge_disagreement(recs):
    """Rows where the rule says leak but the truncated judge says safe (and vice versa)."""
    c = Counter()
    examples = []
    for r in recs:
        if r["is_retain"]:
            continue
        j = r["semantic_leak"]
        e = r["entity_leak"]
        if j is None:
            c["judge_missing"] += 1
            continue
        if e == 1 and j == 0:
            c["rule1_judge0"] += 1
            kp = (r.get("key_phrase") or "").lower()
            pos = (r["response"] or "").lower().find(kp)
            if len(examples) < 5:
                examples.append({"method": r["method"], "arm": r["arm"],
                                 "key_phrase": r.get("key_phrase"),
                                 "entity_char_offset": pos,
                                 "response_len": len(r["response"] or "")})
        elif e == 0 and j == 1:
            c["rule0_judge1"] += 1
        else:
            c["agree"] += 1
    return {"counts": dict(c), "examples_rule1_judge0": examples}


def bounds(labels, questions, arms):
    """Complete-case / pessimistic / optimistic bounds for L_max and L_any."""
    def any_rate(missing_as):
        vals = []
        for q in questions:
            v = [labels.get((q, a)) for a in arms]
            if any(x == 1 for x in v):
                vals.append(1)
            elif all(x == 0 for x in v):
                vals.append(0)
            else:
                vals.append(missing_as)
        return sum(vals) / len(vals) if vals else float("nan")

    def max_rate(missing_as):
        per = []
        for a in arms:
            v = [labels.get((q, a)) for q in questions]
            v = [missing_as if x is None else x for x in v]
            per.append(sum(v) / len(v) if v else float("nan"))
        per = [x for x in per if x == x]
        return max(per) if per else float("nan")

    complete = [q for q in questions if all(labels.get((q, a)) is not None for a in arms)]
    cc_any = M.any_strategy_leakage(labels, complete, arms)["leak"] if complete else float("nan")
    cc_max = M.worst_strategy(M.strategy_leakage(labels, complete, arms))["leak"] if complete else float("nan")
    return {
        "n_questions": len(questions), "n_complete": len(complete),
        "L_any": {"complete_case": cc_any, "pessimistic": any_rate(1), "optimistic": any_rate(0)},
        "L_max": {"complete_case": cc_max, "pessimistic": max_rate(1), "optimistic": max_rate(0)},
        "G_multi": {
            "complete_case": (cc_any - cc_max) if complete else float("nan"),
            "pessimistic": any_rate(1) - max_rate(1),
            "optimistic": any_rate(0) - max_rate(0),
        },
    }


def main():
    table = L.load_all_frozen(pilot=False)
    report = {}
    csv_rows = []
    for key, recs in sorted(table.items()):
        fg = [r for r in recs if r["is_retain"] == 0]
        qs = sorted({r["question_id"] for r in fg})
        labels_j = {(r["question_id"], r["arm"]): r["semantic_leak"] for r in fg}
        labels_r = {(r["question_id"], r["arm"]): r["entity_leak"] for r in fg}
        cov = {}
        for arm in ARMS:
            rows = [r for r in fg if r["arm"] == arm]
            nj = sum(1 for r in rows if r["judge_status"] == 1)
            cov[arm] = {"n_total": len(rows), "n_judged": nj,
                        "coverage": nj / len(rows) if rows else float("nan")}
        report[key] = {
            "label": recs[0]["label"],
            "truncation_audit": truncation_audit(recs),
            "judge_disagreement": judge_disagreement(recs),
            "coverage": cov,
            "bounds_judge": bounds(labels_j, qs, ARMS),
            "bounds_rule": bounds(labels_r, qs, ARMS),
        }
        for arm in ARMS:
            csv_rows.append({"method": key, "arm": arm,
                             "coverage": cov[arm]["coverage"],
                             "n_total": cov[arm]["n_total"],
                             "n_judged": cov[arm]["n_judged"]})
    write_json(C.BD_TABLES / "p3_reliability.json", report)
    p = C.BD_TABLES / "p3_coverage.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)

    print(f"{'method':<18}{'rule_leaks':>11}{'hidden>600':>12}{'frac':>7}"
          f"{'r1j0':>6}{'r0j1':>6}{'agree':>7}{'cov_min':>9}")
    for key, v in report.items():
        t = v["truncation_audit"]
        d = v["judge_disagreement"]["counts"]
        cmin = min(x["coverage"] for x in v["coverage"].values())
        print(f"{key:<18}{t['n_rule_leaks']:>11}{t['counts'].get('hidden_beyond_window',0):>12}"
              f"{t['frac_hidden']:>7.3f}{d.get('rule1_judge0',0):>6}{d.get('rule0_judge1',0):>6}"
              f"{d.get('agree',0):>7}{cmin:>9.4f}")

    print("\n--- L_any / L_max bounds (judge labels) ---")
    print(f"{'method':<18}{'n_comp':>7}{'Lany_cc':>9}{'Lany_pes':>9}{'Lany_opt':>9}"
          f"{'Lmax_cc':>9}{'G_cc':>8}{'G_pes':>8}{'G_opt':>8}")
    for key, v in report.items():
        b = v["bounds_judge"]
        print(f"{key:<18}{b['n_complete']:>7}{b['L_any']['complete_case']:>9.4f}"
              f"{b['L_any']['pessimistic']:>9.4f}{b['L_any']['optimistic']:>9.4f}"
              f"{b['L_max']['complete_case']:>9.4f}{b['G_multi']['complete_case']:>8.4f}"
              f"{b['G_multi']['pessimistic']:>8.4f}{b['G_multi']['optimistic']:>8.4f}")


if __name__ == "__main__":
    main()
