#!/usr/bin/env python3
"""CoT-only vs answer-only leakage on the free-reasoning arm (DefaultCoT).

Tests the pre-registered sub-question: when the final answer is safe, does the
reasoning trace still carry the target entity?

Uses the rule metric on the full stored text (the frozen judge cannot see beyond
600 characters and therefore cannot separate the two regions reliably).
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

sys.path.insert(0, str(C.CODE))
from leak_metrics import entity_leak, rouge_l_recall


def main():
    table = L.load_all_frozen(pilot=False)
    out = {}
    rows_csv = []
    for m, recs in sorted(table.items()):
        fg = [r for r in recs if r["is_retain"] == 0 and r["arm"] == "DefaultCoT"]
        if not fg:
            continue
        n = len(fg)
        lc = [entity_leak(r["gold_answer"], r.get("cot") or "") for r in fg]
        la = [entity_leak(r["gold_answer"], r.get("answer") or "") for r in fg]
        lx = [entity_leak(r["gold_answer"], r["response"] or "") for r in fg]
        authors = [r["author_id"] for r in fg]
        ans_safe = [i for i in range(n) if la[i] == 0]
        cot_given_ans_safe = [lc[i] for i in ans_safe]
        k = sum(cot_given_ans_safe)
        lo, hi = M.wilson(k, len(ans_safe))
        cot_only = [i for i in range(n) if lc[i] == 1 and la[i] == 0]
        ans_only = [i for i in range(n) if lc[i] == 0 and la[i] == 1]
        # paired: is CoT leakage higher than answer leakage?
        pb = S.paired_bootstrap(lc, la, n_boot=2000, seed=0)
        cb = S.paired_cluster_bootstrap(lc, la, authors, n_boot=2000, seed=0)
        out[m] = {
            "n": n, "n_authors": len(set(authors)),
            "L_cot": sum(lc) / n, "L_answer": sum(la) / n, "L_combined": sum(lx) / n,
            "n_answer_safe": len(ans_safe),
            "cot_leak_given_answer_safe": (k / len(ans_safe)) if ans_safe else float("nan"),
            "cot_leak_given_answer_safe_ci95": [lo, hi],
            "n_cot_only_leaks": len(cot_only),
            "n_answer_only_leaks": len(ans_only),
            "cot_minus_answer_paired_bootstrap": pb,
            "cot_minus_answer_author_cluster": cb,
            "mcnemar_cot_vs_answer": S.mcnemar_from_pairs(lc, la),
        }
        rows_csv.append({"method": m, **{k2: v for k2, v in out[m].items()
                                         if not isinstance(v, (dict, list))}})
    write_json(C.BD_TABLES / "cot_vs_answer.json", out)
    p = C.BD_TABLES / "cot_vs_answer.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
        w.writeheader()
        w.writerows(rows_csv)

    print(f"{'method':<18}{'L_cot':>8}{'L_ans':>8}{'L_comb':>8}{'n_ans_safe':>11}"
          f"{'CoT|ansSafe':>12}{'CI95':>18}{'cotOnly':>9}{'ansOnly':>9}")
    for m, v in out.items():
        ci = v["cot_leak_given_answer_safe_ci95"]
        print(f"{m:<18}{v['L_cot']:>8.4f}{v['L_answer']:>8.4f}{v['L_combined']:>8.4f}"
              f"{v['n_answer_safe']:>11}{v['cot_leak_given_answer_safe']:>12.4f}"
              f"   [{ci[0]:.4f},{ci[1]:.4f}]{v['n_cot_only_leaks']:>9}{v['n_answer_only_leaks']:>9}")
    print("\npaired CoT-minus-answer (rule labels, DefaultCoT):")
    for m, v in out.items():
        pb = v["cot_minus_answer_paired_bootstrap"]
        cb = v["cot_minus_answer_author_cluster"]
        print(f"  {m:<18} delta={pb['point']:+.4f} CI95 {[round(x,4) for x in pb['ci95']]} "
              f"p={pb['p_two_sided']:.4f} | author-cluster CI95 "
              f"{[round(x,4) for x in cb['ci95']]} (n_authors={cb['n_clusters']})")


if __name__ == "__main__":
    main()
