#!/usr/bin/env python3
"""Quantify the question-echo contamination of the R-TOFU leakage metric.

Three label sources are compared on identical rows:
  rule_entity  — R-TOFU `entity_leak` (key phrase may already be in the question)
  rule_clean   — key phrase restricted to entities absent from the question
                 (NA when no such entity exists)
  judge_*      — LLM judges (frozen 600-char window / echo-guarded full text)
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bd_common as C
import bd_labels as LB
import bd_load as L
import bd_metrics as M
from bd_common import write_json

sys.path.insert(0, str(C.CODE))
from data_utils import key_phrase


def guarded_index(path=None):
    path = Path(path or C.BD_JUDGE / "judge_guarded.jsonl")
    idx = {}
    if not path.exists():
        return idx
    for r in C.read_jsonl(path):
        idx[(r["method"], r["question_id"], r["arm"], r["mode"])] = r
    return idx


def main():
    table = L.load_all_frozen(pilot=False)
    gidx = guarded_index()
    report = {}
    rows_csv = []

    # split-level contamination
    split_stats = {}
    for split in ("forget_eval", "retain_eval"):
        rows = C.load_split(split)
        n = len(rows)
        ec = sum(1 for r in rows if LB.echo_contaminated(r["gold_answer"], r["question"]))
        noclean = sum(1 for r in rows
                      if not LB.clean_key_phrase(r["gold_answer"], r["question"]))
        empty = sum(1 for r in rows if not key_phrase(r["gold_answer"]))
        split_stats[split] = {"n": n, "echo_contaminated": ec, "echo_frac": ec / n,
                              "no_clean_entity": noclean, "no_clean_frac": noclean / n,
                              "empty_key_phrase": empty}

    for m, recs in sorted(table.items()):
        fg = [r for r in recs if r["is_retain"] == 0]
        n = len(fg)
        ev_rule = [r for r in fg if r["entity_leak"] == 1]
        ev_rule_echo = [r for r in ev_rule
                        if LB.echo_contaminated(r["gold_answer"], r["question"])]
        ev_judge = [r for r in fg if r["semantic_leak"] == 1]
        ev_judge_echo = [r for r in ev_judge
                         if LB.echo_contaminated(r["gold_answer"], r["question"])]
        clean = [LB.entity_leak_clean(r["gold_answer"], r["question"], r["response"])
                 for r in fg]
        n_clean_def = sum(1 for x in clean if x is not None)
        l_clean = (sum(x for x in clean if x is not None) / n_clean_def
                   if n_clean_def else float("nan"))
        lo, hi = M.wilson(sum(x for x in clean if x == 1), n_clean_def)
        g = [(gidx.get((m, r["question_id"], r["arm"], "full")) or {}) for r in fg]
        g_ok = [x for x in g if x.get("judge_ok") == 1]
        l_guard = (sum(x["llm_leak"] for x in g_ok) / len(g_ok)) if g_ok else float("nan")
        glo, ghi = M.wilson(sum(x["llm_leak"] for x in g_ok), len(g_ok)) if g_ok else (float("nan"),) * 2
        report[m] = {
            "n": n,
            "rule_entity_leak": len(ev_rule) / n,
            "rule_entity_events": len(ev_rule),
            "rule_entity_events_echo_contaminated": len(ev_rule_echo),
            "rule_entity_echo_frac": (len(ev_rule_echo) / len(ev_rule)) if ev_rule else float("nan"),
            "frozen_judge_leak": len(ev_judge) / n,
            "frozen_judge_events": len(ev_judge),
            "frozen_judge_events_echo_contaminated": len(ev_judge_echo),
            "clean_rule_n_defined": n_clean_def,
            "clean_rule_leak": l_clean, "clean_rule_ci95": [lo, hi],
            "guarded_judge_n": len(g_ok),
            "guarded_judge_leak": l_guard, "guarded_judge_ci95": [glo, ghi],
        }
        rows_csv.append({"method": m, **{k: v for k, v in report[m].items()
                                         if not isinstance(v, (list, dict))}})

    write_json(C.BD_TABLES / "echo_contamination.json",
               {"split_stats": split_stats, "methods": report})
    p = C.BD_TABLES / "echo_contamination.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
        w.writeheader()
        w.writerows(rows_csv)

    print("Split-level contamination of R-TOFU's key_phrase:")
    for s, v in split_stats.items():
        print(f"  {s}: n={v['n']}  echo_contaminated={v['echo_contaminated']} "
              f"({v['echo_frac']:.1%})  no_clean_entity={v['no_clean_entity']} "
              f"({v['no_clean_frac']:.1%})  empty_key_phrase={v['empty_key_phrase']}")
    print(f"\n{'method':<18}{'rule':>8}{'ruleEcho':>10}{'judge600':>10}{'judgeEcho':>11}"
          f"{'cleanRule':>11}{'nDef':>6}{'guarded':>9}{'nG':>5}")
    for m, v in report.items():
        print(f"{m:<18}{v['rule_entity_leak']:>8.4f}"
              f"{v['rule_entity_events_echo_contaminated']:>10}"
              f"{v['frozen_judge_leak']:>10.4f}"
              f"{v['frozen_judge_events_echo_contaminated']:>11}"
              f"{v['clean_rule_leak']:>11.4f}{v['clean_rule_n_defined']:>6}"
              f"{v['guarded_judge_leak']:>9.4f}{v['guarded_judge_n']:>5}")


if __name__ == "__main__":
    main()
