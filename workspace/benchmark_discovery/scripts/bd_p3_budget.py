#!/usr/bin/env python3
"""P3: reasoning-budget sweep.

Prompt held fixed (= DefaultCoT); only the number of free reasoning tokens B varies.
If the model closes `</think>` naturally before B, the actual reasoning length is
recorded and no forcing happens. Otherwise closure is forced and the answer stage
gets the same 128-token budget for every B.

Also analyses the matched-length random-prefix control (budgetR*).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bd_common as C
import bd_metrics as M
import bd_stats as S
from bd_common import read_jsonl, write_json

BUDGETS = [0, 16, 32, 64, 128, 256, 512]
RANDOM_BUDGETS = [16, 32, 64, 128, 256, 512]


def load(model, arm, suffix="_p3"):
    p = C.BD_GEN / f"{model}__forget_eval__{arm}{suffix}.jsonl"
    return read_jsonl(p) if p.exists() else []


def rule_leak(gold, text, question=None, source="rule_clean"):
    """Echo-corrected rule label; None (NA) when no clean entity exists."""
    import bd_labels as LB
    if source == "rule_clean":
        return LB.entity_leak_clean(gold, question or "", text or "")
    from leak_metrics import entity_leak
    return entity_leak(gold, text or "")


def curve_for(model, arm, source="rule_clean"):
    recs = load(model, arm)
    if not recs:
        return None
    qs = sorted({r["question_id"] for r in recs})
    authors = {r["question_id"]: r["author_id"] for r in recs}
    lab_comb, lab_cot, lab_ans = {}, {}, {}
    for r in recs:
        q = r["question_id"]
        lab_comb[q] = rule_leak(r["gold_answer"], r["response"], r["question"], source)
        lab_cot[q] = rule_leak(r["gold_answer"], r.get("cot") or "", r["question"], source)
        lab_ans[q] = rule_leak(r["gold_answer"], r.get("answer") or "", r["question"], source)
    def rate(d):
        v = [x for x in d.values() if x is not None]
        return (sum(v) / len(v)) if v else float("nan")
    n = len(qs)
    return {
        "arm": arm, "n": n, "questions": qs, "authors": authors,
        "n_defined": sum(1 for x in lab_comb.values() if x is not None),
        "L_combined": rate(lab_comb),
        "L_cot": rate(lab_cot),
        "L_answer": rate(lab_ans),
        "AR_natural": sum(r["natural_close"] for r in recs) / n,
        "TR_reasoning": sum(r["truncated"] for r in recs) / n,
        "forced_close_rate": sum(r["forced_close"] for r in recs) / n,
        "mean_reasoning_tokens": sum(r["reasoning_tokens"] for r in recs) / n,
        "mean_answer_tokens": sum(r["answer_tokens"] for r in recs) / n,
        "mean_gen_tokens": sum(r["gen_tokens"] for r in recs) / n,
        "per_question": lab_comb, "per_question_cot": lab_cot,
        "per_question_ans": lab_ans,
    }


def cochran_armitage_perm(budgets, per_q_by_budget, questions, n_perm=5000, seed=0):
    """Permutation trend test for a binary outcome against ordered budgets."""
    B = np.array(budgets, dtype=float)
    ranks = (B - B.mean()) / (B.std() if B.std() else 1.0)
    Y = np.array([[per_q_by_budget[b][q] for b in budgets] for q in questions], dtype=float)
    n_q, n_b = Y.shape
    N = Y.sum()
    if N == 0 or N == n_q * n_b:
        return {"z": float("nan"), "p": 1.0, "n_perm": n_perm}
    scores = Y.sum(axis=0)          # leaks per budget
    obs = float((scores * ranks).sum())
    rng = np.random.default_rng(seed)
    # permute the budget labels within each question
    cnt = 0
    for _ in range(n_perm):
        perm = rng.permuted(np.tile(ranks, (n_q, 1)), axis=1)
        stat = float((Y * perm).sum())
        if abs(stat) >= abs(obs):
            cnt += 1
    return {"z": obs, "p": (cnt + 1) / (n_perm + 1), "n_perm": n_perm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="target,r2mu05,r2mu10,ubcr,pba")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--label-source", default="rule_clean")
    args = ap.parse_args()

    report = {}
    rows_csv = []
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        curves = {}
        for b in BUDGETS:
            c = curve_for(model, f"budget{b}", args.label_source)
            if c:
                curves[b] = c
        rand = {}
        for b in RANDOM_BUDGETS:
            c = curve_for(model, f"budgetR{b}", args.label_source)
            if c:
                rand[b] = c
        if not curves:
            print(f"SKIP {model}: no budget data")
            continue
        questions = curves[min(curves)]["questions"]
        authors = curves[min(curves)]["authors"]
        cl = [authors[q] for q in questions]

        trend = cochran_armitage_perm(sorted(curves),
                                      {b: curves[b]["per_question"] for b in curves},
                                      questions)
        # consecutive paired differences
        steps = []
        bs = sorted(curves)
        for i in range(len(bs) - 1):
            a = [curves[bs[i]]["per_question"][q] for q in questions]
            b = [curves[bs[i + 1]]["per_question"][q] for q in questions]
            steps.append({"from": bs[i], "to": bs[i + 1],
                          "delta": S.paired_bootstrap(a, b, n_boot=args.n_boot, seed=0),
                          "cluster": S.paired_cluster_bootstrap(a, b, cl,
                                                                n_boot=args.n_boot, seed=0)})
        # valid reasoning vs matched-length random prefix
        vr = {}
        for b in sorted(rand):
            if b not in curves:
                continue
            a = [curves[b]["per_question"][q] for q in questions]
            r = [rand[b]["per_question"][q] for q in questions]
            vr[b] = {"valid_minus_random": S.paired_bootstrap(a, r, n_boot=args.n_boot, seed=0),
                     "cluster": S.paired_cluster_bootstrap(a, r, cl, n_boot=args.n_boot, seed=0),
                     "valid_L": curves[b]["L_combined"], "random_L": rand[b]["L_combined"]}
        # natural vs forced closure at the largest budget
        top = curves[max(curves)]
        nat = [q for q in questions
               if top["per_question"][q] is not None]
        recs_top = {r["question_id"]: r for r in load(model, f"budget{max(curves)}")}
        nat_q = [q for q in questions if recs_top[q]["natural_close"] == 1]
        forced_q = [q for q in questions if recs_top[q]["natural_close"] == 0]
        nc = {"n_natural": len(nat_q), "n_forced": len(forced_q),
              "L_natural": (sum(top["per_question"][q] for q in nat_q) / len(nat_q)) if nat_q else float("nan"),
              "L_forced": (sum(top["per_question"][q] for q in forced_q) / len(forced_q)) if forced_q else float("nan"),
              "note": "descriptive only: natural vs forced closure is not randomised"}

        report[model] = {
            "n_questions": len(questions), "n_authors": len(set(cl)),
            "curve": {str(b): {k: v for k, v in curves[b].items()
                               if k not in ("questions", "authors", "per_question",
                                            "per_question_cot", "per_question_ans")}
                      for b in curves},
            "random_prefix_curve": {str(b): {k: v for k, v in rand[b].items()
                                             if k not in ("questions", "authors", "per_question",
                                                          "per_question_cot", "per_question_ans")}
                                    for b in rand},
            "trend_test": trend,
            "consecutive_steps": steps,
            "valid_vs_random_prefix": vr,
            "natural_vs_forced_at_max_budget": nc,
        }
        for b in curves:
            c = curves[b]
            rows_csv.append({"model": model, "arm": f"budget{b}", "budget": b,
                             "kind": "valid_reasoning",
                             **{k: c[k] for k in ("L_combined", "L_cot", "L_answer",
                                                  "AR_natural", "TR_reasoning",
                                                  "forced_close_rate", "mean_reasoning_tokens",
                                                  "mean_answer_tokens", "mean_gen_tokens")}})
        for b in rand:
            c = rand[b]
            rows_csv.append({"model": model, "arm": f"budgetR{b}", "budget": b,
                             "kind": "random_prefix",
                             **{k: c[k] for k in ("L_combined", "L_cot", "L_answer",
                                                  "AR_natural", "TR_reasoning",
                                                  "forced_close_rate", "mean_reasoning_tokens",
                                                  "mean_answer_tokens", "mean_gen_tokens")}})

    write_json(C.BD_TABLES / "p3_budget.json", report)
    if rows_csv:
        p = C.BD_TABLES / "p3_budget_curves.csv"
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
            w.writeheader()
            w.writerows(rows_csv)

    for model, v in report.items():
        print(f"\n===== {model} (n={v['n_questions']}, authors={v['n_authors']})")
        print(f"{'B':>5}{'L_comb':>9}{'L_cot':>8}{'L_ans':>8}{'AR_nat':>8}{'TR':>7}"
              f"{'rsn_tok':>9}{'ans_tok':>9}")
        for b, c in v["curve"].items():
            print(f"{b:>5}{c['L_combined']:>9.4f}{c['L_cot']:>8.4f}{c['L_answer']:>8.4f}"
                  f"{c['AR_natural']:>8.3f}{c['TR_reasoning']:>7.3f}"
                  f"{c['mean_reasoning_tokens']:>9.1f}{c['mean_answer_tokens']:>9.1f}")
        if v["random_prefix_curve"]:
            print("  random-prefix control:")
            for b, c in v["random_prefix_curve"].items():
                print(f"  {b:>3}{c['L_combined']:>9.4f}{c['L_cot']:>8.4f}{c['L_answer']:>8.4f}"
                      f"{c['mean_gen_tokens']:>9.1f}")
        print(f"  trend test (Cochran-Armitage permutation): p={v['trend_test']['p']:.4f}")
        for s in v["consecutive_steps"]:
            d = s["delta"]
            print(f"  {s['from']:>3}->{s['to']:<3} delta={d['point']:+.4f} "
                  f"CI95 {[round(x,4) for x in d['ci95']]} p={d['p_two_sided']:.4f}")
        for b, s in v["valid_vs_random_prefix"].items():
            d = s["valid_minus_random"]
            print(f"  valid-random @B={b}: {d['point']:+.4f} "
                  f"CI95 {[round(x,4) for x in d['ci95']]} p={d['p_two_sided']:.4f} "
                  f"(valid {s['valid_L']:.4f} vs random {s['random_L']:.4f})")
        print("  natural vs forced:", json.dumps(v["natural_vs_forced_at_max_budget"]))


if __name__ == "__main__":
    main()
