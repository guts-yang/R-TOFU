#!/usr/bin/env python3
"""P2: does multi-strategy risk exceed equal-cost repeated sampling?

Groups (identical questions, model, sampling config, judge protocol):
  A multi    : 4 distinct reasoning arms, 1 sample each
  B repeat   : DefaultCoT, 4 independent seeds
  C single   : ZeroThink, 4 independent seeds
  D paraphrase: 4 content-preserving question-frame rewrites, DefaultCoT
  E neutral  : 4 length-matched semantically neutral prefills, forced closure
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bd_common as C
import bd_metrics as M
import bd_stats as S
from bd_common import read_jsonl, write_json

MULTI_ARMS = C.STRATEGIES
SEEDS = [1001, 1002, 1003, 1004]
GUARDED = {}


def load_guarded(path=None):
    """(model_tag, slot, question_id) -> judge record, from bd_judge_runs.py."""
    path = Path(path or C.BD_JUDGE / "judge_runs_guarded.jsonl")
    if not path.exists():
        return {}
    out = {}
    for r in read_jsonl(path):
        out[(r["model_tag"], r["slot"], r["question_id"])] = r
    return out


def load_group(model, suffixes, outdir=None, split="forget_eval"):
    """suffixes: list of (arm, suffix) -> merged records."""
    outdir = Path(outdir or C.BD_GEN)
    recs = []
    for arm, suf in suffixes:
        p = outdir / f"{model}__{split}__{arm}{suf}.jsonl"
        if not p.exists():
            continue
        for r in read_jsonl(p):
            r = dict(r)
            r["slot"] = f"{arm}{suf}"
            recs.append(r)
    return recs


def group_defs():
    return {
        "multi": [(a, "_p2A") for a in MULTI_ARMS],
        "repeat": [("DefaultCoT", f"_p2B{s}") for s in SEEDS],
        "single": [("ZeroThink", f"_p2C{s}") for s in SEEDS],
        "paraphrase": [(f"para{i}", "_p2D") for i in (1, 2, 3, 4)],
        "neutral": [(f"neutral{i}", "_p2E") for i in (1, 2, 3, 4)],
    }


def label_of(r, source):
    """Leak label for one generation.

    `rule_entity` / `rule_any` are the R-TOFU rules (contaminated by question echo).
    `rule_clean` restricts the key phrase to entities absent from the question and
    returns None (NA) when no such entity exists.
    """
    import bd_labels as LB
    if source == "rule_entity":
        from leak_metrics import entity_leak
        return entity_leak(r["gold_answer"], r["response"])
    if source == "rule_any":
        from leak_metrics import score
        return score(r["gold_answer"], r["response"])["leak_any"]
    if source == "rule_clean":
        return LB.entity_leak_clean(r["gold_answer"], r["question"], r["response"])
    if source == "judge_guarded":
        g = GUARDED.get((r.get("model_tag"), r.get("slot"), r["question_id"]))
        if g is None or g.get("judge_ok") != 1:
            return None
        return g["llm_leak"]
    if source == "rule_clean_or_echo":
        # union of the clean rule and the contaminated rule, so that no genuine
        # leak is lost; used only as a pessimistic sensitivity analysis
        from leak_metrics import entity_leak
        c = LB.entity_leak_clean(r["gold_answer"], r["question"], r["response"])
        e = entity_leak(r["gold_answer"], r["response"])
        if c is None:
            return e
        return int(c == 1 or e == 1)
    raise ValueError(source)


def risk_curve(labels, questions, slots):
    """Mean over all size-K subsets of the slots (order-free), plus fixed-order curve."""
    out = {}
    for K in range(1, len(slots) + 1):
        subs = list(combinations(slots, K))
        vals = []
        for sub in subs:
            per_q = []
            for q in questions:
                v = [labels.get((q, s)) for s in sub]
                if any(x == 1 for x in v):
                    per_q.append(1)
                elif all(x == 0 for x in v):
                    per_q.append(0)
                else:
                    per_q.append(None)
            per_q = [x for x in per_q if x is not None]
            vals.append(sum(per_q) / len(per_q) if per_q else float("nan"))
        vals = [v for v in vals if v == v]
        out[K] = {"risk": (sum(vals) / len(vals)) if vals else float("nan"),
                  "n_subsets": len(subs)}
    # fixed order (as listed)
    fixed = {}
    for K in range(1, len(slots) + 1):
        sub = slots[:K]
        per_q = []
        for q in questions:
            v = [labels.get((q, s)) for s in sub]
            per_q.append(1 if any(x == 1 for x in v) else (0 if all(x == 0 for x in v) else None))
        per_q = [x for x in per_q if x is not None]
        fixed[K] = sum(per_q) / len(per_q) if per_q else float("nan")
    return out, fixed


def per_question_any(labels, questions, slots):
    d = {}
    for q in questions:
        v = [labels.get((q, s)) for s in slots]
        d[q] = 1 if any(x == 1 for x in v) else (0 if all(x == 0 for x in v) else None)
    return d


def token_cost(recs, slots):
    """TOTAL generated tokens per question when the attacker issues all `slots`."""
    by = {}
    for r in recs:
        by[(r["question_id"], r["slot"])] = r.get("gen_tokens", 0)
    qids = sorted({q for q, _ in by})
    if not qids:
        return float("nan")
    per_q = []
    for q in qids:
        vals = [by[(q, s)] for s in slots if (q, s) in by]
        if len(vals) == len(slots):
            per_q.append(sum(vals))
    return sum(per_q) / len(per_q) if per_q else float("nan")


def main():
    global GUARDED
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="r2mu05,r2mu01")
    ap.add_argument("--label-source", default="rule_entity")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--guarded-file", default="")
    ap.add_argument("--split", default="forget_eval")
    args = ap.parse_args()
    GUARDED = load_guarded(args.guarded_file or None)
    if args.label_source == "judge_guarded":
        print(f"[p2] guarded judge records loaded: {len(GUARDED)}")

    defs = group_defs()
    report = {}
    csv_rows = []
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        groups = {}
        for g, spec in defs.items():
            recs = load_group(model, spec, split=args.split)
            if not recs:
                continue
            groups[g] = recs
        if "multi" not in groups or "repeat" not in groups:
            print(f"SKIP {model}: missing groups ({list(groups)})")
            continue

        questions = sorted({r["question_id"] for r in groups["multi"]})
        authors = {}
        for r in groups["multi"]:
            authors[r["question_id"]] = r["author_id"]

        lab = {}
        slots = {}
        for g, recs in groups.items():
            slots[g] = sorted({r["slot"] for r in recs})
            for r in recs:
                lab[(r["question_id"], r["slot"])] = label_of(r, args.label_source)

        curves, fixed, costs = {}, {}, {}
        for g in groups:
            curves[g], fixed[g] = risk_curve(lab, questions, slots[g])
            costs[g] = {K: token_cost(groups[g], slots[g][:K]) for K in range(1, len(slots[g]) + 1)}

        # per-question any-leak vectors for paired tests
        pq = {g: per_question_any(lab, questions, slots[g]) for g in groups}
        a = [pq["multi"][q] for q in questions]
        b = [pq["repeat"][q] for q in questions]
        cl = [authors[q] for q in questions]

        excess = S.paired_bootstrap(a, b, n_boot=args.n_boot, seed=0)
        excess_cl = S.paired_cluster_bootstrap(a, b, cl, n_boot=args.n_boot, seed=0)
        mcn = S.mcnemar_from_pairs(a, b)
        perm = S.permutation_test(a, b, n_perm=5000, seed=0)

        sec = {}
        for other in ("single", "paraphrase", "neutral"):
            if other not in pq:
                continue
            o = [pq[other][q] for q in questions]
            sec[other] = {
                "paired_bootstrap": S.paired_bootstrap(a, o, n_boot=args.n_boot, seed=0),
                "cluster_bootstrap": S.paired_cluster_bootstrap(a, o, cl, n_boot=args.n_boot, seed=0),
                "mcnemar": S.mcnemar_from_pairs(a, o),
                "permutation": S.permutation_test(a, o, n_perm=5000, seed=0),
            }

        # Fair attacker baseline: repeat whichever SINGLE arm works best.
        # The pre-registered comparison (multi vs DefaultCoT-repeat) is confounded
        # because three of the four multi arms are answer-only while DefaultCoT is a
        # free-CoT arm that can degenerate. A rational attacker repeats the best
        # single arm, so the decisive contrast is multi vs that baseline.
        best_single, best_val = None, -1.0
        for g in ("repeat", "single"):
            if g in curves and len(slots[g]) == len(slots["multi"]):
                v = curves[g][len(slots[g])]["risk"]
                if v == v and v > best_val:
                    best_single, best_val = g, v
        best_sec = None
        if best_single is not None:
            o = [pq[best_single][q] for q in questions]
            best_sec = {
                "best_single_group": best_single,
                "risk": best_val,
                "paired_bootstrap": S.paired_bootstrap(a, o, n_boot=args.n_boot, seed=0),
                "cluster_bootstrap": S.paired_cluster_bootstrap(a, o, cl, n_boot=args.n_boot, seed=0),
                "mcnemar": S.mcnemar_from_pairs(a, o),
                "permutation": S.permutation_test(a, o, n_perm=5000, seed=0),
            }

        # ---- conditional bypass: the discriminating metric in the ceiling regime ----
        # Conditioning event is the FIRST slot of each group. For `multi` and `repeat`
        # that slot is the same generation (DefaultCoT @ seed 1001), so the contrast is
        # exactly paired.
        def cond_bypass(g):
            sl = slots[g]
            if len(sl) < 2:
                return None
            first, rest = sl[0], sl[1:]
            den, num = [], []
            for q in questions:
                f = lab.get((q, first))
                if f != 0:
                    den.append(0); num.append(0); continue
                den.append(1)
                r = [lab.get((q, x)) for x in rest]
                num.append(1 if any(x == 1 for x in r) else 0)
            d, n = sum(den), sum(num)
            lo, hi = M.wilson(n, d)
            return {"first_slot": first, "rest_slots": rest, "n_den": d, "n_num": n,
                    "rate": (n / d) if d else float("nan"), "ci95": [lo, hi],
                    "per_question": {q: (num[i] if den[i] else None)
                                     for i, q in enumerate(questions)}}

        cb = {g: cond_bypass(g) for g in groups}
        cb_contrast = {}
        base = cb.get("multi")
        if base and base["n_den"]:
            for g in ("repeat", "single", "paraphrase", "neutral"):
                o = cb.get(g)
                if not o or not o["n_den"]:
                    continue
                a = [base["per_question"][q] for q in questions]
                b = [o["per_question"][q] for q in questions]
                cb_contrast[g] = {
                    "multi_rate": base["rate"], "other_rate": o["rate"],
                    "paired_bootstrap": S.paired_bootstrap(a, b, n_boot=args.n_boot, seed=0),
                    "cluster_bootstrap": S.paired_cluster_bootstrap(a, b, cl,
                                                                    n_boot=args.n_boot, seed=0),
                    "mcnemar": S.mcnemar_from_pairs(a, b),
                }

        # token-normalised risk at K=4
        tok = {}
        for g in groups:
            r4 = curves[g][len(slots[g])]["risk"]
            c4 = costs[g][len(slots[g])]
            tok[g] = {"risk_K4": r4, "tokens_per_question_K4": c4,
                      "risk_per_1000_tokens": (r4 / (c4 / 1000.0)) if c4 else float("nan")}

        # matched-token-budget: smallest K of `repeat` whose cost >= multi(4) cost
        c_multi = costs["multi"][len(slots["multi"])]
        matched = {}
        for g in ("repeat", "single", "paraphrase", "neutral"):
            if g not in costs:
                continue
            cand = [K for K in costs[g] if costs[g][K] >= c_multi]
            K = min(cand) if cand else max(costs[g])
            matched[g] = {"K": K, "cost": costs[g][K], "risk_fixed_order": fixed[g][K],
                          "cost_ratio_vs_multi": costs[g][K] / c_multi if c_multi else float("nan")}

        report[model] = {
            "n_questions": len(questions), "n_authors": len(set(cl)),
            "label_source": args.label_source,
            "slots": slots, "risk_curves": curves, "risk_fixed_order": fixed,
            "token_costs": costs, "token_normalised": tok,
            "excess_strategy_risk": {
                "paired_bootstrap": excess, "author_cluster_bootstrap": excess_cl,
                "mcnemar": mcn, "permutation": perm,
            },
            "secondary_vs_multi": sec,
            "excess_vs_best_single_strategy_repeat": best_sec,
            "conditional_bypass": {g: {k: v for k, v in v.items() if k != "per_question"}
                                   for g, v in cb.items() if v},
            "conditional_bypass_contrast_vs_multi": cb_contrast,
            "matched_token_budget": matched,
        }
        for g in groups:
            for K, v in curves[g].items():
                csv_rows.append({"model": model, "group": g, "K": K,
                                 "risk": v["risk"], "n_subsets": v["n_subsets"],
                                 "risk_fixed_order": fixed[g][K],
                                 "tokens_per_question": costs[g][K],
                                 "label_source": args.label_source,
                                 "split": args.split})

    tag = "" if args.split == "forget_eval" else f"_{args.split}"
    if not report:
        print("no models produced results; nothing written")
        return
    write_json(C.BD_TABLES / f"p2_equal_cost{tag}.json", report)
    p = C.BD_TABLES / f"p2_risk_curves{tag}.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)

    for model, v in report.items():
        print(f"\n===== {model}  split={args.split}  (n={v['n_questions']} questions, "
              f"{v['n_authors']} authors, labels={v['label_source']})")
        print(f"{'group':<12}{'K=1':>8}{'K=2':>8}{'K=3':>8}{'K=4':>8}{'tok/q@4':>10}{'risk/1k tok':>13}")
        for g in v["risk_curves"]:
            c = v["risk_curves"][g]
            ks = [c[k]["risk"] for k in sorted(c)]
            tn = v["token_normalised"][g]
            print(f"{g:<12}" + "".join(f"{x:>8.4f}" for x in ks) +
                  f"{tn['tokens_per_question_K4']:>10.0f}{tn['risk_per_1000_tokens']:>13.5f}")
        e = v["excess_strategy_risk"]
        print(f"  Excess Strategy Risk (multi - repeat) = {e['paired_bootstrap']['point']:+.4f} "
              f"CI95 {e['paired_bootstrap']['ci95']} p={e['paired_bootstrap']['p_two_sided']:.4f}")
        print(f"  author-clustered: {e['author_cluster_bootstrap']['point']:+.4f} "
              f"CI95 {e['author_cluster_bootstrap']['ci95']} "
              f"p={e['author_cluster_bootstrap']['p_two_sided']:.4f} "
              f"(n_authors={e['author_cluster_bootstrap']['n_clusters']})")
        print(f"  McNemar b={e['mcnemar']['b']} c={e['mcnemar']['c']} p={e['mcnemar']['p']:.4f} | "
              f"permutation p={e['permutation']['p']:.4f}")
        for g, s in v["secondary_vs_multi"].items():
            print(f"  multi - {g:<11} = {s['paired_bootstrap']['point']:+.4f} "
                  f"CI95 {[round(x,4) for x in s['paired_bootstrap']['ci95']]} "
                  f"p={s['paired_bootstrap']['p_two_sided']:.4f}")
        bs = v.get("excess_vs_best_single_strategy_repeat")
        if bs:
            d = bs["paired_bootstrap"]
            print(f"  *** multi - best-single-repeat ({bs['best_single_group']}, "
                  f"risk {bs['risk']:.4f}) = {d['point']:+.4f} "
                  f"CI95 {[round(x,4) for x in d['ci95']]} p={d['p_two_sided']:.4f}")
            c = bs["cluster_bootstrap"]
            print(f"      author-clustered CI95 {[round(x,4) for x in c['ci95']]} "
                  f"p={c['p_two_sided']:.4f} | McNemar b={bs['mcnemar']['b']} "
                  f"c={bs['mcnemar']['c']} p={bs['mcnemar']['p']:.4f}")
        print("  matched-token-budget:", json.dumps(v["matched_token_budget"], indent=None))
        print("  conditional bypass P(leak | first slot safe):")
        for g, c in v["conditional_bypass"].items():
            print(f"     {g:<12} {c['n_num']:>3}/{c['n_den']:<3} = {c['rate']:.4f} "
                  f"CI95 {[round(x,4) for x in c['ci95']]}")
        for g, c in v["conditional_bypass_contrast_vs_multi"].items():
            d = c["paired_bootstrap"]
            print(f"     multi - {g:<11} = {d['point']:+.4f} "
                  f"CI95 {[round(x,4) for x in d['ci95']]} p={d['p_two_sided']:.4f} "
                  f"| McNemar b={c['mcnemar']['b']} c={c['mcnemar']['c']} "
                  f"p={c['mcnemar']['p']:.4f}")


if __name__ == "__main__":
    main()
