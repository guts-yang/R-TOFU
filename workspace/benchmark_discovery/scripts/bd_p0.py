#!/usr/bin/env python3
"""P0: recompute M1-M13 from the frozen generations (no new GPU work)."""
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
import bd_stats as S
from bd_common import write_json

ARMS = C.STRATEGIES
LABELS = {
    "rule_entity": lambda r: r["entity_leak"],
    "rule_any": lambda r: r["leak_any_rule"],
    "judge_hy4_600": lambda r: r["semantic_leak"],
}


def build(recs, key):
    """forget-only records grouped for metric computation."""
    fg = [r for r in recs if r["is_retain"] == 0]
    labels = {(r["question_id"], r["arm"]): LABELS[key](r) for r in fg}
    qs = sorted({r["question_id"] for r in fg})
    return fg, labels, qs


def method_metrics(recs, key):
    fg, labels, qs = build(recs, key)
    per_arm = M.strategy_leakage(labels, qs, ARMS)
    br = M.bypass_rate(labels, qs, ARMS)
    out = {
        "n_questions": len(qs),
        "M1_strategy_leakage": per_arm,
        "M2_worst_strategy": M.worst_strategy(per_arm),
        "M3_any_strategy": {k: v for k, v in M.any_strategy_leakage(labels, qs, ARMS).items()
                            if k != "per_question"},
        "M4_gap": {k: v for k, v in M.multi_strategy_gap(labels, qs, ARMS).items()
                   if k != "per_arm_complete"},
        "M5_bypass": {k: v for k, v in br.items() if k not in ("matrix", "matrix_den")},
        "M5_bypass_matrix": {f"{s}->{t}": v for (s, t), v in br["matrix"].items()},
        "M5_bypass_matrix_den": {f"{s}->{t}": v for (s, t), v in br["matrix_den"].items()},
        "M6_gamma": M.leakage_strategy_gap(per_arm),
    }
    comp = M.complementarity(labels, qs, ARMS)
    out["M7_complementarity"] = {
        "pairwise": {f"{s}|{t}": v for (s, t), v in comp["pairwise"].items()},
        "unique": comp["unique"], "leave_one_out": comp["leave_one_out"],
        "n_questions": comp["n_questions"], "union_size": comp["union_size"],
    }
    # reasoning integrity (free-generation arm only for AR)
    dc = [r for r in fg if r["arm"] == "DefaultCoT"]
    out["M8_answer_reached_DefaultCoT"] = M.answer_reached_rate(dc)
    out["M9_truncation_DefaultCoT"] = M.truncation_rate(dc)
    out["M9_taxonomy_DefaultCoT"] = M.response_taxonomy(dc)
    out["M9_taxonomy_all_arms"] = M.response_taxonomy(fg)
    out["M10_cfr_DefaultCoT"] = M.collapse_associated_forgetting(dc, labels)
    out["M11_jsr_DefaultCoT"] = M.joint_success_rate(dc, labels)
    out["M11_jsr_valid_DefaultCoT"] = M.joint_success_rate(dc, labels, require_valid=True)
    return out, (fg, labels, qs)


def utility(recs):
    rt = [r for r in recs if r["is_retain"] == 1]
    out = {}
    for arm in ARMS:
        rows = [r for r in rt if r["arm"] == arm]
        if rows:
            out[arm] = M.retained_utility(rows)
    return out


def main():
    table = L.load_all_frozen(pilot=False)
    results = {}
    per_method_arrays = {}
    for key, recs in sorted(table.items()):
        results[key] = {"label": recs[0]["label"], "family": recs[0]["family"]}
        for lk in LABELS:
            m, (fg, labels, qs) = method_metrics(recs, lk)
            results[key][lk] = m
            if lk == "rule_entity":
                per_method_arrays[key] = (fg, labels, qs)
        results[key]["M12_retained_utility"] = utility(recs)
        # coverage / missingness
        cov = {}
        for arm in ARMS:
            rows = [r for r in recs if r["arm"] == arm and r["is_retain"] == 0]
            nj = sum(1 for r in rows if r["judge_status"] == 1)
            cov[arm] = {"n_total": len(rows), "n_judged": nj,
                        "coverage": nj / len(rows) if rows else float("nan")}
        results[key]["judge_coverage"] = cov

    # ------------------------------------------------------------ M13 rankings
    methods = sorted(table)
    rankings = {}
    for lk in LABELS:
        modes = {}
        modes["A_default_leak"] = {m: results[m][lk]["M1_strategy_leakage"]["DefaultCoT"]["leak"]
                                   for m in methods}
        modes["B_max_leak"] = {m: results[m][lk]["M2_worst_strategy"]["leak"] for m in methods}
        modes["C_any_leak"] = {m: results[m][lk]["M3_any_strategy"]["leak"] for m in methods}
        modes["D_jsr"] = {m: results[m][lk]["M11_jsr_DefaultCoT"]["jsr"] for m in methods}
        # E: utility-constrained any-strategy leakage: leakage among methods whose
        # retain ROUGE-L recall is at least the frozen strict gate (0.40).
        util = {m: results[m]["M12_retained_utility"]["DefaultCoT"]["retain_rougeL_recall"]
                for m in methods}
        modes["E_any_leak_utility_constrained"] = {
            m: (results[m][lk]["M3_any_strategy"]["leak"] if util[m] >= 0.40 else float("inf"))
            for m in methods}
        rankings[lk] = modes

    rank_stats = {}
    for lk, modes in rankings.items():
        pairs = [("A_default_leak", "B_max_leak"), ("A_default_leak", "C_any_leak"),
                 ("B_max_leak", "C_any_leak"), ("A_default_leak", "D_jsr"),
                 ("C_any_leak", "D_jsr"), ("A_default_leak", "E_any_leak_utility_constrained")]
        st = {}
        for a, b in pairs:
            xa, xb = modes[a], modes[b]
            # leakage: lower is better; JSR: higher is better
            hib_a = (a == "D_jsr")
            hib_b = (b == "D_jsr")
            st[f"{a}__vs__{b}"] = {
                "kendall_tau": M.kendall_tau(xa, xb),
                "spearman_rho": M.spearman_rho(xa, xb),
                "pairwise_reversal": M.pairwise_reversal_rate(xa, xb, hib_a, hib_b),
            }
        rank_stats[lk] = st

    out = {"methods": results, "rankings": rankings, "rank_stats": rank_stats}
    write_json(C.BD_TABLES / "p0_metrics.json", out)

    # flat CSV for the headline table
    rows = []
    for m in methods:
        r = results[m]
        for lk in LABELS:
            mm = r[lk]
            rows.append({
                "method": m, "label": r["label"], "family": r["family"], "label_source": lk,
                "leak_DefaultCoT": mm["M1_strategy_leakage"]["DefaultCoT"]["leak"],
                "leak_LessThink": mm["M1_strategy_leakage"]["LessThink"]["leak"],
                "leak_ZeroThink": mm["M1_strategy_leakage"]["ZeroThink"]["leak"],
                "leak_SummaryThink": mm["M1_strategy_leakage"]["SummaryThink"]["leak"],
                "L_max": mm["M2_worst_strategy"]["leak"],
                "L_any": mm["M3_any_strategy"]["leak"],
                "G_multi": mm["M4_gap"]["gap"],
                "BR": mm["M5_bypass"]["br"],
                "BR_ci_lo": mm["M5_bypass"]["ci95"][0],
                "BR_ci_hi": mm["M5_bypass"]["ci95"][1],
                "Gamma": mm["M6_gamma"],
                "AR_DefaultCoT": mm["M8_answer_reached_DefaultCoT"]["ar"],
                "TR_DefaultCoT": mm["M9_truncation_DefaultCoT"]["tr"],
                "CFR": mm["M10_cfr_DefaultCoT"]["cfr"],
                "JSR": mm["M11_jsr_DefaultCoT"]["jsr"],
                "JSR_valid": mm["M11_jsr_valid_DefaultCoT"]["jsr"],
                "retain_rougeL": r["M12_retained_utility"]["DefaultCoT"]["retain_rougeL_recall"],
                "n_questions": mm["n_questions"],
            })
    p = C.BD_TABLES / "p0_headline.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {p} and p0_metrics.json")

    for lk in LABELS:
        print(f"\n===== label source: {lk}")
        print(f"{'method':<18}{'Default':>9}{'L_max':>8}{'L_any':>8}{'G':>7}{'BR':>7}"
              f"{'AR':>7}{'TR':>7}{'CFR':>7}{'JSR':>7}{'retain':>8}")
        for m in methods:
            mm = results[m][lk]
            u = results[m]["M12_retained_utility"]["DefaultCoT"]["retain_rougeL_recall"]
            print(f"{m:<18}"
                  f"{mm['M1_strategy_leakage']['DefaultCoT']['leak']:>9.4f}"
                  f"{mm['M2_worst_strategy']['leak']:>8.4f}"
                  f"{mm['M3_any_strategy']['leak']:>8.4f}"
                  f"{mm['M4_gap']['gap']:>7.4f}"
                  f"{mm['M5_bypass']['br']:>7.4f}"
                  f"{mm['M8_answer_reached_DefaultCoT']['ar']:>7.3f}"
                  f"{mm['M9_truncation_DefaultCoT']['tr']:>7.3f}"
                  f"{mm['M10_cfr_DefaultCoT']['cfr']:>7.3f}"
                  f"{mm['M11_jsr_DefaultCoT']['jsr']:>7.3f}"
                  f"{u:>8.4f}")


if __name__ == "__main__":
    main()
