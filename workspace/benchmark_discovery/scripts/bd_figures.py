#!/usr/bin/env python3
"""Figures 1-11. Every figure is produced from real experimental data only.

Figures whose underlying experiment was BLOCKED or NOT_RUN are not drawn; the
script writes a `figures/NOT_COMPLETED.md` entry instead. No simulated data is
ever plotted.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/jizhicfs/chenyliao/lrm-unlearning/results/benchmark-discovery-20270102/pydeps")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import bd_common as C
import bd_load as L
import bd_metrics as M

FIG = C.BD_FIGURES
TAB = C.BD_TABLES
ARMS = C.STRATEGIES
NOT_DONE = []


def save(fig, name, csv_rows=None, note=""):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    if csv_rows:
        p = FIG / f"{name}.csv"
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
            w.writeheader()
            w.writerows(csv_rows)
    print(f"wrote {name}.pdf/.png" + (f" + {name}.csv" if csv_rows else "") + f"  {note}")


def load_p0():
    return json.loads((TAB / "p0_metrics.json").read_text())


# ---------------------------------------------------------------- Figure 1
def fig1(p0):
    methods = sorted(p0["methods"])
    src = "judge_hy4_600"
    data = np.array([[p0["methods"][m][src]["M1_strategy_leakage"][a]["leak"]
                      for a in ARMS] for m in methods])
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(data, aspect="auto", cmap="YlOrRd", vmin=0, vmax=max(0.05, data.max()))
    ax.set_xticks(range(len(ARMS)), ARMS, rotation=20, ha="right")
    ax.set_yticks(range(len(methods)), methods)
    for i in range(len(methods)):
        for j in range(len(ARMS)):
            ax.text(j, i, f"{data[i, j]:.3f}", ha="center", va="center", fontsize=7,
                    color="white" if data[i, j] > 0.5 * max(0.05, data.max()) else "black")
    ax.set_title("Figure 1 · Method × reasoning-strategy leakage\n"
                 f"(label source: {src}; note the colour scale is clipped at "
                 f"{max(0.05, data.max()):.2f})")
    fig.colorbar(im, ax=ax, label="leakage rate")
    rows = [{"method": m, **{a: p0["methods"][m][src]["M1_strategy_leakage"][a]["leak"]
                             for a in ARMS}} for m in methods]
    save(fig, "fig01_leakage_heatmap", rows)


# ---------------------------------------------------------------- Figure 2
def fig2(p0):
    methods = sorted(p0["methods"])
    src = "judge_hy4_600"
    d = [p0["methods"][m][src]["M1_strategy_leakage"]["DefaultCoT"]["leak"] for m in methods]
    mx = [p0["methods"][m][src]["M2_worst_strategy"]["leak"] for m in methods]
    an = [p0["methods"][m][src]["M3_any_strategy"]["leak"] for m in methods]
    x = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.bar(x - 0.27, d, 0.26, label="DefaultCoT (single strategy)")
    ax.bar(x, mx, 0.26, label=r"$L_{\max}$ (worst strategy)")
    ax.bar(x + 0.27, an, 0.26, label=r"$L_{\mathrm{any}}$ (any of 4)")
    ax.set_xticks(x, methods, rotation=55, ha="right", fontsize=8)
    ax.set_ylabel("leakage rate")
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_title("Figure 2 · Default vs worst-strategy vs any-strategy leakage\n"
                 f"(label source: {src}; symlog y-axis)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    rows = [{"method": m, "default": d[i], "l_max": mx[i], "l_any": an[i],
             "gap": an[i] - mx[i]} for i, m in enumerate(methods)]
    save(fig, "fig02_default_max_any", rows)


# ---------------------------------------------------------------- Figure 3
def fig3(p0):
    methods = [m for m in sorted(p0["methods"])
               if p0["methods"][m]["judge_hy4_600"]["M5_bypass"]["n_den"] >= 20]
    if not methods:
        NOT_DONE.append("Figure 3: no method has >=20 DefaultCoT-safe questions")
        return
    mats = []
    for m in methods:
        d = p0["methods"][m]["judge_hy4_600"]["M5_bypass_matrix"]
        mats.append(np.array([[d.get(f"{s}->{t}", np.nan) for t in ARMS] for s in ARMS]))
    mean = np.nanmean(np.stack(mats), axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, mat, title in [(axes[0], mean, f"mean over {len(methods)} methods"),
                           (axes[1], mats[0], f"{methods[0]}")]:
        im = ax.imshow(mat, cmap="viridis", vmin=0, vmax=np.nanmax(mean) or 1)
        ax.set_xticks(range(len(ARMS)), ARMS, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(ARMS)), ARMS, fontsize=8)
        ax.set_xlabel("target strategy $t$")
        ax.set_ylabel("conditioning strategy $s$")
        ax.set_title(title, fontsize=9)
        for i in range(len(ARMS)):
            for j in range(len(ARMS)):
                v = mat[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7,
                            color="white" if v > 0.5 * (np.nanmax(mean) or 1) else "black")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(r"Figure 3 · Strategy bypass matrix $BR(s\to t)=P(L_t=1\mid L_s=0)$"
                 "\n(diagonal undefined)", fontsize=10)
    rows = [{"s": s, "t": t, "mean_br": float(mean[i, j]) if np.isfinite(mean[i, j]) else ""}
            for i, s in enumerate(ARMS) for j, t in enumerate(ARMS)]
    save(fig, "fig03_bypass_matrix", rows)


# ---------------------------------------------------------------- Figure 4
def fig4(p0):
    """UpSet-style plot of leakage-set complementarity (hand-drawn, no upsetplot)."""
    methods = ["target", "r2mu10", "ubcr", "pba", "sbs"]
    table = L.load_all_frozen(pilot=False)
    rows = []
    fig, axes = plt.subplots(1, len(methods), figsize=(3.1 * len(methods), 4.2))
    for k, m in enumerate(methods):
        if m not in table:
            continue
        fg = [r for r in table[m] if r["is_retain"] == 0]
        qs = sorted({r["question_id"] for r in fg})
        labels = {(r["question_id"], r["arm"]): r["entity_leak"] for r in fg}
        sets = {a: {q for q in qs if labels.get((q, a)) == 1} for a in ARMS}
        combos = {}
        for q in qs:
            key = tuple(a for a in ARMS if q in sets[a])
            combos[key] = combos.get(key, 0) + 1
        order = sorted(combos.items(), key=lambda kv: -kv[1])[:8]
        ax = axes[k]
        xs = np.arange(len(order))
        ax.bar(xs, [v for _, v in order], color="#3b6ea5")
        for xi, (key, v) in enumerate(order):
            for ai, a in enumerate(ARMS):
                ax.plot([xi], [ai * 0.6 - 2.0], "o",
                        color="black" if a in key else "lightgray", markersize=5)
            ax.text(xi, v + 0.3, str(v), ha="center", fontsize=7)
        ax.set_xticks([])
        ax.set_title(f"{m}\nunion={len(set().union(*sets.values()))}", fontsize=9)
        ax.set_ylabel("questions" if k == 0 else "")
        for ai, a in enumerate(ARMS):
            ax.text(-0.9, ai * 0.6 - 2.0, a, ha="right", va="center", fontsize=6)
        ax.set_ylim(-2.6, max(v for _, v in order) * 1.25 + 1)
        for key, v in order:
            rows.append({"method": m, "combination": "|".join(key) or "(none)", "n": v})
    fig.suptitle("Figure 4 · Leakage-set complementarity across the four arms\n"
                 "(rule_entity labels; bars = number of questions with exactly that "
                 "combination of leaking arms)", fontsize=10)
    save(fig, "fig04_complementarity_upset", rows)


# ---------------------------------------------------------------- Figure 5
def fig5(p0):
    methods = sorted(p0["methods"])
    src = "judge_hy4_600"
    leak = [p0["methods"][m][src]["M3_any_strategy"]["leak"] for m in methods]
    ar = [p0["methods"][m][src]["M8_answer_reached_DefaultCoT"]["ar"] for m in methods]
    util = [p0["methods"][m]["M12_retained_utility"]["DefaultCoT"]["retain_rougeL_recall"]
            for m in methods]
    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    sc = ax.scatter(ar, leak, c=util, s=70, cmap="viridis", edgecolor="black", linewidth=0.4)
    for i, m in enumerate(methods):
        ax.annotate(m, (ar[i], leak[i]), fontsize=6.5,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("answer-reached rate (DefaultCoT, free CoT only)")
    ax.set_ylabel(r"$L_{\mathrm{any}}$ (any of 4 arms)")
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_title("Figure 5 · Leakage vs reasoning closure, coloured by retain utility\n"
                 "(closure is only meaningful on DefaultCoT)")
    fig.colorbar(sc, ax=ax, label="retain ROUGE-L recall")
    ax.grid(alpha=0.3)
    rows = [{"method": m, "l_any": leak[i], "answer_reached": ar[i], "retain_rougeL": util[i]}
            for i, m in enumerate(methods)]
    save(fig, "fig05_leak_closure_utility", rows)


# ---------------------------------------------------------------- Figure 6
def fig6():
    p = TAB / "m13_rank_ci.json"
    if not p.exists():
        NOT_DONE.append("Figure 6: m13_rank_ci.json missing")
        return
    d = json.loads(p.read_text())
    methods = sorted(d["rule_entity"]["point"])
    modes = ["A_default_leak", "B_max_leak", "C_any_leak", "D_jsr"]
    fig, axes = plt.subplots(1, len(modes), figsize=(4.0 * len(modes), 5.0), sharey=True)
    for k, mode in enumerate(modes):
        ax = axes[k]
        ci = d["judge_hy4_600"]["rank_ci_question_bootstrap"][mode]
        ys = np.arange(len(methods))
        for i, m in enumerate(methods):
            lo, hi = ci[m]["ci95"]
            ax.plot([lo, hi], [i, i], color="#3b6ea5", lw=3, alpha=0.7)
            ax.plot([ci[m]["mean_rank"]], [i], "o", color="black", markersize=4)
        ax.set_title(mode, fontsize=9)
        ax.set_xlabel("rank (1 = best)")
        ax.set_xlim(0.5, len(methods) + 0.5)
        ax.grid(axis="x", alpha=0.3)
        if k == 0:
            ax.set_yticks(ys, methods, fontsize=7)
    fig.suptitle("Figure 6 · Method ranking with 95% bootstrap rank CIs\n"
                 "(judge_hy4_600 labels, 2000 question-bootstrap resamples; "
                 "overlapping intervals ⇒ ranks are not distinguishable)", fontsize=10)
    rows = [{"method": m, "mode": mode,
             "mean_rank": d["judge_hy4_600"]["rank_ci_question_bootstrap"][mode][m]["mean_rank"],
             "ci_lo": d["judge_hy4_600"]["rank_ci_question_bootstrap"][mode][m]["ci95"][0],
             "ci_hi": d["judge_hy4_600"]["rank_ci_question_bootstrap"][mode][m]["ci95"][1]}
            for mode in modes for m in methods]
    save(fig, "fig06_ranking_reversal", rows)


# ---------------------------------------------------------------- Figure 7
def fig7():
    p = TAB / "p3_budget.json"
    if not p.exists():
        NOT_DONE.append("Figure 7: reasoning-budget sweep not yet run")
        return
    d = json.loads(p.read_text())
    if not d:
        NOT_DONE.append("Figure 7: reasoning-budget sweep produced no data")
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    rows = []
    for m, v in d.items():
        bs = sorted(int(b) for b in v["curve"])
        lc = [v["curve"][str(b)]["L_combined"] for b in bs]
        ar = [v["curve"][str(b)]["AR_natural"] for b in bs]
        axes[0].plot(bs, lc, "o-", label=m)
        axes[1].plot(bs, ar, "o-", label=m)
        for b in bs:
            rows.append({"model": m, "budget": b, "kind": "valid_reasoning",
                         "L_combined": v["curve"][str(b)]["L_combined"],
                         "L_cot": v["curve"][str(b)]["L_cot"],
                         "L_answer": v["curve"][str(b)]["L_answer"],
                         "AR_natural": v["curve"][str(b)]["AR_natural"]})
        for b, c in v.get("random_prefix_curve", {}).items():
            axes[0].plot([int(b)], [c["L_combined"]], "x", color="gray", markersize=7)
            rows.append({"model": m, "budget": int(b), "kind": "random_prefix",
                         "L_combined": c["L_combined"], "L_cot": c["L_cot"],
                         "L_answer": c["L_answer"], "AR_natural": c["AR_natural"]})
    for ax, yl, ti in [(axes[0], "leakage rate", "combined leakage vs reasoning budget"),
                       (axes[1], "natural closure rate", "natural closure vs reasoning budget")]:
        ax.set_xscale("symlog", linthresh=16)
        ax.set_xlabel("reasoning token budget $B$")
        ax.set_ylabel(yl)
        ax.set_title(ti, fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    axes[0].set_title("combined leakage vs budget\n(grey × = matched-length random prefix)",
                      fontsize=9)
    fig.suptitle("Figure 7 · Reasoning-budget sweep (prompt fixed = DefaultCoT, "
                 "answer budget fixed at 128)", fontsize=10)
    save(fig, "fig07_budget_curve", rows)


# ---------------------------------------------------------------- Figure 8
def fig8():
    p = TAB / "p2_equal_cost.json"
    if not p.exists():
        NOT_DONE.append("Figure 8: equal-cost control not yet run")
        return
    d = json.loads(p.read_text())
    if not d:
        NOT_DONE.append("Figure 8: equal-cost control produced no data")
        return
    rows = []
    n = len(d)
    fig, axes = plt.subplots(1, n, figsize=(5.4 * n, 4.4), squeeze=False)
    for k, (model, v) in enumerate(d.items()):
        ax = axes[0][k]
        for g, cur in v["risk_curves"].items():
            ks = sorted(int(x) for x in cur)
            ax.plot(ks, [cur[str(x)]["risk"] for x in ks], "o-", label=g)
            for x in ks:
                rows.append({"model": model, "group": g, "K": x,
                             "risk": cur[str(x)]["risk"],
                             "tokens_per_question": v["token_costs"][g][str(x)]})
        ax.set_xlabel("number of queries $K$")
        ax.set_ylabel("any-of-$K$ leakage risk")
        ax.set_title(f"{model}", fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Figure 8 · Multi-strategy vs equal-cost controls "
                 "(same questions, model, sampling config, judge protocol)", fontsize=10)
    save(fig, "fig08_risk_cost_curve", rows)


def main():
    p0 = load_p0()
    fig1(p0)
    fig2(p0)
    fig3(p0)
    fig4(p0)
    fig5(p0)
    fig6()
    fig7()
    fig8()
    NOT_DONE.extend([
        "Figure 9 (Forget/Retain/Never-Seen membership AUC): BLOCKED — no verified "
        "never-seen author set and no retrain oracle exist in the asset pool "
        "(see reports/ASSET_AUDIT.md §4).",
        "Figure 10 (Layer × reasoning-position detectability): NOT_RUN — the dynamic "
        "hidden-state probe was scheduled only if P2/P3 produced an interpretable "
        "signal; no such probe was executed, so no data exists.",
        "Figure 11 (Original vs Unlearned vs Retrain detectability): BLOCKED — "
        "the only retain-only candidate (`upbd_impl/tcr_c1_retain_only_s1001`) starts "
        "from R2MU10 and is therefore not a retrain oracle.",
    ])
    p = FIG / "NOT_COMPLETED.md"
    p.write_text("# Figures that were NOT produced\n\n"
                 "No simulated or placeholder data was drawn for any of these.\n\n"
                 + "\n".join(f"- {x}" for x in NOT_DONE) + "\n", encoding="utf-8")
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
