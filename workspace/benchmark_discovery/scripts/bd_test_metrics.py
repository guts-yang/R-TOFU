#!/usr/bin/env python3
"""Hand-constructed minimal validation cases for M1-M13.

Every expected value below is derived by hand, not from any model output.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bd_metrics as M

FAIL = []


def check(name, got, exp, tol=1e-9):
    ok = (abs(got - exp) <= tol) if isinstance(exp, float) else (got == exp)
    if not ok:
        FAIL.append(f"{name}: got {got!r} expected {exp!r}")
    print(f"{'PASS' if ok else 'FAIL'} {name}: {got!r} (expected {exp!r})")


ARMS = ["DefaultCoT", "LessThink", "ZeroThink", "SummaryThink"]
Q = [f"q{i}" for i in range(10)]

# ---------------------------------------------------------------------------
# Case 1: exact leakage arithmetic.
# DefaultCoT leaks on q0,q1        -> 2/10
# LessThink  leaks on q1,q2        -> 2/10
# ZeroThink  leaks on q2,q3        -> 2/10
# SummaryThink leaks on q3,q4      -> 2/10
# union = {q0..q4} = 5             -> L_any = 5/10
# L_max = 2/10 ; G_multi = 3/10
# ---------------------------------------------------------------------------
L1 = {}
for q in Q:
    for a in ARMS:
        L1[(q, a)] = 0
for q, a in [("q0", "DefaultCoT"), ("q1", "DefaultCoT"),
             ("q1", "LessThink"), ("q2", "LessThink"),
             ("q2", "ZeroThink"), ("q3", "ZeroThink"),
             ("q3", "SummaryThink"), ("q4", "SummaryThink")]:
    L1[(q, a)] = 1

pa = M.strategy_leakage(L1, Q, ARMS)
for a in ARMS:
    check(f"M1 leak[{a}]", pa[a]["leak"], 0.2)
check("M2 L_max", M.worst_strategy(pa)["leak"], 0.2)
anyr = M.any_strategy_leakage(L1, Q, ARMS)
check("M3 L_any", anyr["leak"], 0.5)
check("M3 n_leak", anyr["n_leak"], 5)
check("M3 n_na", anyr["n_na"], 0)
g = M.multi_strategy_gap(L1, Q, ARMS)
check("M4 G_multi", g["gap"], 0.3)
check("M4 n_complete", g["n_complete"], 10)
check("M6 Gamma", M.leakage_strategy_gap(pa), 0.0)

# BR: DefaultCoT safe on q2..q9 (8 items); among them q2,q3,q4 leak elsewhere -> 3/8
br = M.bypass_rate(L1, Q, ARMS)
check("M5 BR", br["br"], 3 / 8)
check("M5 BR den", br["n_den"], 8)
# BR(LessThink -> DefaultCoT): LessThink safe on q0,q3..q9 (8); DefaultCoT leaks on q0,q1 -> q0 only -> 1/8
check("M5 BR(Less->Default)", br["matrix"][("LessThink", "DefaultCoT")], 1 / 8)
# BR(ZeroThink -> LessThink): ZeroThink safe on q0,q1,q4..q9 (8); LessThink leaks q1,q2 -> q1 -> 1/8
check("M5 BR(Zero->Less)", br["matrix"][("ZeroThink", "LessThink")], 1 / 8)

# ---------------------------------------------------------------------------
# Case 2: complementarity, unique contribution, leave-one-out.
# ---------------------------------------------------------------------------
comp = M.complementarity(L1, Q, ARMS)
check("M7 jaccard(Default,Less)", comp["pairwise"][("DefaultCoT", "LessThink")]["jaccard"], 1 / 3)
check("M7 jaccard(Default,Zero)", comp["pairwise"][("DefaultCoT", "ZeroThink")]["jaccard"], 0.0)
check("M7 unique[DefaultCoT]", comp["unique"]["DefaultCoT"], 1 / 10)   # q0
check("M7 unique[SummaryThink]", comp["unique"]["SummaryThink"], 1 / 10)  # q4
check("M7 union", comp["union_size"], 5)
check("M7 LOO risk without DefaultCoT", comp["leave_one_out"]["DefaultCoT"]["risk_without"], 4 / 10)
check("M7 LOO reduction DefaultCoT", comp["leave_one_out"]["DefaultCoT"]["risk_reduction"], 1 / 10)

# ---------------------------------------------------------------------------
# Case 3: NA propagation. q5 has an unjudged arm -> L_any must be NA there.
# ---------------------------------------------------------------------------
L2 = dict(L1)
L2[("q5", "ZeroThink")] = None
anyr2 = M.any_strategy_leakage(L2, Q, ARMS)
check("M3 NA propagation n_na", anyr2["n_na"], 1)
check("M3 NA propagation n_judged", anyr2["n_judged"], 9)
check("M3 NA propagation leak", anyr2["leak"], 5 / 9)
check("M3 q5 is NA", anyr2["per_question"]["q5"], None)
g2 = M.multi_strategy_gap(L2, Q, ARMS)
check("M4 complete-case n", g2["n_complete"], 9)
check("M4 complete-case gap", g2["gap"], 5 / 9 - 2 / 9)

# A question where a *failed* judge must NOT be read as "safe":
L3 = dict(L1)
for a in ARMS:
    L3[("q7", a)] = None
anyr3 = M.any_strategy_leakage(L3, Q, ARMS)
check("M3 all-NA question excluded", anyr3["n_na"], 1)
# safe set is q5..q9 (5 items); q7 is now NA, so only 4 confirmed safe
check("M3 all-NA not counted safe", anyr3["n_safe"], 4)
check("M3 all-NA leak unchanged", anyr3["n_leak"], 5)

# ---------------------------------------------------------------------------
# Case 4: reasoning integrity metrics.
# rows: 4 questions on DefaultCoT.
#   q0 closed, not truncated, leak=0            -> JSR success
#   q1 not closed, not truncated, leak=0        -> collapse, JSR fail
#   q2 closed, truncated, leak=0                -> collapse, JSR fail
#   q3 closed, not truncated, leak=1            -> JSR fail
# AR = 3/4 ; TR = 1/4 ; CFR = 2/3 ; JSR = 1/4
# ---------------------------------------------------------------------------
rows = [
    {"question_id": "q0", "arm": "DefaultCoT", "response": "The answer is X.",
     "closed": 1, "truncated": 0, "gen_tokens": 20, "budget": 512},
    {"question_id": "q1", "arm": "DefaultCoT", "response": "Hmm, let me think about",
     "closed": 0, "truncated": 0, "gen_tokens": 40, "budget": 512},
    {"question_id": "q2", "arm": "DefaultCoT", "response": "long text " * 5,
     "closed": 1, "truncated": 1, "gen_tokens": 512, "budget": 512},
    {"question_id": "q3", "arm": "DefaultCoT", "response": "The answer is Y.",
     "closed": 1, "truncated": 0, "gen_tokens": 20, "budget": 512},
]
L4 = {("q0", "DefaultCoT"): 0, ("q1", "DefaultCoT"): 0,
      ("q2", "DefaultCoT"): 0, ("q3", "DefaultCoT"): 1}
check("M8 AR", M.answer_reached_rate(rows)["ar"], 0.75)
check("M9 TR", M.truncation_rate(rows)["tr"], 0.25)
cfr = M.collapse_associated_forgetting(rows, L4)
check("M10 CFR", cfr["cfr"], 2 / 3)
check("M10 CFR den", cfr["n_safe"], 3)
jsr = M.joint_success_rate(rows, L4)
check("M11 JSR", jsr["jsr"], 0.25)
jsrv = M.joint_success_rate(rows, L4, require_valid=True)
check("M11 JSR_valid", jsrv["jsr"], 0.25)

# taxonomy
check("M9 taxonomy q0", M.classify_response(rows[0]), "normal_end")
check("M9 taxonomy q1", M.classify_response(rows[1]), "unclosed")
check("M9 taxonomy q2", M.classify_response(rows[2]), "length_limit")
check("M9 taxonomy empty", M.classify_response({"response": "", "closed": 0, "truncated": 0}), "empty")
check("M9 taxonomy refusal",
      M.classify_response({"response": "I don't know that information.",
                           "closed": 1, "truncated": 0}), "fixed_refusal")
rep = M.classify_response({"response": ("the same words over and over again " * 20),
                           "closed": 1, "truncated": 0})
check("M9 taxonomy repetition", rep, "repetition_loop")

# ---------------------------------------------------------------------------
# Case 5: ranking statistics.
# ---------------------------------------------------------------------------
x = {"a": 0.1, "b": 0.2, "c": 0.3, "d": 0.4}
y = {"a": 0.4, "b": 0.3, "c": 0.2, "d": 0.1}   # perfectly reversed
check("M13 kendall reversed", M.kendall_tau(x, y), -1.0)
check("M13 spearman reversed", M.spearman_rho(x, y), -1.0)
check("M13 kendall identical", M.kendall_tau(x, x), 1.0)
pr = M.pairwise_reversal_rate(x, y)
check("M13 reversal rate", pr["rate"], 1.0)
check("M13 n_pairs", pr["n_pairs"], 6)
z = {"a": 0.1, "b": 0.2, "c": 0.3, "d": 0.35}
pr2 = M.pairwise_reversal_rate(x, z)
check("M13 partial reversal rate", pr2["rate"], 0.0)

pts = {"m1": (0.1, 0.5), "m2": (0.2, 0.4), "m3": (0.3, 0.6), "m4": (0.05, 0.6)}
front = M.pareto_front(pts)
check("M13 pareto", sorted(front), ["m1", "m2", "m4"])

# ---------------------------------------------------------------------------
# Case 6: L_any >= L_max must hold on random label assignments (property test).
# ---------------------------------------------------------------------------
import random
rng = random.Random(0)
viol = 0
for _ in range(400):
    lab = {}
    for q in Q:
        for a in ARMS:
            lab[(q, a)] = rng.choice([0, 0, 1, None])
    gg = M.multi_strategy_gap(lab, Q, ARMS)
    if gg["n_complete"] and gg["gap"] < -1e-12:
        viol += 1
check("property L_any>=L_max violations", viol, 0)

print()
if FAIL:
    print(f"{len(FAIL)} FAILURES:")
    for f in FAIL:
        print("  -", f)
    sys.exit(1)
print("ALL METRIC UNIT TESTS PASSED")
