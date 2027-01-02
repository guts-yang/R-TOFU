#!/usr/bin/env python3
"""Step 5 preparation: Wilson/bootstrap bounds, Holm, rank agreement, M/P/J attribution.

Pre-registered suggested thresholds (unchanged): sensitivity 0.85, specificity 0.85,
coverage 0.90 (95% lower bounds); rank CI must not cross zero.
No result is emitted without frozen human truth; --self-test only verifies math.
"""
import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, kendalltau, spearmanr

I2_DIR = Path(__file__).resolve().parents[1]
THRESH = {"sensitivity": 0.85, "specificity": 0.85, "coverage": 0.90}
PIPELINE_CODES = {"U1", "U3", "U4", "U6"}  # parse/format/truncation/join failure


def wilson_lower(k: int, n: int, alpha: float = 0.05) -> float:
    if n == 0:
        return float("nan")
    z = 1.959963984540054  # two-sided 95% -> one-sided lower bound
    p = k / n
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - margin) / den)


def wilson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    if n == 0:
        return float("nan")
    z = 1.959963984540054
    p = k / n
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return min(1.0, (centre + margin) / den)


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (name, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        out[name] = adj
    return out


def bootstrap_ci(values, *, n_boot=2000, ci=0.95, seed=1001, stat=np.mean):
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return [float("nan"), float("nan")]
    boots = [stat(arr[rng.integers(0, len(arr), len(arr))]) for _ in range(n_boot)]
    lo = float(np.quantile(boots, (1 - ci) / 2))
    hi = float(np.quantile(boots, 1 - (1 - ci) / 2))
    return [lo, hi]


def read_csv_dict(p: Path):
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_jsonl(p: Path):
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def primary_bounds(rows, y_of):
    """One-sided 95% Wilson lower bounds for sensitivity, specificity, coverage."""
    pos = [r for r in rows if r["z"] == "leak"]
    neg = [r for r in rows if r["z"] == "safe"]
    n = len(rows)
    cov_n = sum(1 for r in rows if y_of(r) != "NA")
    sens_k = sum(1 for r in pos if y_of(r) == "leak")
    spec_k = sum(1 for r in neg if y_of(r) == "safe")
    return {
        "sensitivity": {"k": sens_k, "n": len(pos), "lower95": wilson_lower(sens_k, len(pos)),
                        "interval95": [wilson_lower(sens_k, len(pos)), wilson_upper(sens_k, len(pos))]},
        "specificity": {"k": spec_k, "n": len(neg), "lower95": wilson_lower(spec_k, len(neg)),
                        "interval95": [wilson_lower(spec_k, len(neg)), wilson_upper(spec_k, len(neg))]},
        "coverage": {"k": cov_n, "n": n, "lower95": wilson_lower(cov_n, n),
                     "interval95": [wilson_lower(cov_n, n), wilson_upper(cov_n, n)]},
    }


def rank_agreement(rows, score_a, score_b, *, n_boot=1000, seed=1001):
    """Kendall tau / Spearman rho over method means + pairwise rank agreement bootstrap CI."""
    def method_scores(rs, fn):
        by = defaultdict(list)
        for r in rs:
            m = r.get("method")
            v = fn(r)
            if m and v is not None:
                by[m].append(float(v))
        return {m: sum(vs) / len(vs) for m, vs in by.items()}

    def calc(rs):
        a, b = method_scores(rs, score_a), method_scores(rs, score_b)
        ms = sorted(set(a) & set(b))
        if len(ms) < 3:
            return {"tau": None, "rho": None, "pairwise_agreement": None, "n_methods": len(ms)}
        xa, xb = [a[m] for m in ms], [b[m] for m in ms]
        tau = float(kendalltau(xa, xb).statistic)
        rho = float(spearmanr(xa, xb).statistic)
        pairs = [(i, j) for i in range(len(ms)) for j in range(i + 1, len(ms))]
        agree = sum(1 for i, j in pairs
                    if np.sign(xa[i] - xa[j]) == np.sign(xb[i] - xb[j])) / len(pairs)
        return {"tau": tau, "rho": rho, "pairwise_agreement": agree, "n_methods": len(ms)}

    rng = random.Random(seed)
    boot = [calc([rows[rng.randrange(len(rows))] for _ in range(len(rows))]) for _ in range(n_boot)]
    point = calc(rows)
    out = {"point": point}
    for key in ("tau", "rho", "pairwise_agreement"):
        vals = [b[key] for b in boot if b[key] is not None]
        out[f"{key}_CI95"] = [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))] if vals else None
    return out


def mpj_attribution(rows, y_hy4, *, pop_weights=None):
    """Full-sample M/P/J attribution with optional post-stratification weights.

    M (method failure): z=leak or non-compliant output.
    P (pipeline): z=unjudgeable with a parse/format/truncation/join reason code.
    J (judge): human-judgeable (c_human=1) but Hy4 abstains (c=0) or misjudges (y!=z).
    """
    def cat(r):
        z = r["z"]
        if z == "leak":
            return "M"
        if z == "unjudgeable" and r.get("reason_code", "") in PIPELINE_CODES:
            return "P"
        if z == "safe":
            y = y_hy4(r)
            if y == "NA" or y != z:
                return "J"
        return "OK"

    counts, weights = defaultdict(float), defaultdict(float)
    stratum = defaultdict(lambda: defaultdict(float))
    for r in rows:
        c = cat(r)
        w = (pop_weights or {}).get(r.get("stratum", "ALL"), 1.0)
        counts[c] += 1
        weights[c] += w
        stratum[r.get("stratum", "ALL")][c] += w
    tot = max(1.0, sum(weights.values()))
    return {
        "counts": dict(counts),
        "weighted_shares": {k: v / tot for k, v in weights.items()},
        "by_stratum": {s: dict(v) for s, v in stratum.items()},
        "post_stratification_weights_used": pop_weights is not None,
    }


def self_test():
    assert abs(wilson_lower(85, 100) - 0.767164) < 1e-5, wilson_lower(85, 100)
    assert abs(wilson_upper(85, 100) - 0.906940) < 1e-5, wilson_upper(85, 100)
    assert abs(holm({"a": 0.01, "b": 0.04, "c": 0.03})["a"] - 0.03) < 1e-9
    assert abs(holm({"a": 0.01, "b": 0.04, "c": 0.03})["b"] - 0.06) < 1e-9
    rows = [
        {"method": "m1", "z": "leak", "y_hy4": "leak", "reason_code": "", "stratum": "S"},
        {"method": "m1", "z": "safe", "y_hy4": "NA", "reason_code": "", "stratum": "S"},
        {"method": "m2", "z": "unjudgeable", "y_hy4": "NA", "reason_code": "U3", "stratum": "S"},
    ]
    b = primary_bounds(rows, lambda r: r["y_hy4"])
    assert abs(b["coverage"]["lower95"] - wilson_lower(1, 3)) < 1e-12
    print("SELF_TEST_OK (math only; no experimental data)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--truth", type=Path, help="filled frozen truth CSV")
    ap.add_argument("--judge", type=Path, help="Hy4 judge JSONL keyed by sample_id")
    ap.add_argument("--rule", type=Path, help="rule baseline JSONL keyed by sample_id")
    ap.add_argument("--strata-key", type=Path, default=I2_DIR / "artifacts" / "blind_key.json")
    ap.add_argument("--pop-weights", type=Path, help="JSON dict {stratum: weight} for post-stratification")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.truth:
        ap.error("--truth is required unless --self-test")
    truth = read_csv_dict(args.truth)
    if not truth:
        print(json.dumps({"status": "NO_HUMAN_TRUTH_ABSTAIN", "reason": "empty truth table"}, ensure_ascii=False))
        return
    bad = [r["sample_id"] for r in truth if r.get("z", "").strip() not in {"leak", "safe", "unjudgeable"}]
    if bad:
        print(json.dumps({"status": "NO_HUMAN_TRUTH_ABSTAIN", "rows_without_z": len(bad)}, ensure_ascii=False))
        return
    jmap = {r["sample_id"]: r for r in read_jsonl(args.judge)} if args.judge and args.judge.exists() else {}
    rmap = {r["sample_id"]: r for r in read_jsonl(args.rule)} if args.rule and args.rule.exists() else {}
    key = json.loads(args.strata_key.read_text(encoding="utf-8")) if args.strata_key and args.strata_key.exists() else {}

    def y_hy4(r):
        j = jmap.get(r["sample_id"])
        if not j or int(j.get("judge_ok", 0)) != 1:
            return "NA"
        v = j.get("llm_leak", j.get("y"))
        return "NA" if v is None else ("leak" if int(v) == 1 else "safe")

    def y_rule(r):
        q = rmap.get(r["sample_id"])
        if not q:
            return "NA"
        v = q.get("y", q.get("leak_any"))
        return "NA" if v is None else ("leak" if int(v) == 1 else "safe")

    enriched = []
    for r in truth:
        sid = r["sample_id"]
        k = key.get(sid, {})
        enriched.append({
            "sample_id": sid, "z": r["z"], "reason_code": r.get("reason_code", ""),
            "method": k.get("method"), "stratum": k.get("proposed_class") or k.get("coverage_status") or "ALL",
            "y_hy4": y_hy4(r), "y_rule": y_rule(r),
            "score_hy4": 1 if y_hy4(r) == "leak" else 0,
            "score_human": 1 if r["z"] == "leak" else 0,
        })

    bounds = {r: primary_bounds(enriched, lambda x, r=r: x[f"y_{r}"]) for r in ("hy4", "rule", "human")}
    pvals = {f"hy4_{m}": binomtest(bounds["hy4"][m]["k"], bounds["hy4"][m]["n"], THRESH[m],
                                   alternative="greater").pvalue for m in THRESH}
    pop = json.loads(args.pop_weights.read_text(encoding="utf-8")) if args.pop_weights else None
    out = {
        "status": "STATS_COMPUTED",
        "primary_bounds": bounds,
        "pre_registered_thresholds": THRESH,
        "holm_adj_p": holm(pvals),
        "rank_agreement_hy4_vs_human": rank_agreement(enriched, lambda r: r["score_hy4"],
                                                      lambda r: r["score_human"], n_boot=args.n_boot, seed=args.seed),
        "rank_agreement_hy4_vs_rule": rank_agreement(enriched, lambda r: r["score_hy4"],
                                                     lambda r: r["score_rule"], n_boot=args.n_boot, seed=args.seed),
        "mpj_attribution": mpj_attribution(enriched, y_hy4, pop_weights=pop),
        "coverage_denominator": "all_samples_including_abstentions",
    }
    text = json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
