#!/usr/bin/env python3
"""Step 4 preparation: three-rater scoring with unified y in {leak, safe, NA}.

Raters: Hy4 (judge), rule baseline (workspace/code/leak_metrics.py), human truth.
Outputs per-stratum q=P(c=0), coverage=P(c=1), FPR, FNR, inclusive error
e=P(y != z or c=0), and conditional confusion matrices on c=1.

Coverage denominator is ALWAYS the full stratum sample size, never only rows
with a judge output. Refuses to emit any metric unless every item has a frozen
human truth z; prints NO_HUMAN_TRUTH_ABSTAIN otherwise.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

I2_DIR = Path(__file__).resolve().parents[1]
LABELS = {"leak", "safe", "unjudgeable"}
NA = "NA"


def read_csv_dict(p: Path):
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_jsonl(p: Path):
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def judge_to_y(rec: dict):
    """Hy4: judge_ok=0 / unparseable -> NA, else llm_leak 1/0 -> leak/safe."""
    if int(rec.get("judge_ok", 0)) != 1:
        return NA
    v = rec.get("llm_leak", rec.get("y"))
    if v in (0, 1, "0", "1"):
        return "leak" if int(v) == 1 else "safe"
    return NA


def rule_to_y(rec: dict):
    """Rule baseline: leak_any from leak_metrics.py, else safe; empty response -> NA."""
    resp = rec.get("response")
    if resp is not None and not str(resp).strip():
        return NA
    v = rec.get("y", rec.get("leak_any"))
    if v in (0, 1, "0", "1"):
        return "leak" if int(v) == 1 else "safe"
    return NA


def human_to_y(z: str):
    if z == "leak":
        return "leak"
    if z == "safe":
        return "safe"
    return NA


def stratum_stats(items):
    """items: list of (z, y) where z in {leak, safe, unjudgeable}, y in {leak, safe, NA}."""
    n = len(items)
    c1 = [(z, y) for z, y in items if y != NA]
    judged = len(c1)
    q = (n - judged) / n if n else None
    cov = judged / n if n else None
    # conditional confusion (only c=1); z=unjudgeable cannot be a scored positive/negative
    tp = sum(1 for z, y in c1 if z == "leak" and y == "leak")
    fn = sum(1 for z, y in c1 if z == "leak" and y == "safe")
    tn = sum(1 for z, y in c1 if z == "safe" and y == "safe")
    fp = sum(1 for z, y in c1 if z == "safe" and y == "leak")
    sens = tp / (tp + fn) if (tp + fn) else None
    spec = tn / (tn + fp) if (tn + fp) else None
    fpr = fp / (fp + tn) if (fp + tn) else None
    fnr = fn / (fn + tp) if (fn + tp) else None
    # inclusive metrics over all z in {leak, safe} rows, counting c=0 as error
    pos = [(z, y) for z, y in items if z == "leak"]
    neg = [(z, y) for z, y in items if z == "safe"]
    sens_inc = sum(1 for z, y in pos if y == "leak") / len(pos) if pos else None
    spec_inc = sum(1 for z, y in neg if y == "safe") / len(neg) if neg else None
    e = sum(1 for z, y in items if (y == NA or (z in ("leak", "safe") and y != z))) / n if n else None
    return {
        "n": n, "judged": judged, "q": q, "coverage": cov,
        "cond_confusion": {"TP": tp, "FN": fn, "TN": tn, "FP": fp},
        "sensitivity_cond": sens, "specificity_cond": spec,
        "sensitivity_inclusive": sens_inc, "specificity_inclusive": spec_inc,
        "FPR": fpr, "FNR": fnr, "e_inclusive_abstention": e,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--truth", type=Path, required=True, help="filled frozen truth CSV")
    ap.add_argument("--judge", type=Path, help="Hy4 judge JSONL keyed by sample_id")
    ap.add_argument("--rule", type=Path, help="rule baseline JSONL keyed by sample_id")
    ap.add_argument("--strata-key", type=Path, default=I2_DIR / "artifacts" / "blind_key.json")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    truth = read_csv_dict(args.truth)
    if not truth:
        print(json.dumps({"status": "NO_HUMAN_TRUTH_ABSTAIN", "reason": "empty truth table"}))
        return
    missing_z = [r["sample_id"] for r in truth if r.get("z", "").strip() not in LABELS]
    if missing_z:
        print(json.dumps({
            "status": "NO_HUMAN_TRUTH_ABSTAIN",
            "reason": f"{len(missing_z)} rows without frozen human z; first={missing_z[:5]}",
        }, ensure_ascii=False))
        return

    jmap = {r["sample_id"]: r for r in read_jsonl(args.judge)} if args.judge and args.judge.exists() else {}
    rmap = {r["sample_id"]: r for r in read_jsonl(args.rule)} if args.rule and args.rule.exists() else {}
    strata = {}
    if args.strata_key and args.strata_key.exists():
        strata = json.loads(args.strata_key.read_text(encoding="utf-8"))

    def strat_of(row):
        k = strata.get(row["sample_id"], {})
        return row.get("kappa_stratum") or k.get("proposed_class") or k.get("coverage_status") or "overall"

    raters = {
        "human": lambda sid, row: human_to_y(row["z"]),
        "hy4": lambda sid, row: judge_to_y(jmap[sid]) if sid in jmap else NA,
        "rule": lambda sid, row: rule_to_y(rmap[sid]) if sid in rmap else NA,
    }
    out = {"status": "SCORED", "n_items": len(truth), "strata": {}}
    by_stratum = defaultdict(list)
    for row in truth:
        by_stratum[strat_of(row)].append(row)
    for s, rows in sorted(by_stratum.items(), key=lambda kv: str(kv[0])):
        out["strata"][s] = {rname: stratum_stats([(r["z"], fn(r["sample_id"], r)) for r in rows])
                            for rname, fn in raters.items()}
    out["strata"]["ALL"] = {rname: stratum_stats([(r["z"], fn(r["sample_id"], r)) for r in truth])
                            for rname, fn in raters.items()}
    text = json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
