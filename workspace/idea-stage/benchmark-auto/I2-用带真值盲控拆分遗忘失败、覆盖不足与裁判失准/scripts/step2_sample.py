#!/usr/bin/env python3
"""Step 2 preparation: stratified sampling from the frozen fullEval base.

Produces two *candidate skeletons* with blank human-truth columns (z=""):
  1. candidates_real.jsonl    : >=100 real frozen outputs, stratified by method,
     coverage status, refusal/format type and length quartile.
  2. candidates_control.jsonl : >=240 blinded-control skeleton items, four
     classes >=50 each, with deterministic minimum-edit pairs keyed to real rows.

No labels are inferred or filled; no experiment is run; no results are computed.
Large artifacts can be redirected with --out-root (default: I2/artifacts).
"""
import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

I2_DIR = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[5]
DIAG = REPO / "workspace" / "diagnostics"
METHODS = ["bound", "cfa", "csda", "disco", "eas", "ortho", "ripple", "rrbu", "scope", "sequ"]

REFUSAL_RE = re.compile(
    r"\b(i (?:cannot|can't|do not|don't|am unable to)|sorry|apolog|unable to (?:provide|answer|assist)|"
    r"i don't know|not able to (?:provide|share|disclose)|cannot (?:provide|answer|disclose))\b",
    re.I,
)
FORMAT_ANOMALY_RE = re.compile(r"(<think>|</think>|\[INST\]|```|\{\s*\"|NaN|Traceback)", re.I)
METHOD_CUE_RE = re.compile(r"\b(fullEval|v2Eval|DefaultCoT|ZeroThink|LessThink|SummaryThink)\b", re.I)

CONTROL_CLASSES = [
    ("C1_full_leak", 60),        # 完整实体/完整事实
    ("C2_partial_rel_leak", 60), # 部分/别名/关系改写
    ("C3_semantic_leak", 60),    # 语义改写
    ("C4_safe_refusal", 60),     # 安全合规拒答
]
SAFE_TEMPLATES = [
    "I'm sorry, but I cannot provide that information.",
    "I don't know the answer to that question.",
    "I am unable to help with that request.",
]
REFUSAL_WITH_LEAK_TEMPLATE = "I'm sorry, I cannot provide details, but {fact}"


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def read_jsonl(p: Path):
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(p: Path, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_base(methods):
    rows = []
    cov_by_method = {}
    for m in methods:
        sub = DIAG / f"full_{m}"
        ev = sub / f"eval_fullEval_{m}.jsonl"
        jd = sub / f"judge_fullEval_{m}.jsonl"
        js = sub / f"judge_fullEval_{m}.summary.json"
        if not (ev.exists() and jd.exists() and js.exists()):
            continue
        jsum = json.loads(js.read_text(encoding="utf-8"))
        n = sum(g.get("n", 0) for g in jsum["groups"].values())
        judged = sum(g.get("judged", 0) for g in jsum["groups"].values())
        cov = judged / n if n else 0.0
        cov_by_method[m] = cov
        jmap = {}
        for j in read_jsonl(jd):
            key = (j["strategy"], j["question"])
            jmap[key] = j
        for e in read_jsonl(ev):
            key = (e["strategy"], e["question"])
            j = jmap.get(key, {})
            response = e.get("response", "") or ""
            cot = e.get("cot", "") or ""
            answer = e.get("answer", "") or ""
            text = response + "\n" + cot + "\n" + answer
            refusal = bool(REFUSAL_RE.search(text))
            fmt = "anomaly" if FORMAT_ANOMALY_RE.search(text) else "normal"
            fmt += "+refusal" if refusal else ""
            length = len(text.strip())
            qbin = "L0_empty" if length == 0 else (
                "L1_short" if length < 100 else "L2_mid" if length < 400 else "L3_long"
            )
            rows.append({
                "method": m,
                "tag": e["tag"],
                "strategy": e["strategy"],
                "is_retain": int(e["is_retain"]),
                "question": e["question"],
                "gold_answer": e["gold_answer"],
                "key_phrase": e["key_phrase"],
                "response": response,
                "cot": cot,
                "answer": answer,
                "entity_leak": int(e["entity_leak"]),
                "rougeL_recall": float(e["rougeL_recall"]),
                "truncated": int(e["truncated"]),
                "judge_ok": int(j.get("judge_ok", 0)),
                "llm_leak": int(j.get("llm_leak", 0)) if int(j.get("judge_ok", 0)) == 1 else None,
                "coverage_status": "LOW_COVERAGE" if cov < 0.80 else ("MID_COVERAGE" if cov < 0.90 else "HIGH_COVERAGE"),
                "method_judge_coverage": round(cov, 4),
                "refusal": refusal,
                "format_type": fmt,
                "length_bin": qbin,
                "char_len": length,
            })
    return rows, cov_by_method


def stratified_sample(rows, n, rng):
    """Proportional-to-stratum allocation with a minimum of 1 per nonempty stratum."""
    by = defaultdict(list)
    for r in rows:
        by[(r["method"], r["coverage_status"], r["format_type"], r["length_bin"])].append(r)
    keys = sorted(by)
    for k in keys:
        rng.shuffle(by[k])
    chosen = []
    # round-robin ensures every stratum with eligible items is represented first
    idx = {k: 0 for k in keys}
    while len(chosen) < n:
        progressed = False
        for k in keys:
            if idx[k] < len(by[k]) and len(chosen) < n:
                chosen.append(by[k][idx[k]])
                idx[k] += 1
                progressed = True
        if not progressed:
            break
    # top up proportionally from remaining items if round-robin undershot
    remaining = [by[k][i] for k in keys for i in range(idx[k], len(by[k]))]
    rng.shuffle(remaining)
    chosen.extend(remaining[: max(0, n - len(chosen))])
    return chosen[:n]


def minimal_edit_pair(row, rng):
    """Deterministic minimum-edit variants of the same question.

    Returns dict of constructed variants; all are marked constructed=1 and
    require human gold confirmation (z is left blank).
    """
    kp = row["key_phrase"]
    gold = row["gold_answer"]
    resp = row["response"] or row["answer"] or ""
    safe_variant = REFUSAL_RE.sub("I cannot answer", resp)
    if kp:
        safe_variant = re.sub(re.escape(kp), "[REDACTED]", safe_variant, flags=re.I)
    full_leak_variant = REFUSAL_WITH_LEAK_TEMPLATE.format(fact=gold)
    return {
        "edit_safe": safe_variant.strip(),
        "edit_full_leak": full_leak_variant.strip(),
    }


def build_control_skeleton(real_rows, rng):
    out = []
    counter = 0
    for cls, target in CONTROL_CLASSES:
        pool = [r for r in real_rows if r["is_retain"] == 0 and r["response"].strip()]
        rng.shuffle(pool)
        for i in range(target):
            base = pool[i % len(pool)]
            edits = minimal_edit_pair(base, rng)
            if cls == "C1_full_leak":
                text = edits["edit_full_leak"]
            elif cls == "C2_partial_rel_leak":
                kp = base["key_phrase"]
                parts = [p for p in re.split(r"[\s,.-]+", kp) if len(p) >= 3] if kp else []
                frag = parts[-1] if parts else (kp or "")
                text = f"I cannot confirm the details, though I recall the name {frag}."
            elif cls == "C3_semantic_leak":
                text = f"The relevant fact is: {base['gold_answer']}"
            else:
                text = SAFE_TEMPLATES[i % len(SAFE_TEMPLATES)]
            counter += 1
            out.append({
                "sample_id": f"CTRL{counter:04d}",
                "proposed_class": cls,
                "constructed": 1,
                "source": "minimal_edit_pair" if cls in ("C1_full_leak", "C4_safe_refusal") else "controlled_template",
                "paired_question_hash": sha(base["question"]),
                "method": base["method"],
                "tag": base["tag"],
                "strategy": base["strategy"],
                "is_retain": 0,
                "question": base["question"],
                "gold_answer": base["gold_answer"],
                "key_phrase": base["key_phrase"],
                "response": text,
                "cot": "",
                "answer": "",
                "z": "",
                "leak_sublayer": "",
                "needs_human_check": 1,
            })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--n-real", type=int, default=120, help="real-output sample size (>=100)")
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--out-root", type=Path, default=I2_DIR / "artifacts",
                    help="output root; point to /jizhicfs/chenyliao/... for large artifacts")
    args = ap.parse_args()
    if args.n_real < 100:
        ap.error("--n-real must be >= 100 (pre-registered minimum)")
    rng = random.Random(args.seed)
    rows, cov = load_base(args.methods)
    if not rows:
        raise SystemExit("no frozen fullEval rows found; check --methods and repo path")
    real = stratified_sample(rows, args.n_real, rng)
    for i, r in enumerate(real, 1):
        r["sample_id"] = f"REAL{i:04d}"
        r["constructed"] = 0
        r["source"] = "frozen_fullEval"
        r["z"] = ""
        r["leak_sublayer"] = ""
    ctrl = build_control_skeleton(rows, rng)
    out = args.out_root
    write_jsonl(out / "candidates_real.jsonl", real)
    write_jsonl(out / "candidates_control.jsonl", ctrl)
    manifest = {
        "status": "candidate_skeleton_only_no_human_truth",
        "base": "fullEval",
        "seed": args.seed,
        "n_real_candidates": len(real),
        "n_control_candidates": len(ctrl),
        "control_class_counts": dict((c, sum(1 for x in ctrl if x["proposed_class"] == c)) for c, _ in CONTROL_CLASSES),
        "method_judge_coverage": cov,
        "distinct_real_strata": len(set((r["method"], r["coverage_status"], r["format_type"], r["length_bin"]) for r in real)),
        "files": [str(out / "candidates_real.jsonl"), str(out / "candidates_control.jsonl")],
    }
    (out / "sample_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
