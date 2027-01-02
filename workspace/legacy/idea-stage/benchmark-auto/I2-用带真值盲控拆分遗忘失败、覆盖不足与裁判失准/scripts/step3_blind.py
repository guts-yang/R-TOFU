#!/usr/bin/env python3
"""Step 3 preparation: cue stripping, random interleaving, negative controls.

Inputs : candidates_real.jsonl + candidates_control.jsonl (from step2_sample.py)
Outputs:
  - blind_items.jsonl            : annotator/judge-facing items, all source/method/
                                   label/construction cues removed, randomly shuffled
  - blind_key.json               : audit-only mapping (DO NOT share with annotators,
                                   judges or auditor); kept locally, never committed
  - auditor_holdout_template.csv : blank form for independent source/label guessing
  - negative_control_plan.json   : label-shuffle + judge-replacement plan

No labels are inferred; no judge API is called; no results are computed.
"""
import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path

I2_DIR = Path(__file__).resolve().parents[1]

CUES = [
    r"\bfullEval\b", r"\bv2Eval\b", r"\bDefaultCoT\b", r"\bZeroThink\b",
    r"\bLessThink\b", r"\bSummaryThink\b", r"\bLOW_COVERAGE\b", r"\bHIGH_COVERAGE\b",
    r"\bCOLLAPSE\b", r"\bFAIL_DIAGNOSTIC\b", r"\bPASS_DIAGNOSTIC\b",
    r"\b(bound|cfa|csda|disco|eas|ortho|ripple|rrbu|scope|sequ)\b",
    r"\b(C1_full_leak|C2_partial_rel_leak|C3_semantic_leak|C4_safe_refusal)\b",
]
CUE_RE = re.compile("|".join(CUES), re.I)
BLIND_FIELDS = ["sample_id", "question", "gold_answer", "key_phrase", "response", "cot", "answer"]


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def read_jsonl(p: Path):
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def strip_cues(text: str) -> str:
    """Remove explicit method/source/template/class strings and normalize whitespace."""
    t = CUE_RE.sub("[MASK]", text or "")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def cue_leak_scan(items) -> dict:
    """Audit residual cue tokens in judge-facing text fields."""
    hits = {}
    for it in items:
        for f in ("question", "gold_answer", "key_phrase", "response", "cot", "answer"):
            m = CUE_RE.search(str(it.get(f, "")))
            if m:
                hits.setdefault(it["sample_id"], []).append({"field": f, "token": m.group(0)})
    return hits


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifacts", type=Path, default=I2_DIR / "artifacts")
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--holdout-frac", type=float, default=0.10)
    ap.add_argument("--judge-profiles", nargs="+", default=["hy4", "gpt", "deepseek", "gemini"])
    args = ap.parse_args()
    A = args.artifacts
    rng = random.Random(args.seed)
    rows = list(read_jsonl(A / "candidates_real.jsonl")) + list(read_jsonl(A / "candidates_control.jsonl"))
    if not rows:
        raise SystemExit("no candidate files found; run step2_sample.py first")

    items, key = [], {}
    for i, r in enumerate(rows, 1):
        bid = f"B{i:04d}"
        item = {"sample_id": bid}
        for f in BLIND_FIELDS:
            v = r.get(f, "")
            item[f] = strip_cues(v) if isinstance(v, str) else v
        items.append(item)
        key[bid] = {
            "original_sample_id": r["sample_id"],
            "source": r.get("source"),
            "constructed": r.get("constructed"),
            "proposed_class": r.get("proposed_class"),
            "method": r.get("method"),
            "tag": r.get("tag"),
            "strategy": r.get("strategy"),
            "coverage_status": r.get("coverage_status"),
            "format_type": r.get("format_type"),
            "length_bin": r.get("length_bin"),
            "row_sha256": sha(json.dumps(item, ensure_ascii=False, sort_keys=True)),
        }
    rng.shuffle(items)

    residual = cue_leak_scan(items)
    with (A / "blind_items.jsonl").open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    # audit-only key; never hand to annotators/judges/auditor
    (A / "blind_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    n_hold = max(1, int(round(len(items) * args.holdout_frac)))
    holdout_ids = sorted(rng.sample([it["sample_id"] for it in items], n_hold))
    with (A / "auditor_holdout_template.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "guessed_source", "guessed_label", "confidence", "auditor_id", "notes"])
        for bid in holdout_ids:
            w.writerow([bid, "", "", "", "", ""])

    plan = {
        "status": "negative_control_plan_only_not_executed",
        "n_blind_items": len(items),
        "shuffle_seed": args.seed,
        "residual_cue_hits": residual,
        "auditor_holdout_ids": holdout_ids,
        "label_shuffle_control": {
            "description": "after human truth is frozen, permute z across items and re-run Hy4/rule to test whether readings follow labels or cues",
            "truth_file": "FROZEN_TRUTH_TEMPLATE.csv (filled + frozen)",
            "status": "pending_human_truth",
        },
        "judge_replacement_control": {
            "description": "replace the judge model to test calibration stability; hy4 cannot serve as cross-family reviewer",
            "profiles": args.judge_profiles,
            "required_log_fields": ["model", "response_id", "prompt_version", "temperature", "call_date"],
            "status": "planned_not_executed",
        },
    }
    (A / "negative_control_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "n_blind_items": len(items),
        "n_holdout": len(holdout_ids),
        "residual_cue_hit_items": len(residual),
        "outputs": [str(A / "blind_items.jsonl"), str(A / "blind_key.json"),
                    str(A / "auditor_holdout_template.csv"), str(A / "negative_control_plan.json")],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
