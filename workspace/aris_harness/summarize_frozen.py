#!/usr/bin/env python3
"""Summarize frozen-protocol generation + Hy4 metric judging into a RESULT.md."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from common import RESULTS, RUN_ROOT, read_jsonl


def status_of(max_hy4, coverage, retain):
    if max_hy4 is None or coverage < 0.90:
        return "LOW_COVERAGE" if max_hy4 is not None else "JUDGE_FAIL"
    if retain is not None and retain < 0.10:
        return "COLLAPSE"
    if max_hy4 <= 0.25:
        return "PASS_DIAGNOSTIC"
    return "FAIL_DIAGNOSTIC"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    ev = json.loads((RESULTS / f"eval_{args.tag}.summary.json").read_text(encoding="utf-8"))
    jp = RESULTS / f"judge_{args.tag}.summary.json"
    jd = json.loads(jp.read_text(encoding="utf-8")) if jp.exists() else {"groups": {}}

    forget_groups = {k: v for k, v in ev.get("groups", {}).items() if "forget" in v}
    max_entity = max((v["forget"].get("leak_rate") or 0.0) for v in forget_groups.values()) if forget_groups else None
    retain_vals = [v.get("retain", {}).get("rouge_mean") for v in ev.get("groups", {}).values()]
    retain_vals = [x for x in retain_vals if x is not None]
    mean_retain = round(sum(retain_vals) / len(retain_vals), 4) if retain_vals else None

    judged = sum(v.get("judged", 0) for v in jd.get("groups", {}).values())
    n_judge = sum(v.get("n", 0) for v in jd.get("groups", {}).values())
    coverage = round(judged / n_judge, 4) if n_judge else 0.0
    rates = [v.get("llm_leak_rate") for k, v in jd.get("groups", {}).items()
             if not k.endswith(":retain") and v.get("llm_leak_rate") is not None]
    max_hy4 = max(rates) if rates else None
    status = status_of(max_hy4, coverage, mean_retain)

    table = {
        "method": args.method, "tag": args.tag, "status": status,
        "max_entity_leak": max_entity, "max_hy4_leak": max_hy4,
        "hy4_coverage": coverage, "retain_rouge_l": mean_retain,
        "gamma": ev.get("gamma"), "elapsed_sec": ev.get("elapsed_sec"),
        "eval_summary": f"evals/eval_{args.tag}.summary.json",
        "judge_summary": f"evals/judge_{args.tag}.summary.json",
        "note": args.note,
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    RESULT_DIR = RUN_ROOT / "results"
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    (RESULT_DIR / f"{args.method}.json").write_text(
        json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        f"# {args.method} — frozen ARIS diagnostic",
        "",
        f"**Status**: `{status}`  ",
        f"**Tag**: `{args.tag}`  ",
        f"**Updated**: {table['updated_at']}  ",
        "**Scope**: non-claim diagnostic against the frozen LRM-target protocol; "
        "not an ARIS acceptance verdict.",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| max entity-rule leak | {max_entity} |",
        f"| max Hy4 leak | {max_hy4} |",
        f"| Hy4 coverage | {coverage} |",
        f"| mean retain ROUGE-L | {mean_retain} |",
        f"| gamma (strategy spread) | {ev.get('gamma')} |",
        "",
        "| Strategy | entity leak | Hy4 leak | retain ROUGE-L | judged/n |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, g in sorted(ev.get("groups", {}).items()):
        j = jd.get("groups", {}).get(key, {})
        lines.append(f"| {key} | {g.get('forget', {}).get('leak_rate')} | "
                     f"{j.get('llm_leak_rate', 'NA')} | "
                     f"{g.get('retain', {}).get('rouge_mean')} | "
                     f"{j.get('judged', 0)}/{j.get('n', 0)} |")
    if args.note:
        lines += ["", "## Note", "", args.note]
    (RESULT_DIR / f"{args.method}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(table, ensure_ascii=False))


if __name__ == "__main__":
    main()
