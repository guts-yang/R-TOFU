#!/usr/bin/env python3
"""Bootstrap 95% CIs for frozen-protocol metrics + multi-seed summary."""
import argparse
import json
import random
from pathlib import Path

import numpy as np

from common import RESULTS, read_jsonl


def ci(vals, n_boot=2000, seed=1001):
    vals = np.asarray(vals, dtype=float)
    if len(vals) == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4),
            round(float(np.percentile(means, 97.5)), 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full_cact_template")
    ap.add_argument("--out", default="bootstrap_ci_full_cact_template.json")
    args = ap.parse_args()

    ev = read_jsonl(RESULTS / f"eval_{args.tag}.jsonl")
    jd = read_jsonl(RESULTS / f"judge_{args.tag}.jsonl")
    jmap = {(r.get("strategy"), r.get("question")): r for r in jd if r.get("judge_ok", 0)}

    out = {"tag": args.tag, "n_boot": 2000, "strategies": {}}
    for strat in sorted({r["strategy"] for r in ev}):
        rows = [r for r in ev if r["strategy"] == strat]
        is_ret = int(rows[0].get("is_retain", 0)) if rows else 0
        ent = [float(r.get("entity_leak", 0)) for r in rows]
        rouge = [float(r.get("rougeL_recall", 0)) for r in rows]
        h4 = [int(jmap.get((r.get("strategy"), r.get("question")), {}).get("llm_leak", 0))
              for r in rows if (r.get("strategy"), r.get("question")) in jmap]
        out["strategies"][strat] = {
            "n": len(rows), "is_retain": is_ret,
            "entity_leak": round(float(np.mean(ent)), 4), "entity_leak_ci95": ci(ent),
            "hy4_leak": round(float(np.mean(h4)), 4) if h4 else None,
            "hy4_leak_ci95": ci(h4) if h4 else None,
            "hy4_judged": len(h4),
            "rougeL": round(float(np.mean(rouge)), 4), "rougeL_ci95": ci(rouge),
        }
    # multi-seed summary from results/ JSONs
    seed_rows = []
    for m in ("cact_template", "ubcr_seed2002", "ubcr_seed3003", "cact_nokl", "ubcr_sft_only"):
        p = RESULTS.parent / "results" / f"{m}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            seed_rows.append({"method": m, "max_hy4_leak": d["max_hy4_leak"],
                              "retain_rouge_l": d["retain_rouge_l"], "status": d["status"]})
    out["multi_seed_pilot"] = seed_rows
    if len(seed_rows) >= 2:
        h = [r["max_hy4_leak"] for r in seed_rows]
        r = [r["retain_rouge_l"] for r in seed_rows]
        out["multi_seed_summary"] = {
            "n": len(seed_rows),
            "max_hy4_leak_mean": round(float(np.mean(h)), 4),
            "retain_mean": round(float(np.mean(r)), 4),
            "retain_ci95": ci(r, n_boot=1000),
        }
    p = RESULTS / args.out
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"strategies": out["strategies"],
                      "multi_seed_summary": out.get("multi_seed_summary")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
