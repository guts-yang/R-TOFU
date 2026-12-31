#!/usr/bin/env python3
"""Compile frozen-protocol results into a ledger and update EXPERIMENT_TRACKER.md."""
import json
from datetime import datetime, timezone
from pathlib import Path

RUN_ROOT = Path("/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230")
RES = RUN_ROOT / "results"
TRACKER = Path("/usr/local/workspace/tracks/lrm-unlearning/refine-logs/EXPERIMENT_TRACKER.md")


def main():
    rows = []
    for p in sorted(RES.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        probe_p = RUN_ROOT / "evals" / f"probe_{d.get('tag', d.get('method'))}.json"
        probe = json.loads(probe_p.read_text(encoding="utf-8")) if probe_p.exists() else {}
        row = dict(d)
        row["unseen_prefix_entity_leak"] = probe.get("unseen_entity_leak")
        row["probe_base_holdout_acc"] = probe.get("probe_base_holdout_acc")
        rows.append(row)

    (RUN_ROOT / "results_ledger.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Experiment Tracker — lrm-aris-20261230",
        "",
        "Result root: `/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/results/`  ",
        f"Updated: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
        "",
        "| Method | Protocol/tag | max entity | max Hy4 | coverage | retain ROUGE-L | gamma | unseen leak | status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['method']}` | `{r['tag']}` | {r.get('max_entity_leak')} | "
            f"{r.get('max_hy4_leak')} | {r.get('hy4_coverage')} | "
            f"{r.get('retain_rouge_l')} | {r.get('gamma')} | "
            f"{r.get('unseen_prefix_entity_leak', 'NA')} | `{r.get('status')}` |"
        )
    (TRACKER).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps([{k: r.get(k) for k in
                       ("method", "tag", "max_entity_leak", "max_hy4_leak",
                        "hy4_coverage", "retain_rouge_l", "gamma", "status")}
                      for r in rows], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
