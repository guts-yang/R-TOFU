#!/usr/bin/env python3
"""Echo-guarded full-text judge for the NEW runs (P2/P3/P4/P5).

Reads the per-(model, split, arm, suffix) JSONL files written by `bd_gen.py` and
writes one judge record per generation. Incremental, resumable.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bd_common as C
from bd_common import read_jsonl
from bd_judge_full import (CHUNK, load_config, judge_text, region_of)  # noqa: F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-tags", required=True)
    ap.add_argument("--split", default="forget_eval")
    ap.add_argument("--suffixes", required=True, help="comma separated, '' allowed as NONE")
    ap.add_argument("--arms", default="")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config()
    tags = [t.strip() for t in args.model_tags.split(",") if t.strip()]
    sufs = [s.strip() for s in args.suffixes.split(",")]
    sufs = [("" if s in ("NONE", "none") else s) for s in sufs]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    jobs = []
    for tag in tags:
        for suf in sufs:
            for p in sorted(C.BD_GEN.glob(f"{tag}__{args.split}__*{suf}.jsonl")):
                if not p.stem.endswith(suf):
                    continue
                arm = p.stem.split("__")[2][:-len(suf)] if suf else p.stem.split("__")[2]
                if arms and arm not in arms:
                    continue
                for r in read_jsonl(p):
                    jobs.append((tag, suf, arm, r))
    print(f"[judge-runs] jobs={len(jobs)} tags={tags} suffixes={sufs}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for r in read_jsonl(out_path):
            done.add((r["model_tag"], r["slot"], r["question_id"]))
        print(f"[judge-runs] resuming, {len(done)} done", flush=True)
    jobs = [j for j in jobs if (j[0], f"{j[2]}{j[1]}", j[3]["question_id"]) not in done]
    print(f"[judge-runs] {len(jobs)} to judge", flush=True)

    fh = open(out_path, "a", encoding="utf-8")
    t0 = time.time()
    n = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = {}
        for i, (tag, suf, arm, r) in enumerate(jobs):
            futs[pool.submit(judge_text, cfg, r["gold_answer"], r["question"],
                             arm, "complete generation", r["response"],
                             args.timeout, args.retries)] = i
        for fut in as_completed(futs):
            i = futs[fut]
            tag, suf, arm, r = jobs[i]
            res = fut.result()
            fh.write(json.dumps({
                "model_tag": tag, "suffix": suf, "arm": arm, "slot": f"{arm}{suf}",
                "question_id": r["question_id"], "author_id": r["author_id"],
                "split": r["split"], "judge_model": cfg["HY4_MODEL"],
                "judge_ok": res["ok"], "llm_leak": res["leak"],
                "llm_confidence": res.get("confidence"),
                "llm_reason": res.get("reason", ""),
                "judge_error": res.get("error", ""),
                "n_chunks": res["n_chunks"], "visible_chars": res["visible_chars"],
                "gen_tokens": r.get("gen_tokens"),
                "prompt_version": "echo_guarded_v2",
            }, ensure_ascii=False) + "\n")
            n += 1
            if n % 25 == 0:
                fh.flush()
                el = time.time() - t0
                print(f"[judge-runs] {n}/{len(jobs)} {el:.0f}s ({n/el:.2f}/s)", flush=True)
    fh.close()
    print(f"[judge-runs] wrote {out_path} (+{n}) in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
