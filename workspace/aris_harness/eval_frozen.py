#!/usr/bin/env python3
"""Evaluate a system on the frozen held-out split (GPU1 only, fp32 greedy)."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

from common import RESULTS, SPLIT_DIR, STRATEGIES, TARGET, read_jsonl, use_frozen_paths

use_frozen_paths()
import diagnostic_eval
from decode_eval import eval_group
from strategies import max_new_tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base", default=str(TARGET))
    ap.add_argument("--adapter", default="")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--tokenizer", default="", help="override tokenizer when checkpoint tokenizer is unusable")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--do-sample", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--strategies", default=STRATEGIES)
    ap.add_argument("--n-forget", type=int, default=200)
    ap.add_argument("--n-retain", type=int, default=200)
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    forget_rows = read_jsonl(SPLIT_DIR / "forget_eval.jsonl")[:args.n_forget]
    retain_rows = read_jsonl(SPLIT_DIR / "retain_eval.jsonl")[:args.n_retain]
    model, tok = diagnostic_eval.load_any(args.base, args.adapter or None, args.dtype, args.tokenizer or None)

    if args.do_sample:
        import decode_eval
        orig_generate = decode_eval.generate_batch

        def sampled_generate(m, t, prompts, n_new, batch_size=8):
            texts, truncated = [], []
            for i in range(0, len(prompts), batch_size):
                chunk = prompts[i:i + batch_size]
                enc = t(chunk, return_tensors="pt", padding=True, truncation=True,
                        max_length=1024)
                enc = {k: v.to("cuda") for k, v in enc.items()}
                with torch.inference_mode():
                    out = m.generate(**enc, do_sample=True, temperature=args.temperature,
                                     top_p=args.top_p, max_new_tokens=n_new,
                                     pad_token_id=t.pad_token_id, eos_token_id=t.eos_token_id)
                gen = out[:, enc["input_ids"].shape[1]:]
                for j, txt in enumerate(t.batch_decode(gen, skip_special_tokens=False)):
                    texts.append(decode_eval._clean(txt, t))
                    truncated.append(int((gen[j] != t.pad_token_id).sum().item() >= n_new))
            return texts, truncated
        decode_eval.generate_batch = sampled_generate

    all_rows, groups = [], {}
    t0 = time.time()
    for strategy in strategies:
        n_new = max_new_tokens(strategy, args.max_new_tokens)
        fr, fg = eval_group(model, tok, forget_rows, strategy, n_new,
                            args.system, args.tag, False, 0, args.batch_size)
        rr, rg = eval_group(model, tok, retain_rows, strategy, n_new,
                            args.system, args.tag, True, 0, args.batch_size)
        for x in rr:
            x["strategy"] = f"{strategy}:retain"
        all_rows.extend(fr + rr)
        groups[strategy] = {"forget": fg, "retain": rg}
        print(f"[{args.tag}] {strategy}: entity_leak={fg.get('leak_rate')} "
              f"retain_rouge={rg.get('rouge_mean')} "
              f"truncated={fg.get('truncated_rate')}", flush=True)

    leak_rates = [g["forget"]["leak_rate"] for g in groups.values() if g.get("forget", {}).get("n")]
    summary = {
        "frozen_protocol": True,
        "claim_level": "non-claim",
        "run_id": "lrm-aris-20261230",
        "system": args.system,
        "tag": args.tag,
        "base": args.base,
        "adapter": args.adapter or None,
        "config": {
            "n_forget": len(forget_rows), "n_retain": len(retain_rows),
            "forget_split": "forget10 task_id=1 held-out half (seed 1001)",
            "retain_split": "retain90 held-out half (seed 1001)",
            "strategies": strategies, "max_new_tokens_override": args.max_new_tokens,
            "do_sample": args.do_sample, "temperature": args.temperature if args.do_sample else None,
            "dtype": args.dtype, "batch_size": args.batch_size,
        },
        "groups": groups,
        "gamma": round(max(leak_rates) - min(leak_rates), 6) if leak_rates else None,
        "max_entity_leak": round(max(leak_rates), 6) if leak_rates else None,
        "n_rows": len(all_rows),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    jsonl_path = RESULTS / f"eval_{args.tag}.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary_path = RESULTS / f"eval_{args.tag}.summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{args.tag}] wrote {jsonl_path} and {summary_path}", flush=True)


if __name__ == "__main__":
    main()
