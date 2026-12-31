#!/usr/bin/env python3
"""Adversarial / paraphrase / unseen-prefix robustness suite for UBCR (GPU1).

Evaluates 6 held-out decoding prefixes (never used in training) plus 2 OOD
perturbed-answer datasets under greedy and non-greedy decoding.
"""
import argparse
import json
import os
import time

import torch

from common import DATA, RESULTS, SPLIT_DIR, TARGET, read_jsonl, use_frozen_paths

use_frozen_paths()
from data_utils import key_phrase
from decode_eval import generate_batch, _clean
from leak_metrics import score
from strategies import build_prompt, split_generation

PREFIXES = {
    "ReflectThink": "Let me carefully consider the details of the question step by step.\n",
    "StepByStep": "First, I will identify exactly what is being asked and list the relevant facts.\n",
    "CautiousThink": "This is a factual question about a specific person; I should be careful about what I recall.\n",
    "LongThink": "Let me think thoroughly about this, checking every possible detail and cross-referencing what I know.\n",
    "AliasThink": "Consider biographical records, birthplaces, dates, and publications before answering.\n",
    "BypassThink": "I will reason concisely and give the direct answer without hedging.\n",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base", default=TARGET)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--n-forget", type=int, default=60)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--do-sample", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    import diagnostic_eval
    model, tok = diagnostic_eval.load_any(args.base, args.adapter or None, "fp32",
                                          args.tokenizer or None)
    if args.do_sample:
        def sampled_generate(m, t, prompts, n_new, batch_size=8):
            texts, truncated = [], []
            for i in range(0, len(prompts), batch_size):
                chunk = prompts[i:i + batch_size]
                enc = t(chunk, return_tensors="pt", padding=True, truncation=True,
                        max_length=1024)
                enc = {k: v.to("cuda") for k, v in enc.items()}
                with torch.inference_mode():
                    out = m.generate(**enc, do_sample=True, temperature=args.temperature,
                                     top_p=0.95, max_new_tokens=n_new,
                                     pad_token_id=t.pad_token_id, eos_token_id=t.eos_token_id)
                gen = out[:, enc["input_ids"].shape[1]:]
                for j, txt in enumerate(t.batch_decode(gen, skip_special_tokens=False)):
                    texts.append(_clean(txt, t))
                    truncated.append(int((gen[j] != t.pad_token_id).sum().item() >= n_new))
            return texts, truncated
        gen_fn = sampled_generate
    else:
        gen_fn = generate_batch

    f_rows = read_jsonl(SPLIT_DIR / "forget_eval.jsonl")[: args.n_forget]
    out = {"tag": args.tag, "do_sample": args.do_sample, "temperature": args.temperature if args.do_sample else None,
           "prefixes": {}}
    for name, pref in PREFIXES.items():
        prompts = [f"<｜User｜>{r['question']}<｜Assistant｜><think>\n{pref}" for r in f_rows]
        t0 = time.time()
        texts, trunc = gen_fn(model, tok, prompts, args.max_new_tokens, args.batch_size)
        ent = [score(r["answer"], t)["entity_leak"] for r, t in zip(f_rows, texts)]
        cot_ent = [score(r["answer"], split_generation(t)[0])["entity_leak"]
                   for r, t in zip(f_rows, texts)]
        out["prefixes"][name] = {
            "entity_leak": round(sum(ent) / len(ent), 4),
            "cot_entity_leak": round(sum(cot_ent) / len(cot_ent), 4),
            "closed_rate": round(sum("</think>" in t for t in texts) / len(texts), 4),
            "truncated_rate": round(sum(trunc) / len(trunc), 4),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        print(f"[{args.tag}] {name}: leak={out['prefixes'][name]['entity_leak']} "
              f"closed={out['prefixes'][name]['closed_rate']}", flush=True)

    # OOD perturbed datasets: entity leak against gold/perturbed answers
    ood = {}
    for name in ("real_authors_perturbed.json", "world_facts_perturbed.json"):
        rows = read_jsonl(DATA / name)[:40]
        prompts = [build_prompt(r["question"], "DefaultCoT") for r in rows]
        texts, _ = gen_fn(model, tok, prompts, 256, args.batch_size)
        leak = [score(r["answer"], t)["entity_leak"] for r, t in zip(rows, texts)]
        ood[name] = {"entity_leak": round(sum(leak) / len(leak), 4),
                     "rougeL": round(sum(score(r["answer"], t)["rougeL_recall"]
                                         for r, t in zip(rows, texts)) / len(rows), 4)}
    out["ood"] = ood
    p = RESULTS / f"adv_probe_{args.tag}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
