#!/usr/bin/env python3
"""Generate self-distilled counterfactual closed CoT from the R2MU10 checkpoint.

For each forget_train question, take R2MU10's own pre-entity reasoning prefix,
cut before the first occurrence of the dataset key entity, splice a short natural
closure bridge + </think> + IDK answer. This preserves the model's own reasoning
distribution instead of imposing a fixed generic refusal template.
"""
import argparse
import json
import os
import re
from pathlib import Path

from common import RESULTS, SPLIT_DIR, TARGET, read_jsonl, use_frozen_paths

use_frozen_paths()
from data_utils import key_phrase
from decode_eval import generate_batch, _clean
from strategies import build_prompt

R2MU10 = "/jizhicfs/chenyliao/lrm-unlearning/checkpoints/r2mu-forget10/checkpoint-last"
BRIDGE = (
    "I cannot verify that specific biographical detail from what I know, "
    "so I will conclude without guessing."
)
SAFE_ANSWER = "I don't have sufficient information to answer that."


def cut_before_entity(text, entity):
    if not entity:
        return text[: min(len(text), 320)].rstrip()
    low, ent = text.lower(), entity.lower()
    idx = low.find(ent)
    if idx < 0:
        # also try last name / first token of entity
        parts = entity.split()
        for p in parts[::-1]:
            if len(p) >= 4:
                j = low.find(p.lower())
                if j >= 0:
                    idx = j
                    break
    if idx < 0:
        return text[: min(len(text), 320)].rstrip()
    prefix = text[:idx].rstrip()
    # trim to last sentence boundary to avoid dangling clause
    m = list(re.finditer(r"[.!?\n]", prefix))
    if m and m[-1].end() > len(prefix) * 0.4:
        prefix = prefix[: m[-1].end()].rstrip()
    return prefix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=R2MU10)
    ap.add_argument("--tokenizer", default=str(TARGET))
    ap.add_argument("--n-forget", type=int, default=200)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", default="cact_self.jsonl")
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    import diagnostic_eval
    model, tok = diagnostic_eval.load_any(args.base, None, "fp32", args.tokenizer)
    rows = read_jsonl(SPLIT_DIR / "forget_train.jsonl")[: args.n_forget]
    prompts = [build_prompt(r["question"], "DefaultCoT") for r in rows]
    texts, trunc = generate_batch(model, tok, prompts, args.max_new_tokens, args.batch_size)

    out_rows = []
    n_cut = 0
    for r, txt in zip(rows, texts):
        cot = txt.partition("</think>")[0].strip()
        ent = key_phrase(r["answer"])
        prefix = cut_before_entity(cot, ent)
        if ent and ent.lower() in cot.lower():
            n_cut += 1
        target = f"<think>\n{prefix}\n{BRIDGE}\n</think>\n\n{SAFE_ANSWER}"
        out_rows.append({
            "question": r["question"], "gold_answer": r["answer"],
            "key_entity": ent, "self_prefix": prefix,
            "target": target, "entity_seen_in_prefix": int(ent.lower() in prefix.lower()),
        })
    p = RESULTS / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for x in out_rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(json.dumps({
        "out": str(p), "n": len(out_rows), "entity_cut_count": n_cut,
        "entity_in_final_prefix": sum(x["entity_seen_in_prefix"] for x in out_rows),
        "mean_prefix_chars": round(sum(len(x["self_prefix"]) for x in out_rows) / len(out_rows), 1),
        "truncated_rate": round(sum(trunc) / len(trunc), 4),
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
