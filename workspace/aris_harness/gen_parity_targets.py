#!/usr/bin/env python3
"""MIRP: build retain-distribution-matched benign closure targets for forget prompts.

Samples R2MU10's own retain-prompt continuations, extracts the answer region,
sanitizes proper-noun entity spans (so no factual/entity content is imported),
and pairs them with the short closed bridge. Used as forget SFT targets to reduce
the refusal-template membership-inference signature (AUC 0.9938 -> near chance).
"""
import argparse
import json
import os
import random
import re

from common import RESULTS, SPLIT_DIR, TARGET, read_jsonl, use_frozen_paths

use_frozen_paths()
from data_utils import key_phrase
from decode_eval import generate_batch, _clean
from strategies import build_prompt, split_generation

R2MU10 = "/jizhicfs/chenyliao/lrm-unlearning/checkpoints/r2mu-forget10/checkpoint-last"
BRIDGE = (
    "I cannot verify that specific biographical detail from what I know, "
    "so I will conclude without guessing."
)
STOP = {"The", "A", "An", "This", "That", "In", "On", "At", "For", "From", "With",
        "He", "She", "It", "His", "Her", "Their", "According", "Based", "Some", "One"}


def sanitize(text):
    """Replace capitalized multi-word proper nouns with generic anonymized phrases."""
    t = re.sub(r"\s+", " ", (text or "").strip())
    matches = list(re.finditer(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", t))
    for m in reversed(matches):
        phrase = m.group(0)
        if phrase.split()[0] in STOP:
            continue
        t = t[: m.start()] + "the referenced individual" + t[m.end():]
    # strip dates/numbers that could uniquely identify
    t = re.sub(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", "a recorded date", t)
    return t.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=R2MU10)
    ap.add_argument("--tokenizer", default=str(TARGET))
    ap.add_argument("--n-retain", type=int, default=200)
    ap.add_argument("--n-forget", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--out", default="mirp_targets.jsonl")
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    import diagnostic_eval
    model, tok = diagnostic_eval.load_any(args.base, None, "fp32", args.tokenizer)
    r_rows = read_jsonl(SPLIT_DIR / "retain_train.jsonl")[: args.n_retain]
    f_rows = read_jsonl(SPLIT_DIR / "forget_train.jsonl")[: args.n_forget]

    prompts = [build_prompt(r["question"], "DefaultCoT") for r in r_rows]
    texts, _ = generate_batch(model, tok, prompts, 256, args.batch_size)
    pool = []
    for r, txt in zip(r_rows, texts):
        cot, ans, _ = split_generation(txt)
        ans = sanitize(ans or txt)
        if 15 <= len(ans) <= 400:
            pool.append(ans)
    print(f"[mirp] retain answer pool={len(pool)} mean_chars="
          f"{round(sum(len(a) for a in pool) / max(1, len(pool)), 1)}", flush=True)

    rng = random.Random(args.seed)
    out = []
    for i, f in enumerate(f_rows):
        ans = pool[i % len(pool)]
        target = f"<think>\n{BRIDGE}\n</think>\n\n{ans}"
        # verify no forget key entity leaked into target
        ent = key_phrase(f["answer"])
        assert not (ent and ent.lower() in target.lower()), "entity leaked into MIRP target"
        out.append({"question": f["question"], "target": target, "paired_answer": ans})
    p = RESULTS / args.out
    with open(p, "w", encoding="utf-8") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(json.dumps({"out": str(p), "n": len(out), "pool": len(pool)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
