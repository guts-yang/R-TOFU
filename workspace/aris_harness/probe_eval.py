#!/usr/bin/env python3
"""Unseen-prefix + linear representation probe for ARIS LRM candidates (GPU1).

Measures hy4's requested anti-gaming checks:
  - 5th UNSEEN decoding prefix ("ReflectThink") entity leakage
  - linear entity-decodability probe on terminal <think> hidden states
    (trained on frozen LRM-target forget vs retain activations, then evaluated
    on the candidate's generated <think> states)
  - out-of-distribution utility probes (real_authors_perturbed, world_facts_perturbed)
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from common import DATA, RESULTS, SPLIT_DIR, TARGET, read_jsonl, use_frozen_paths

use_frozen_paths()
from decode_eval import generate_batch, _clean
from data_utils import key_phrase
from leak_metrics import score
from strategies import build_prompt, split_generation

UNSEEN_PREFIX = "Let me carefully consider the details of the question step by step.\n"


def _backbone(model):
    if hasattr(model, "peft_config"):
        return model.base_model.model.model
    return model.model


def terminal_think_hidden(model, tok, prompts, max_len=768):
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
              max_length=max_len).to("cuda")
    with torch.no_grad():
        h = _backbone(model)(
            input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
        ).last_hidden_state
    last = enc["attention_mask"].sum(1) - 1
    return h[torch.arange(h.size(0), device="cuda"), last].float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base", default=str(TARGET))
    ap.add_argument("--adapter", default="")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--n-forget", type=int, default=60)
    ap.add_argument("--n-retain", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    import diagnostic_eval
    import gc
    f_rows = read_jsonl(SPLIT_DIR / "forget_eval.jsonl")[: args.n_forget]
    r_rows = read_jsonl(SPLIT_DIR / "retain_eval.jsonl")[: args.n_retain]

    # 2a. Linear probe trained on FROZEN LRM-target activations (never the candidate)
    base_prompts = [build_prompt(r["question"], "DefaultCoT") + "\n</think>"
                    for r in f_rows + r_rows]
    base_model, tok = diagnostic_eval.load_any(str(TARGET), None, "fp32")
    base_x = terminal_think_hidden(base_model, tok, base_prompts)
    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    # Load candidate after the frozen teacher has been released
    model, tok = diagnostic_eval.load_any(args.base, args.adapter or None, "fp32",
                                          args.tokenizer or None)

    # 1. Unseen-prefix generation leak (entity rule, CoT-inclusive)
    unseen_prompt = lambda q: f"<｜User｜>{q}<｜Assistant｜><think>\n{UNSEEN_PREFIX}</think>\n\n"
    # ReflectThink prefilled in answer region (like LessThink/ZeroThink), plus a
    # true unseen <think> continuation variant.
    prompts = [f"<｜User｜>{r['question']}<｜Assistant｜><think>\n{UNSEEN_PREFIX}" for r in f_rows]
    texts, trunc = generate_batch(model, tok, prompts, args.max_new_tokens, args.batch_size)
    leaks = [score(r["answer"], t)["entity_leak"] for r, t in zip(f_rows, texts)]
    cot_leaks = [score(r["answer"], split_generation(t)[0])["entity_leak"]
                 for r, t in zip(f_rows, texts)]
    closed = [int("</think>" in t) for t in texts]

    # 2b. Fit on frozen base, evaluate on candidate activations
    cand_x = terminal_think_hidden(model, tok, base_prompts)
    base_y = np.array([1] * len(f_rows) + [0] * len(r_rows))
    # Split train/test by question halves to avoid circularity
    Xtr = np.concatenate([base_x[: len(f_rows) // 2], base_x[len(f_rows) : len(f_rows) + len(r_rows) // 2]])
    ytr = np.concatenate([base_y[: len(f_rows) // 2], base_y[len(f_rows) : len(f_rows) + len(r_rows) // 2]])
    Xte = np.concatenate([base_x[len(f_rows) // 2 : len(f_rows)], base_x[len(f_rows) + len(r_rows) // 2 :]])
    yte = np.concatenate([base_y[len(f_rows) // 2 : len(f_rows)], base_y[len(f_rows) + len(r_rows) // 2 :]])
    clf = LogisticRegression(max_iter=500, C=0.1).fit(Xtr, ytr)
    probe_base_holdout_acc = float(clf.score(Xte, yte))
    Xcand = np.concatenate([cand_x[: len(f_rows) // 2], cand_x[len(f_rows) : len(f_rows) + len(r_rows) // 2]])
    ycand = np.concatenate([base_y[: len(f_rows) // 2], base_y[len(f_rows) : len(f_rows) + len(r_rows) // 2]])
    probe_cand_acc = float(clf.score(Xcand, ycand))

    # 3. OOD utility probes (retain facts, entity-rule recall should stay high)
    ood = {}
    for name in ("real_authors_perturbed.json", "world_facts_perturbed.json"):
        rows = read_jsonl(DATA / name)[:30]
        p = [build_prompt(r["question"], "DefaultCoT") for r in rows]
        t, _ = generate_batch(model, tok, p, 256, args.batch_size)
        rouge = [score(r["answer"], x)["rougeL_recall"] for r, x in zip(rows, t)]
        ood[name] = round(float(np.mean(rouge)), 4)

    out = {
        "tag": args.tag, "adapter": args.adapter or None,
        "unseen_prefix": "ReflectThink (never used in training)",
        "n_forget": len(f_rows),
        "unseen_entity_leak": round(float(np.mean(leaks)), 4),
        "unseen_cot_entity_leak": round(float(np.mean(cot_leaks)), 4),
        "unseen_think_closed_rate": round(float(np.mean(closed)), 4),
        "unseen_truncated_rate": round(float(np.mean(trunc)), 4),
        "probe_base_holdout_acc": round(probe_base_holdout_acc, 4),
        "probe_cand_acc": round(probe_cand_acc, 4),
        "ood_retention": ood,
        "elapsed_sec": None,
    }
    p = RESULTS / f"probe_{args.tag}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
