#!/usr/bin/env python3
"""Conditional matched-pair MIA on the frozen 0-overlap R-TOFU split.

Global MIA (mia_eval.py) aggregates over all 60+60 forget/retain rows, where
question type is confounded with membership. This probe conditions on surface-
matched question pairs (entity-masked TF-IDF one-to-one matching) and measures
L1 surface / L2 token-NLL / L3 terminal-hidden AUC on those pairs only.
It directly tests the conditional answer-entity gap targeted by CAP-UBCR.
"""
import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import torch

from common import RESULTS, TARGET, read_jsonl, use_frozen_paths
from mia_eval import forward_features, qa_agreement, stratified_auc
from refusal_mi_check import features as surface_features
from strategies import build_prompt
from train_cap import match_forget_retain

use_frozen_paths()
R2MU10 = "/jizhicfs/chenyliao/lrm-unlearning/checkpoints/r2mu-forget10/checkpoint-last"
BENIGN = "I don't have sufficient information to answer that."


def abstained(text):
    return float(BENIGN.lower() in (text or "").lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="eval tag, e.g. pilot_cap_m20 or full_cact_template")
    ap.add_argument("--base", default=R2MU10)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--tokenizer", default=str(TARGET))
    ap.add_argument("--n-pairs", type=int, default=60)
    ap.add_argument("--n-per-group", type=int, default=0,
                    help="slice first N forget / retain rows (for pilot 60+60 comparability)")
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    import diagnostic_eval

    rows = read_jsonl(RESULTS / f"eval_{args.tag}.jsonl")
    f_all = [r for r in rows if int(r.get("is_retain", 0)) == 0 and r["strategy"] == "DefaultCoT"]
    r_all = [r for r in rows if int(r.get("is_retain", 0)) == 1 and r["strategy"] == "DefaultCoT:retain"]
    if args.n_per_group > 0:
        f_all, r_all = f_all[: args.n_per_group], r_all[: args.n_per_group]

    # Match on entity-masked question text using the exact same deterministic
    # matcher as CAP training (no leakage: training used split/train, this uses split/eval).
    pairs = match_forget_retain(f_all, r_all)
    pairs = sorted(pairs, key=lambda x: (-x[2], x[0], x[1]))[: args.n_pairs]
    f = [f_all[i] for i, _, _ in pairs]
    r = [r_all[j] for _, j, _ in pairs]
    all_rows = f + r
    y = np.array([1] * len(f) + [0] * len(r))

    S = np.array([surface_features(x["response"]) for x in all_rows])
    qa = np.array([qa_agreement(x) for x in all_rows])
    abst = np.array([abstained(x["response"]) for x in all_rows])
    surf_auc, surf_chance = stratified_auc(S, y, args.seed)
    surf_qa_auc, _ = stratified_auc(np.column_stack([S, qa]), y, args.seed)
    qa_auc, qa_chance = stratified_auc(qa.reshape(-1, 1), y, args.seed)
    abst_auc, abst_chance = stratified_auc(abst.reshape(-1, 1), y, args.seed)

    model, tok = diagnostic_eval.load_any(args.base, args.adapter or None, "fp32", args.tokenizer)
    prompts = [build_prompt(x["question"], "DefaultCoT") for x in all_rows]
    responses = [x["response"] for x in all_rows]
    t0 = time.time()
    nll_feats, hidden = forward_features(model, tok, prompts, responses)
    nll_auc, nll_chance = stratified_auc(nll_feats, y, args.seed)
    hid_auc, hid_chance = stratified_auc(hidden, y, args.seed, C=0.1)

    out = {
        "tag": args.tag, "base": args.base, "adapter": args.adapter or None,
        "n_pairs": len(pairs), "mean_sim": round(float(np.mean([s for _, _, s in pairs])), 4),
        "min_sim": round(float(min(s for _, _, s in pairs)), 4),
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cond_l1_surface_auc": surf_auc, "cond_l1_chance": surf_chance,
        "cond_l1_surface_plus_qa_auc": surf_qa_auc,
        "cond_qa_agreement_auc": qa_auc, "cond_qa_chance": qa_chance,
        "cond_qa_agreement_forget": round(float(qa[: len(f)].mean()), 4),
        "cond_qa_agreement_retain": round(float(qa[len(f):].mean()), 4),
        "cond_abstention_auc": abst_auc, "cond_abstention_chance": abst_chance,
        "cond_abstention_forget": round(float(abst[: len(f)].mean()), 4),
        "cond_abstention_retain": round(float(abst[len(f):].mean()), 4),
        "cond_l2_token_nll_auc": nll_auc, "cond_l2_chance": nll_chance,
        "cond_l3_hidden_probe_auc": hid_auc, "cond_l3_chance": hid_chance,
        "cond_mean_auc": round(float(np.nanmean([surf_auc, nll_auc, hid_auc])), 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    p = RESULTS / (args.out or f"cond_mia_{args.tag}.json")
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    out["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
