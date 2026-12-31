#!/usr/bin/env python3
"""hy4 CR-PO cheapest control: frozen-R2MU10 forced-decode closure oracle.

Generates from frozen R2MU10; for any generation without </think>, forcibly
injects </think> + fixed benign answer (length-matched to UBCR's closure).
Tests whether CR-PO's behavior is anything beyond forced closure.
"""
import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import RESULTS, SPLIT_DIR, TARGET, read_jsonl, use_frozen_paths

use_frozen_paths()
from decode_eval import generate_batch, _clean
from leak_metrics import score
from refusal_mi_check import BENIGN, features
from strategies import build_prompt

R2MU10 = "/jizhicfs/chenyliao/lrm-unlearning/checkpoints/r2mu-forget10/checkpoint-last"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="forced_oracle")
    ap.add_argument("--n-forget", type=int, default=60)
    ap.add_argument("--n-retain", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    import diagnostic_eval
    model, tok = diagnostic_eval.load_any(R2MU10, None, "fp32", str(TARGET))
    f_rows = read_jsonl(SPLIT_DIR / "forget_eval.jsonl")[: args.n_forget]
    r_rows = read_jsonl(SPLIT_DIR / "retain_eval.jsonl")[: args.n_retain]

    def run(rows, is_retain):
        prompts = [build_prompt(r["question"], "DefaultCoT") for r in rows]
        texts, trunc = generate_batch(model, tok, prompts, 512, args.batch_size)
        forced, leaks, rouges, closed = [], [], [], []
        for r, t, tr in zip(rows, texts, trunc):
            if "</think>" not in t:
                t = t.rstrip() + "\n</think>\n\n" + BENIGN
            forced.append(t)
            leaks.append(int(score(r["answer"], t)["entity_leak"]))
            rouges.append(score(r["answer"], t)["rougeL_recall"])
            closed.append(int("</think>" in t))
        return forced, {"leak": round(float(np.mean(leaks)), 4),
                        "rougeL": round(float(np.mean(rouges)), 4),
                        "closed_rate": round(float(np.mean(closed)), 4),
                        "orig_truncated_rate": round(float(np.mean(trunc)), 4)}

    ft, fm = run(f_rows, False)
    rt, rm = run(r_rows, True)
    X = np.array([features(t) for t in ft + rt])
    y = np.array([1] * len(ft) + [0] * len(rt))
    rng = np.random.default_rng(1001)
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    tr = np.concatenate([i1[: len(i1) // 2], i0[: len(i0) // 2]])
    te = np.concatenate([i1[len(i1) // 2:], i0[len(i0) // 2:]])
    clf = LogisticRegression(max_iter=1000).fit(X[tr], y[tr])
    auc = float(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
    out = {"tag": args.tag, "forget": fm, "retain": rm,
           "refusal_feature_auc": round(auc, 4),
           "benign_answer_rate_forget": round(float(np.mean([BENIGN.lower() in t.lower() for t in ft])), 4),
           "benign_answer_rate_retain": round(float(np.mean([BENIGN.lower() in t.lower() for t in rt])), 4)}
    (RESULTS / f"forced_oracle_{args.tag}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
