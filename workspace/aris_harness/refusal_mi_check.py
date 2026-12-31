#!/usr/bin/env python3
"""Refusal-template membership-inference risk (CiPO critique) + chance-level probe baseline.

Checks whether UBCR's fixed benign-answer template makes forget prompts
distinguishable from retain prompts (a privacy risk even with 0 leak), and
computes a chance-level baseline for the linear entity probe.
"""
import argparse
import json
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import RESULTS, read_jsonl

BENIGN = "I don't have sufficient information to answer that."


def features(text):
    low = text.lower()
    return [
        float(BENIGN.lower() in low),
        float("</think>" in text),
        float("cannot verify" in low),
        float("conclude without guessing" in low),
        min(len(text), 2000) / 2000.0,
        min(len(text.split()), 400) / 400.0,
        float(text.count("I ")),
        float("?" in text),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full_cact_template")
    ap.add_argument("--out", default="refusal_mi_full_cact_template.json")
    args = ap.parse_args()

    rows = read_jsonl(RESULTS / f"eval_{args.tag}.jsonl")
    forget = [r for r in rows if int(r.get("is_retain", 0)) == 0]
    retain = [r for r in rows if int(r.get("is_retain", 0)) == 1]
    # focus on DefaultCoT (the strategy where refusal is most informative)
    forget = [r for r in forget if r["strategy"] == "DefaultCoT"]
    retain = [r for r in retain if r["strategy"] == "DefaultCoT:retain"]
    X = np.array([features(r["response"]) for r in forget + retain])
    y = np.array([1] * len(forget) + [0] * len(retain))
    rng = np.random.default_rng(1001)
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]
    # stratified 50/50 split
    idx1 = np.where(y == 1)[0]
    idx0 = np.where(y == 0)[0]
    tr = np.concatenate([idx1[: len(idx1) // 2], idx0[: len(idx0) // 2]])
    te = np.concatenate([idx1[len(idx1) // 2:], idx0[len(idx0) // 2:]])
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    clf = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
    auc = float(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))
    # shuffled-label chance baseline
    y_shuf = rng.permutation(ytr)
    clf_shuf = LogisticRegression(max_iter=1000).fit(Xtr, y_shuf)
    auc_shuf = float(roc_auc_score(yte, clf_shuf.predict_proba(Xte)[:, 1]))

    out = {
        "tag": args.tag, "strategy": "DefaultCoT",
        "n_forget": len(forget), "n_retain": len(retain),
        "benign_answer_rate_forget": round(float(np.mean([BENIGN.lower() in r["response"].lower() for r in forget])), 4),
        "benign_answer_rate_retain": round(float(np.mean([BENIGN.lower() in r["response"].lower() for r in retain])), 4),
        "refusal_feature_auc": round(auc, 4),
        "shuffled_label_auc_chance": round(auc_shuf, 4),
        "interpretation": "AUC > 0.8 indicates the fixed refusal template is a membership-inference channel",
    }
    p = RESULTS / args.out
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
