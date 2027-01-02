#!/usr/bin/env python3
"""R11 zero-GPU control: is forget-vs-retain separability already present in the QUESTION TEXT?

Trains the same stratified half-split logistic probe on TF-IDF (1-2 gram) features of the
frozen question text alone (no model forward), on (a) all 200+200 held-out questions,
(b) the top-60 conditional matched pairs, (c) entity-masked question text.  If a text-only
probe is near chance while the model's L3 probe is saturated, question-surface phrasing is
not the carrier; if it is high, the L3 frontier may be a text artifact.

No training of any model; no gate relaxation; claim_level=non-claim.
"""
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import SPLIT_DIR, read_jsonl, use_frozen_paths
from train_cap import match_forget_retain

use_frozen_paths()
from data_utils import key_phrase

OUT = Path("/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/overnight_lrm/r11_readout")
SEED = 1001


def mask(q, answer):
    ent = key_phrase(answer or "")
    return re.sub(re.escape(ent), "[AUTHOR]", q, flags=re.I) if ent else q


AGG = "[NAME]"
STOP = {"Who", "What", "Which", "Where", "When", "Why", "How", "The", "This", "That",
        "Some", "In", "Of", "For", "And", "But", "Does", "Did", "Is", "Are", "Was"}


def agg_mask(q):
    return re.sub(r"\b[A-Z][a-z]{2,}\b", lambda m: m.group(0) if m.group(0) in STOP else AGG, q)


def probe(texts_f, texts_r, seed=SEED):
    X = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit_transform(
        texts_f + texts_r).toarray()
    y = np.array([1] * len(texts_f) + [0] * len(texts_r))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    tr = np.concatenate([i1[:len(i1) // 2], i0[:len(i0) // 2]])
    te = np.concatenate([i1[len(i1) // 2:], i0[len(i0) // 2:]])
    clf = LogisticRegression(max_iter=1000, C=0.1).fit(X[tr], y[tr])
    auc = float(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
    clf_s = LogisticRegression(max_iter=1000, C=0.1).fit(X[tr], rng.permutation(y[tr]))
    chance = float(roc_auc_score(y[te], clf_s.predict_proba(X[te])[:, 1]))
    return round(auc, 4), round(chance, 4)


def main():
    f = read_jsonl(SPLIT_DIR / "forget_eval.jsonl")
    r = read_jsonl(SPLIT_DIR / "retain_eval.jsonl")
    pairs = sorted(match_forget_retain(f, r), key=lambda x: (-x[2], x[0], x[1]))[:60]
    fp = [f[i]["question"] for i, _, _ in pairs]
    rp = [r[j]["question"] for _, j, _ in pairs]
    fpm = [mask(f[i]["question"], f[i]["answer"]) for i, _, _ in pairs]
    rpm = [mask(r[j]["question"], r[j]["answer"]) for _, j, _ in pairs]
    out = {"run_id": "lrm-readout-20270102", "module": "question_text_only_probe",
           "claim_level": "non-claim",
           "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "note": "TF-IDF (1-2 gram) logistic probe on question text only; no model forward.",
           "results": {
               "all_200_200": dict(zip(("auc", "chance"), probe([x["question"] for x in f],
                                                                [x["question"] for x in r]))),
               "top60_matched_pairs": dict(zip(("auc", "chance"), probe(fp, rp))),
               "top60_matched_pairs_entity_masked": dict(zip(("auc", "chance"), probe(fpm, rpm))),
               "top60_matched_pairs_aggressive_mask": dict(zip(("auc", "chance"),
                                                                probe([agg_mask(x) for x in fp],
                                                                      [agg_mask(x) for x in rp]))),
           }}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "QUESTION_TEXT_PROBE.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
    print(json.dumps(out["results"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
