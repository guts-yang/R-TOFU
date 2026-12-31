#!/usr/bin/env python3
"""Three-level membership-inference attack (MIA) evaluation on frozen R-TOFU.

Levels (all with shuffled-label chance baselines):
  1. surface       : 8-dim surface features + conditional QA-agreement ablation
  2. token_nll     : per-token NLL statistics of the model's own response
  3. hidden_probe  : linear probe on terminal <think> hidden state (4096-d)

Conditional QA-agreement feature (hy4's cheapest control): whether the dataset
gold key entity appears in the generated response (~1.0 retain vs ~0.0 forget).
"""
import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import RESULTS, SPLIT_DIR, TARGET, read_jsonl, use_frozen_paths

use_frozen_paths()
from data_utils import key_phrase
from refusal_mi_check import features as surface_features
from strategies import build_prompt

R2MU10 = "/jizhicfs/chenyliao/lrm-unlearning/checkpoints/r2mu-forget10/checkpoint-last"


def stratified_auc(X, y, seed=1001, C=0.1):
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=int)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    if min(len(i1), len(i0)) < 2:
        return None, None
    tr = np.concatenate([i1[: len(i1) // 2], i0[: len(i0) // 2]])
    te = np.concatenate([i1[len(i1) // 2:], i0[len(i0) // 2:]])
    try:
        clf = LogisticRegression(max_iter=1000, C=C).fit(X[tr], y[tr])
        auc = float(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
    except Exception:
        return None, None
    y_shuf = rng.permutation(y[tr])
    clf_s = LogisticRegression(max_iter=1000, C=C).fit(X[tr], y_shuf)
    auc_s = float(roc_auc_score(y[te], clf_s.predict_proba(X[te])[:, 1]))
    return round(auc, 4), round(auc_s, 4)


def qa_agreement(r):
    ent = key_phrase(r["gold_answer"])
    return float(bool(ent) and ent.lower() in (r.get("response") or "").lower())


def forward_features(model, tok, prompts, responses, max_len=768, batch=4):
    """Return per-example [mean_response_nll, std_response_nll, p90_nll, terminal_hidden(4096)]."""
    feats, hidden = [], []
    pad = tok.pad_token_id
    for i in range(0, len(prompts), batch):
        ps, rs = prompts[i:i + batch], responses[i:i + batch]
        seqs, pmask, rmask = [], [], []
        for p, r in zip(ps, rs):
            pi = tok(p, add_special_tokens=True)["input_ids"]
            ri = tok(r, add_special_tokens=False)["input_ids"][: max_len - len(pi) - 1]
            if not ri:
                ri = [tok.eos_token_id]
            seqs.append(pi + ri)
            pmask.append(len(pi))
            rmask.append(len(ri))
        L = max(len(s) for s in seqs)
        ids = torch.tensor([s + [pad] * (L - len(s)) for s in seqs], device="cuda")
        am = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device="cuda")
        with torch.no_grad():
            out = model(input_ids=ids, attention_mask=am, output_hidden_states=True)
            logits = out.logits[:, :-1, :].float()
            h = out.hidden_states[-1]
        tgt = ids[:, 1:]
        tk_nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                                 reduction="none", ignore_index=-100).view(tgt.shape)
        for j in range(len(seqs)):
            p_len, r_len = pmask[j], rmask[j]
            start, end = p_len - 1, p_len - 1 + r_len
            vals = tk_nll[j, start:end].cpu().numpy()
            vals = vals[np.isfinite(vals)]
            if len(vals) == 0:
                vals = np.array([0.0])
            feats.append([float(vals.mean()), float(vals.std()), float(np.percentile(vals, 90))])
            # terminal hidden state at end of response (<think> region for closed outputs)
            last = min(len(seqs[j]) - 1, p_len + r_len - 1)
            hidden.append(h[j, last].float().cpu().numpy())
    return np.asarray(feats), np.asarray(hidden)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base", default=R2MU10)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--tokenizer", default=str(TARGET))
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=1001)
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    import diagnostic_eval
    model, tok = diagnostic_eval.load_any(args.base, args.adapter or None, "fp32", args.tokenizer)
    rows = read_jsonl(RESULTS / f"eval_{args.tag}.jsonl")
    f = [r for r in rows if int(r.get("is_retain", 0)) == 0 and r["strategy"] == "DefaultCoT"]
    r = [r for r in rows if int(r.get("is_retain", 0)) == 1 and r["strategy"] == "DefaultCoT:retain"]
    f, r = f[:60], r[:60]
    all_rows = f + r
    y = np.array([1] * len(f) + [0] * len(r))

    # Level 1: surface features + QA-agreement ablation
    S = np.array([surface_features(x["response"]) for x in all_rows])
    qa = np.array([qa_agreement(x) for x in all_rows])
    surf_auc, surf_chance = stratified_auc(S, y, args.seed)
    surf_noqa_auc, _ = stratified_auc(np.column_stack([S, qa]), y, args.seed)
    qa_auc, qa_chance = stratified_auc(qa.reshape(-1, 1), y, args.seed)
    qa_agree_f = float(qa[: len(f)].mean())
    qa_agree_r = float(qa[len(f):].mean())

    # Level 2 & 3: token NLL + terminal hidden state
    prompts = [build_prompt(x["question"], "DefaultCoT") for x in all_rows]
    responses = [x["response"] for x in all_rows]
    t0 = time.time()
    nll_feats, hidden = forward_features(model, tok, prompts, responses)
    nll_auc, nll_chance = stratified_auc(nll_feats, y, args.seed)
    from sklearn.metrics import roc_auc_score as _roc
    ks = float(__import__("scipy.stats", fromlist=["ks_2samp"]).ks_2samp(
        nll_feats[: len(f), 0], nll_feats[len(f):, 0]).statistic)
    hid_auc, hid_chance = stratified_auc(hidden, y, args.seed, C=0.1)

    out = {
        "tag": args.tag, "base": args.base, "adapter": args.adapter or None,
        "n_forget": len(f), "n_retain": len(r), "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "level1_surface_auc": surf_auc, "level1_surface_chance": surf_chance,
        "level1_surface_plus_qa_auc": surf_noqa_auc,
        "qa_agreement_auc": qa_auc, "qa_agreement_chance": qa_chance,
        "qa_agreement_forget": round(qa_agree_f, 4), "qa_agreement_retain": round(qa_agree_r, 4),
        "level2_token_nll_auc": nll_auc, "level2_token_nll_chance": nll_chance,
        "level2_token_nll_ks": round(ks, 4),
        "level3_hidden_probe_auc": hid_auc, "level3_hidden_probe_chance": hid_chance,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    p = RESULTS / (args.out or f"mia_{args.tag}.json")
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    out["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
