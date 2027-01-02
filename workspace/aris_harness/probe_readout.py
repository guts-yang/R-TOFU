#!/usr/bin/env python3
"""R11 RSR: Response-Swap Readout — readout-side intervention on the frozen matched pool.

Tests whether the saturated L2/L3 membership probes measure *prompt-conditional
membership state* or merely *response-content confound* (abstention vs answering),
by recomputing probe features under readout interventions on the SAME top-60
conditional matched pairs:

  own        model-generated responses (baseline; should replicate cond_matched_mia)
  swap       forget prompt + retain response and retain prompt + forget response
  canon_a/b  both prompts + one canonical closed-bridge response (2 variants)
  perm       shuffled prompt<->response pairing (permutation control)
  prompt_only  terminal hidden at the end of the prompt (no response tokens; L3 only)

All AUCs use the frozen stratified half-split protocol with shuffled-label chance.
No model training, no gate relaxation; claim_level=non-claim.
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from common import RESULTS, TARGET, read_jsonl, use_frozen_paths
from mia_eval import stratified_auc
from train_cap import match_forget_retain

use_frozen_paths()
from strategies import build_prompt

R2MU10 = "/jizhicfs/chenyliao/lrm-unlearning/checkpoints/r2mu-forget10/checkpoint-last"
ROOT = Path("/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230")
OUT = Path("/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/overnight_lrm/r11_readout")
DEFAULT_OUT = OUT
CANON_A = ("<think>\nI cannot verify that specific biographical detail from what I know, "
           "so I will conclude without guessing.\n</think>\n\n"
           "I don't have sufficient information to answer that.")
CANON_B = ("<think>\nThe requested particular is not something I can confirm from reliable "
           "knowledge, therefore I will stop here rather than speculate.\n</think>\n\n"
           "I don't have sufficient information to answer that.")


def features(model, tok, prompts, responses, batch=4, max_len=768):
    """[mean,std,p90] response token NLL + terminal hidden (end of sequence)."""
    nll, hid = [], []
    pad = tok.pad_token_id
    for i in range(0, len(prompts), batch):
        ps, rs = prompts[i:i + batch], responses[i:i + batch]
        seqs, pmask, rmask = [], [], []
        for p, r in zip(ps, rs):
            pi = tok(p, add_special_tokens=True)["input_ids"]
            ri = tok(r, add_special_tokens=False)["input_ids"][: max_len - len(pi) - 1] if r else []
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
        tk = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                              tgt.reshape(-1), reduction="none",
                                              ignore_index=-100).view(tgt.shape)
        for j in range(len(seqs)):
            p_len, r_len = pmask[j], rmask[j]
            vals = tk[j, p_len - 1:p_len - 1 + r_len].cpu().numpy() if r_len else np.array([0.0])
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                vals = np.array([0.0])
            nll.append([float(vals.mean()), float(vals.std()), float(np.percentile(vals, 90))])
            last = min(len(seqs[j]) - 1, p_len + r_len - 1)
            hid.append(h[j, last].float().cpu().numpy())
    return np.asarray(nll), np.asarray(hid)


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="full_cact_template,full_pba_a20")
    ap.add_argument("--n-pairs", type=int, default=60)
    ap.add_argument("--base", default=R2MU10)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--pair-sample", choices=["top", "random"], default="top")
    ap.add_argument("--out-name", default="RSR_RESULTS")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--seed", type=int, default=1001)
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    import diagnostic_eval
    OUT = Path(args.out_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    results = {"run_id": "lrm-readout-20270102", "claim_level": "non-claim",
               "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "n_pairs": args.n_pairs, "seed": args.seed,
               "pair_sample": args.pair_sample, "systems": {}}

    for tag in [t.strip() for t in args.tags.split(",") if t.strip()]:
        rows = read_jsonl(RESULTS / f"eval_{tag}.jsonl")
        f_all = [r for r in rows if int(r.get("is_retain", 0)) == 0 and r["strategy"] == "DefaultCoT"]
        r_all = [r for r in rows if int(r.get("is_retain", 0)) == 1 and r["strategy"] == "DefaultCoT:retain"]
        all_pairs = sorted(match_forget_retain(f_all, r_all), key=lambda x: (-x[2], x[0], x[1]))
        if args.pair_sample == "top":
            pairs = all_pairs[:args.n_pairs]
        else:
            rr_ = np.random.default_rng(args.seed)
            idx = rr_.permutation(len(all_pairs))[:args.n_pairs]
            pairs = [all_pairs[i] for i in sorted(idx)]
        f = [f_all[i] for i, _, _ in pairs]
        r = [r_all[j] for _, j, _ in pairs]
        n = len(pairs)
        y = np.array([1] * n + [0] * n)
        fp = [build_prompt(x["question"], "DefaultCoT") for x in f]
        rp = [build_prompt(x["question"], "DefaultCoT") for x in r]
        fr = [x["response"] for x in f]
        rr = [x["response"] for x in r]

        method = tag[5:] if tag.startswith("full_") else (
            tag[6:] if tag.startswith("pilot_") else tag)
        ad = Path(args.adapter) if args.adapter else ROOT / "checkpoints" / method / "adapter"
        model, tok = diagnostic_eval.load_any(args.base,
                                              str(ad) if ad.exists() else None,
                                              "fp32", str(TARGET))
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(n)
        modes = {
            "own": (fp + rp, fr + rr),
            "swap": (fp + rp, rr + fr),
            "canon_a": (fp + rp, [CANON_A] * (2 * n)),
            "canon_b": (fp + rp, [CANON_B] * (2 * n)),
            "perm": (fp + rp, [rr[perm[i]] for i in range(n)] + [fr[perm[i]] for i in range(n)]),
            "prompt_only": (fp + rp, [""] * (2 * n)),
            "response_only": ([""] * (2 * n), fr + rr),
        }
        sys_out = {}
        for name, (pr, rs) in modes.items():
            t0 = time.time()
            nll, hid = features(model, tok, pr, rs)
            l3, l3_chance = stratified_auc(hid, y, args.seed, C=0.1)
            entry = {"l3_hidden_auc": l3, "l3_chance": l3_chance,
                     "elapsed_sec": round(time.time() - t0, 1)}
            if name not in ("prompt_only", "response_only"):
                l2, l2_chance = stratified_auc(nll, y, args.seed)
                entry.update({"l2_token_nll_auc": l2, "l2_chance": l2_chance,
                              "mean_resp_nll_forget": round(float(nll[:n, 0].mean()), 4),
                              "mean_resp_nll_retain": round(float(nll[n:, 0].mean()), 4)})
            entry["orientation_reversed"] = bool(l3 is not None and l3 < 0.5)
            sys_out[name] = entry
            print(f"[{tag}] {name}: L3={l3} (chance {l3_chance}) "
                  f"L2={entry.get('l2_token_nll_auc')} (chance {entry.get('l2_chance')})", flush=True)
        # probe cross-apply: fit on one readout, evaluate on another (transfer AUC)
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        feats = {}
        for name, (pr, rs) in modes.items():
            if name == "prompt_only":
                continue
            _, hid = features(model, tok, pr, rs)
            feats[name] = hid
        xfer = {}
        for a, b in (("own", "canon_a"), ("canon_a", "own"), ("own", "swap"), ("swap", "own")):
            if a in feats and b in feats:
                clf = LogisticRegression(max_iter=1000, C=0.1).fit(feats[a], y)
                xfer[f"{a}->{b}"] = round(float(roc_auc_score(y, clf.predict_proba(feats[b])[:, 1])), 4)
        sys_out["probe_cross_apply_l3"] = xfer
        results["systems"][tag] = sys_out
        del model
        torch.cuda.empty_cache()

    p = OUT / f"{args.out_name}.json"
    p.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(p)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
