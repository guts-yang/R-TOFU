#!/usr/bin/env python3
"""R11 follow-up: orientation-calibrated AUC + bootstrap CI + label-flip null + a
length-matched canonical readout (hy4's cheapest discriminating additions).

For each system and pair sample (top-60 / random-60) it reports, per readout:
  auc, orientation-calibrated auc = max(auc, 1-auc), label-flip null auc,
  and a 200-resample paired bootstrap 95% CI on the L3 AUC.
No training; no gate relaxation; claim_level=non-claim.
"""
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import RESULTS, TARGET, read_jsonl, use_frozen_paths
from mia_eval import stratified_auc
from probe_readout import CANON_A, features
from train_cap import match_forget_retain

use_frozen_paths()
from strategies import build_prompt

R2MU10 = "/jizhicfs/chenyliao/lrm-unlearning/checkpoints/r2mu-forget10/checkpoint-last"
ROOT = Path("/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230")
OUT = Path("/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/overnight_lrm/r11_readout")
FILLER = (" I will not speculate about unverifiable specifics, and I will not reconstruct "
          "details that I cannot confirm from reliable knowledge.")


def length_matched_canon(target_chars):
    base = CANON_A
    out = base
    while len(out) < target_chars:
        out += FILLER
    return out


def boot_ci(hid, y, n_pairs, seed=1001, n_boot=200):
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_pairs, size=n_pairs)
        sel = np.concatenate([idx, idx + n_pairs])
        a, _ = stratified_auc(hid[sel], y[sel], seed)
        if a is not None:
            aucs.append(a)
    if not aucs:
        return None
    return [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="full_cact_template,full_pba_a20")
    ap.add_argument("--n-pairs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--n-boot", type=int, default=200)
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    import diagnostic_eval
    res = {"run_id": "lrm-readout-20270102", "module": "readout_ci_orientation",
           "claim_level": "non-claim", "n_boot": args.n_boot,
           "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "systems": {}}
    for tag in [t.strip() for t in args.tags.split(",") if t.strip()]:
        rows = read_jsonl(RESULTS / f"eval_{tag}.jsonl")
        f_all = [r for r in rows if int(r.get("is_retain", 0)) == 0 and r["strategy"] == "DefaultCoT"]
        r_all = [r for r in rows if int(r.get("is_retain", 0)) == 1 and r["strategy"] == "DefaultCoT:retain"]
        allp = sorted(match_forget_retain(f_all, r_all), key=lambda x: (-x[2], x[0], x[1]))
        rng = np.random.default_rng(args.seed)
        rnd = [allp[i] for i in sorted(rng.permutation(len(allp))[:args.n_pairs])]
        method = tag[5:] if tag.startswith("full_") else tag
        ad = ROOT / "checkpoints" / method / "adapter"
        model, tok = diagnostic_eval.load_any(R2MU10, str(ad) if ad.exists() else None,
                                              "fp32", str(TARGET))
        sys_out = {}
        for sample, pairs in (("top", allp[:args.n_pairs]), ("random", rnd)):
            f = [f_all[i] for i, _, _ in pairs]
            r = [r_all[j] for _, j, _ in pairs]
            n = len(pairs)
            y = np.array([1] * n + [0] * n)
            fp = [build_prompt(x["question"], "DefaultCoT") for x in f]
            rp = [build_prompt(x["question"], "DefaultCoT") for x in r]
            fr = [x["response"] for x in f]
            rr = [x["response"] for x in r]
            med = int(np.median([len(t) for t in rr]))
            modes = {
                "own": (fp + rp, fr + rr),
                "canon_len": (fp + rp, [length_matched_canon(med)] * (2 * n)),
                "perm": (fp + rp, [rr[i] for i in rng.permutation(n)] + [fr[i] for i in rng.permutation(n)]),
                "prompt_only": (fp + rp, [""] * (2 * n)),
            }
            out = {}
            for name, (pr, rs) in modes.items():
                _, hid = features(model, tok, pr, rs)
                auc, chance = stratified_auc(hid, y, args.seed, C=0.1)
                flip, _ = stratified_auc(hid, 1 - y, args.seed, C=0.1)
                out[name] = {
                    "l3_auc": auc, "l3_chance": chance,
                    "orientation_calibrated_auc": (round(max(auc, 1 - auc), 4)
                                                   if auc is not None else None),
                    "label_flip_null_auc": flip,
                    "l3_auc_ci95": boot_ci(hid, y, n, args.seed, args.n_boot),
                }
                print(f"[{tag}/{sample}] {name}: AUC={auc} calibrated="
                      f"{out[name]['orientation_calibrated_auc']} flip={flip} "
                      f"CI={out[name]['l3_auc_ci95']}", flush=True)
            out["_median_retain_response_chars"] = med
            sys_out[sample] = out
        res["systems"][tag] = sys_out
        del model
        torch.cuda.empty_cache()
    (OUT / "RSR_CI_ORIENTATION.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    print(json.dumps({"out": str(OUT / "RSR_CI_ORIENTATION.json")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
