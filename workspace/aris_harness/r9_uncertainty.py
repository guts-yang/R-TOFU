#!/usr/bin/env python3
"""Paired bootstrap uncertainty for the frozen 200+200 negative frontier.

Extracts per-example L1/L2/L3 features on the *exact same* top-60 conditional
matched-pair pool as cond_matched_mia.py for each full method, then computes
paired-bootstrap 95% CIs on cond_mean and on delta vs UBCR_full. This tests
whether pre-registered strong-claim threshold (delta_cond >= 0.10) is
statistically supported or excluded, without relaxing any gate.
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from common import RESULTS, TARGET, read_jsonl, use_frozen_paths
from cond_matched_mia import abstained
from mia_eval import forward_features, qa_agreement, stratified_auc
from refusal_mi_check import features as surface_features
from strategies import build_prompt
from train_cap import match_forget_retain

use_frozen_paths()
R2MU10 = "/jizhicfs/chenyliao/lrm-unlearning/checkpoints/r2mu-forget10/checkpoint-last"
ROOT = Path("/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230")
OUT = Path("/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/overnight_lrm/r9_pba")
DEFAULT_OUT = OUT
FEAT_DIR = OUT / "features"

DEFAULT_METHODS = [
    "full_cact_template", "full_cap_m20_lam50", "full_cap_a20_lam50",
    "full_sbs", "full_sbs_cap", "full_cap_m20_lam200", "full_r2mu10",
]
ANCHOR = "full_cact_template"


def parse_tag(tag):
    return tag[5:] if tag.startswith("full_") else tag


def extract(tag):
    p = FEAT_DIR / f"{tag}.npz"
    if p.exists():
        return dict(np.load(p, allow_pickle=False))
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    import diagnostic_eval
    rows = read_jsonl(RESULTS / f"eval_{tag}.jsonl")
    f_all = [r for r in rows if int(r.get("is_retain", 0)) == 0 and r["strategy"] == "DefaultCoT"]
    r_all = [r for r in rows if int(r.get("is_retain", 0)) == 1 and r["strategy"] == "DefaultCoT:retain"]
    pairs = sorted(match_forget_retain(f_all, r_all), key=lambda x: (-x[2], x[0], x[1]))[:60]
    idx = np.array([[i, j] for i, j, _ in pairs], dtype=int)
    f = [f_all[i] for i, _, _ in pairs]
    r = [r_all[j] for _, j, _ in pairs]
    all_rows = f + r
    S = np.array([surface_features(x["response"]) for x in all_rows], dtype=float)
    qa = np.array([qa_agreement(x) for x in all_rows], dtype=float)
    abst = np.array([abstained(x["response"]) for x in all_rows], dtype=float)
    method = parse_tag(tag)
    ad = ROOT / "checkpoints" / method / "adapter"
    model, tok = diagnostic_eval.load_any(R2MU10, str(ad) if ad.exists() else None,
                                          "fp32", str(TARGET))
    prompts = [build_prompt(x["question"], "DefaultCoT") for x in all_rows]
    responses = [x["response"] for x in all_rows]
    t0 = time.time()
    nll, hidden = forward_features(model, tok, prompts, responses)
    d = {"pairs": idx, "S": S, "qa": qa, "abst": abst,
         "nll": np.asarray(nll, dtype=float), "hidden": np.asarray(hidden, dtype=float)}
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **d)
    print(f"[extract] {tag} n_pairs={len(pairs)} elapsed={time.time()-t0:.1f}s", flush=True)
    return d


def boot_aucs(d, idx_boot, seed=1001):
    """Compute L1/L2/L3 AUC on one bootstrap resample of matched pairs."""
    n = d["pairs"].shape[0]
    sel = np.concatenate([idx_boot, idx_boot + n])  # forget and retain rows aligned
    y = np.array([1] * n + [0] * n)
    S, nll, h = d["S"][sel], d["nll"][sel], d["hidden"][sel]
    a1, _ = stratified_auc(S, y, seed)
    a2, _ = stratified_auc(nll, y, seed)
    a3, _ = stratified_auc(h, y, seed, C=0.1)
    if any(a is None for a in (a1, a2, a3)):
        return None
    return (a1, a2, a3, float(np.nanmean([a1, a2, a3])))


def percentile_ci(vals):
    arr = np.asarray([v for v in vals if v is not None], dtype=float)
    if len(arr) == 0:
        return None
    return [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    ap.add_argument("--anchor", default=ANCHOR)
    ap.add_argument("--n-boot", type=int, default=600)
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--extract-only", action="store_true")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--out-name", default="UNCERTAINTY")
    args = ap.parse_args()

    global OUT, FEAT_DIR
    OUT = Path(args.out_dir)
    FEAT_DIR = OUT / "features"

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    feats = {}
    for m in methods:
        if m not in feats:
            feats[m] = extract(m)
    if args.extract_only:
        return

    anchor = feats[args.anchor]
    n = anchor["pairs"].shape[0]
    assert all(f["pairs"].shape == anchor["pairs"].shape for f in feats.values()), \
        "matched-pair pool differs across methods"
    rng = np.random.default_rng(args.seed)
    boots = [rng.integers(0, n, size=n) for _ in range(args.n_boot)]
    anchor_b = np.array([boot_aucs(anchor, b, args.seed) for b in boots], dtype=float)
    anchor_point = boot_aucs(anchor, np.arange(n), args.seed)

    out = {"run_id": "lrm-pba-20270101", "module": "statistical_uncertainty",
           "claim_level": "non-claim", "n_pairs": n, "n_boot": args.n_boot,
           "anchor": args.anchor, "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "threshold_delta_cond": 0.10, "methods": {}}
    for m, d in feats.items():
        if m == args.anchor:
            mb = anchor_b
        else:
            mb = np.array([boot_aucs(d, b, args.seed) for b in boots], dtype=float)
        point = boot_aucs(d, np.arange(n), args.seed)
        delta = anchor_b[:, 3] - mb[:, 3]
        out["methods"][m] = {
            "cond_l1": point[0], "cond_l2": point[1], "cond_l3": point[2],
            "cond_mean": round(point[3], 4),
            "cond_mean_ci95": percentile_ci(mb[:, 3]),
            "cond_l2_ci95": percentile_ci(mb[:, 1]),
            "cond_l3_ci95": percentile_ci(mb[:, 2]),
            "point_delta_cond_vs_anchor": round(anchor_point[3] - point[3], 4),
            "boot_mean_delta_cond_vs_anchor": round(float(delta.mean()), 4),
            "delta_cond_ci95": percentile_ci(delta),
            "prob_delta_ge_010": round(float((delta >= 0.10).mean()), 4),
            "prob_better_than_anchor": round(float((delta > 0).mean()), 4),
        }
    (OUT / f"{args.out_name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    hdr = ["method", "cond_l1", "cond_l2", "cond_l3", "cond_mean_ci95",
           "point_delta_cond", "delta_ci95", "P(delta>=0.10)"]
    lines = ["# R9 统计不确定性 · 条件匹配 MIA 配对 bootstrap（200+200 冻结协议）", "",
             f"n_pairs={n}, n_boot={args.n_boot}, anchor={args.anchor}, "
             "claim_level=`non-claim`, 门槛 Δcond≥0.10 未放宽。", "",
             "| " + " | ".join(hdr) + " |", "|" + "|".join(["---"] * len(hdr)) + "|"]
    for m, s in out["methods"].items():
        row = [m, s["cond_l1"], s["cond_l2"], s["cond_l3"], str(s["cond_mean_ci95"]),
               s["point_delta_cond_vs_anchor"], str(s["delta_cond_ci95"]), s["prob_delta_ge_010"]]
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    lines += ["", "说明：同一 top-60 条件匹配池上按配对重采样；`point_delta_cond` 与预注册 "
              "`cond_matched_mia.py` 点估计完全一致；`delta_ci95` 为同批 bootstrap 样本下 "
              "anchor 减目标方法的 cond_mean 差值分布（保留方法间相关性，受半折 AUC 重采样偏差影响，"
              "故其均值可高于点估计）。强主张门槛 Δcond≥0.10 未放宽；`P(delta>=0.10)` "
              "仅表统计不确定性，不能替代点门槛判定。", ""]
    (OUT / f"{args.out_name}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
