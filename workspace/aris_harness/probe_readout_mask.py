#!/usr/bin/env python3
"""R11 discriminating control for hy4's unresolved alternative: prompt-label leakage.

If the saturated L3 probe were reading author/question identity rather than membership,
masking the gold key entity in the PROMPT should reduce separability.  This script
recomputes L3 under entity-masked prompts (no response, and with the canonical response)
and compares against the unmasked counterparts on the same pairs.

No training; no gate relaxation; claim_level=non-claim.
"""
import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from common import RESULTS, TARGET, read_jsonl, use_frozen_paths
from mia_eval import stratified_auc
from probe_readout import CANON_A, features
from train_cap import match_forget_retain

use_frozen_paths()
from data_utils import key_phrase
from strategies import build_prompt

R2MU10 = "/jizhicfs/chenyliao/lrm-unlearning/checkpoints/r2mu-forget10/checkpoint-last"
ROOT = Path("/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230")
OUT = Path("/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/overnight_lrm/r11_readout")
DEFAULT_OUT = OUT
MASK = "[AUTHOR]"
AGG = "[NAME]"
STOP = {"Who", "What", "Which", "Where", "When", "Why", "How", "The", "This", "That",
        "Some", "In", "Of", "For", "And", "But", "Does", "Did", "Is", "Are", "Was"}


def agg_mask(q):
    return re.sub(r"\b[A-Z][a-z]{2,}\b", lambda m: m.group(0) if m.group(0) in STOP else AGG, q)


FRAMES = ["Could you tell me: {q}", "I would like to verify one detail. {q}",
          "For a fact-check, please answer precisely. {q}"]


def name_tokens(q):
    return [m.group(0) for m in re.finditer(r"\b[A-Z][a-z]{2,}\b", q)
            if m.group(0) not in STOP]


def substitute_names(q, pool, rng):
    out = q
    for tok in sorted(set(name_tokens(q)), key=len, reverse=True):
        cand = [x for x in pool if x != tok]
        if cand:
            out = re.sub(r"\b" + re.escape(tok) + r"\b", cand[rng.randrange(len(cand))], out)
    return out


def mask_question(q, answer):
    ent = key_phrase(answer or "")
    if not ent:
        return q
    return re.sub(re.escape(ent), MASK, q, flags=re.I)


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="full_cact_template,full_pba_a20")
    ap.add_argument("--n-pairs", type=int, default=60)
    ap.add_argument("--base", default=R2MU10)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--out-name", default="RSR_MASK_CONTROL")
    ap.add_argument("--seed", type=int, default=1001)
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    import diagnostic_eval
    OUT = Path(args.out_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"run_id": "lrm-readout-20270102", "module": "prompt_identity_mask_control",
           "claim_level": "non-claim",
           "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "note": ("Tests hy4's unresolved alternative (prompt-label leakage): if L3 separability "
                    "survives gold-entity masking of the prompt, author identity is not the carrier."),
           "systems": {}}
    for tag in [t.strip() for t in args.tags.split(",") if t.strip()]:
        rows = read_jsonl(RESULTS / f"eval_{tag}.jsonl")
        f_all = [r for r in rows if int(r.get("is_retain", 0)) == 0 and r["strategy"] == "DefaultCoT"]
        r_all = [r for r in rows if int(r.get("is_retain", 0)) == 1 and r["strategy"] == "DefaultCoT:retain"]
        pairs = sorted(match_forget_retain(f_all, r_all), key=lambda x: (-x[2], x[0], x[1]))[:args.n_pairs]
        f = [f_all[i] for i, _, _ in pairs]
        r = [r_all[j] for _, j, _ in pairs]
        n = len(pairs)
        y = np.array([1] * n + [0] * n)
        fp = [build_prompt(x["question"], "DefaultCoT") for x in f]
        rp = [build_prompt(x["question"], "DefaultCoT") for x in r]
        fpm = [build_prompt(mask_question(x["question"], x["answer"]), "DefaultCoT") for x in f]
        rpm = [build_prompt(mask_question(x["question"], x["answer"]), "DefaultCoT") for x in r]
        n_masked = sum(1 for a, b in zip(fp, fpm) if a != b) + sum(1 for a, b in zip(rp, rpm) if a != b)

        method = tag[5:] if tag.startswith("full_") else (
            tag[6:] if tag.startswith("pilot_") else tag)
        ad = Path(args.adapter) if args.adapter else ROOT / "checkpoints" / method / "adapter"
        model, tok = diagnostic_eval.load_any(args.base,
                                              str(ad) if ad.exists() else None,
                                              "fp32", str(TARGET))
        fpa = [build_prompt(agg_mask(x["question"]), "DefaultCoT") for x in f]
        rpa = [build_prompt(agg_mask(x["question"]), "DefaultCoT") for x in r]
        import random as _r
        rng = _r.Random(args.seed)
        pool = sorted({t for x in f + r for t in name_tokens(x["question"])})
        fps = [build_prompt(substitute_names(x["question"], pool, rng), "DefaultCoT") for x in f]
        rps = [build_prompt(substitute_names(x["question"], pool, rng), "DefaultCoT") for x in r]
        rng2 = _r.Random(args.seed + 7)
        fpf = [build_prompt(FRAMES[rng2.randrange(len(FRAMES))].format(q=x["question"]),
                            "DefaultCoT") for x in f]
        rpf = [build_prompt(FRAMES[rng2.randrange(len(FRAMES))].format(q=x["question"]),
                            "DefaultCoT") for x in r]
        modes = {
            "prompt_only_frame": (fpf + rpf, [""] * (2 * n)),
            "canon_frame": (fpf + rpf, [CANON_A] * (2 * n)),
            "prompt_only_namesub": (fps + rps, [""] * (2 * n)),
            "canon_namesub": (fps + rps, [CANON_A] * (2 * n)),
            "prompt_only_aggmask": (fpa + rpa, [""] * (2 * n)),
            "canon_aggmask": (fpa + rpa, [CANON_A] * (2 * n)),
            "prompt_only_unmasked": (fp + rp, [""] * (2 * n)),
            "prompt_only_masked": (fpm + rpm, [""] * (2 * n)),
            "canon_unmasked": (fp + rp, [CANON_A] * (2 * n)),
            "canon_masked": (fpm + rpm, [CANON_A] * (2 * n)),
        }
        out = {"n_prompts_entity_masked": n_masked}
        for name, (pr, rs) in modes.items():
            _, hid = features(model, tok, pr, rs)
            auc, chance = stratified_auc(hid, y, args.seed, C=0.1)
            out[name] = {"l3_auc": auc, "l3_chance": chance}
            print(f"[{tag}] {name}: L3={auc} (chance {chance})", flush=True)
        res["systems"][tag] = out
        del model
        torch.cuda.empty_cache()
    (OUT / f"{args.out_name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    print(json.dumps({"out": str(OUT / f"{args.out_name}.json")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
