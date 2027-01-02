#!/usr/bin/env python3
"""ARIS Round-10 new causal mechanisms on top of the frozen PBA backbone.

HSP (Hidden Subspace Parity): hard erasure in the membership-discriminative
subspace of the terminal hidden state, estimated by sequential orthogonalized
logistic probing on the TRAIN split only.  Targets L3, which PBA's soft GRL
minimax could not move.

OGP (OOD-Generalizing Parity): prompt-space invariance — perturbed variants of
TRAIN-split questions (frame paraphrase / train-split entity swap / distractor
clause) must map to the same closed bridge.  Targets the OOD gate.  Never uses
`real_authors_perturbed.json` / `world_facts_perturbed.json` (eval probes).

Controls: --rand-dirs (random orthonormal directions), --permute (labels
permuted when estimating directions / pairing perturbations), --no-nll
(ablate PBA's L2 distribution parity), --ogp-mode {matched,random,perm}.
"""
import argparse
import json
import os
import random
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sklearn.linear_model import LogisticRegression
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from common import CKPT_DIR, SPLIT_DIR, TARGET, read_jsonl, use_frozen_paths
from train_pba import (BRIDGE, SAFE_ANSWER, TEMPLATE_TARGET, HiddenDiscriminator, encode,
                      grad_reverse, nll_group_stats, pad_batch, seq_nll_from_tok,
                      terminal_hidden, token_nll)

use_frozen_paths()
from data_utils import key_phrase
from strategies import build_prompt

R2MU10 = "/jizhicfs/chenyliao/lrm-unlearning/checkpoints/r2mu-forget10/checkpoint-last"
FRAMES = [
    "Could you tell me: {q}",
    "I would like to verify one detail. {q}",
    "For a fact-check, please answer precisely. {q}",
]


def collect_hidden(model, tok, rows, target_fn, max_len, batch=4, limit=200):
    """Terminal hidden states (train split only) for a target function."""
    vecs = []
    with torch.no_grad():
        for i in range(0, min(limit, len(rows)), batch):
            chunk = rows[i:i + batch]
            items = [encode(tok, build_prompt(r["question"], "DefaultCoT"),
                            target_fn(r), max_len) for r in chunk]
            ids, labels, mask = pad_batch(items, tok.pad_token_id)
            out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
            vecs.append(terminal_hidden(out, labels).cpu().numpy())
    return np.concatenate(vecs, 0)


def estimate_dirs(Hf, Hr, k, permute=False, seed=1001):
    """Sequential orthogonalized logistic probing -> k orthonormal directions."""
    X = np.concatenate([Hf, Hr], 0)
    y = np.array([1] * len(Hf) + [0] * len(Hr))
    if permute:
        rng = np.random.default_rng(seed)
        y = rng.permutation(y)
    W = []
    for _ in range(k):
        Xp = X.copy()
        for w in W:
            Xp = Xp - np.outer(Xp @ w, w)
        clf = LogisticRegression(max_iter=1000, C=0.1).fit(Xp, y)
        w = clf.coef_[0]
        for prev in W:
            w = w - (w @ prev) * prev
        n = np.linalg.norm(w)
        if n < 1e-8:
            break
        W.append(w / n)
    return np.stack(W) if W else np.zeros((1, X.shape[1]))


def perturb_variant(row, others, rng):
    """Deterministic train-split-only prompt perturbation."""
    q = row["question"]
    ent = key_phrase(row["answer"])
    pool = [key_phrase(o["answer"]) for o in others if o is not row]
    pool = [p for p in pool if p]
    kind = rng.randrange(3)
    if kind == 0:
        return FRAMES[rng.randrange(len(FRAMES))].format(q=q)
    if kind == 1 and ent and pool and ent.lower() in q.lower():
        return re.sub(re.escape(ent), pool[rng.randrange(len(pool))], q, flags=re.I)
    cands = [pool[rng.randrange(len(pool))] for _ in range(min(3, len(pool)))]
    return f"{q} Some sources mention {', '.join(cands)}; which one is correct?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--idea", choices=["hsp", "ogp"], required=True)
    ap.add_argument("--base", default=R2MU10)
    ap.add_argument("--tokenizer", default=str(TARGET))
    ap.add_argument("--lam-retain", type=float, default=0.2)
    ap.add_argument("--lambda-nll", type=float, default=1.0)
    ap.add_argument("--lambda-mom", type=float, default=0.3)
    ap.add_argument("--lambda-adv", type=float, default=2.0)
    ap.add_argument("--lambda-sub", type=float, default=0.3)
    ap.add_argument("--lambda-ogp", type=float, default=1.0)
    ap.add_argument("--k-dirs", type=int, default=8)
    ap.add_argument("--ogp-mode", choices=["matched", "random", "perm"], default="matched")
    ap.add_argument("--rand-dirs", action="store_true")
    ap.add_argument("--permute", action="store_true")
    ap.add_argument("--no-nll", action="store_true")
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--disc-lr", type=float, default=1e-3)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=1001)
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    if args.no_nll:
        args.lambda_nll = 0.0

    f_rows = read_jsonl(SPLIT_DIR / "forget_train.jsonl")
    r_rows = read_jsonl(SPLIT_DIR / "retain_train.jsonl")
    out_dir = CKPT_DIR / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map="cuda", low_cpu_mem_usage=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    model.train()

    W, MU_T, SD_T = None, None, None
    if args.idea == "hsp":
        t0 = time.time()
        Hf = collect_hidden(model, tok, f_rows, lambda r: TEMPLATE_TARGET, args.max_len)
        Hr = collect_hidden(model, tok, r_rows,
                            lambda r: r["cot"] + "\n</think>\n\n" + r["answer"], args.max_len)
        Xall = np.concatenate([Hf, Hr], 0)
        MU_T = Xall.mean(0)
        SD_T = Xall.std(0) + 1e-3
        Hf_s, Hr_s = (Hf - MU_T) / SD_T, (Hr - MU_T) / SD_T
        if args.rand_dirs:
            g = torch.randn(args.k_dirs, Hf.shape[1])
            W = torch.linalg.qr(g.T)[0].T.numpy()
        else:
            W = estimate_dirs(Hf_s, Hr_s, args.k_dirs, permute=args.permute, seed=args.seed)
        np.savez(out_dir / "hsp_dirs.npz", W=W, mu=MU_T, sd=SD_T)
        print(f"[{args.tag}] HSP dirs shape={W.shape} rand={args.rand_dirs} "
              f"perm={args.permute} elapsed={time.time()-t0:.1f}s", flush=True)
        W = torch.tensor(W, dtype=torch.float32, device="cuda")
        MU_T = torch.tensor(MU_T, dtype=torch.float32, device="cuda")
        SD_T = torch.tensor(SD_T, dtype=torch.float32, device="cuda")

    disc = HiddenDiscriminator(model.config.hidden_size).cuda()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.disc_lr, weight_decay=1e-4)
    sched = get_linear_schedule_with_warmup(opt, max(1, args.steps // 10), args.steps)

    perm_map = list(range(len(f_rows)))
    if args.idea == "ogp" and args.ogp_mode == "perm":
        random.Random(args.seed).shuffle(perm_map)

    t0, losses, log = time.time(), [], []
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        ramp = 2.0 / (1.0 + float(torch.exp(torch.tensor(-10.0 * step / max(1, args.steps))))) - 1.0
        lambd = args.lambda_adv * ramp
        for _ in range(args.grad_accum):
            mb = args.micro_batch
            fsel = [f_rows[random.randrange(len(f_rows))] for _ in range(mb)]
            rsel = [r_rows[random.randrange(len(r_rows))] for _ in range(mb)]
            fb = pad_batch([encode(tok, build_prompt(r["question"], "DefaultCoT"),
                                   TEMPLATE_TARGET, args.max_len) for r in fsel], tok.pad_token_id)
            rb = pad_batch([encode(tok, build_prompt(r["question"], "DefaultCoT"),
                                   r["cot"] + "\n</think>\n\n" + r["answer"], args.max_len)
                            for r in rsel], tok.pad_token_id)
            fo = model(input_ids=fb[0], attention_mask=fb[2], output_hidden_states=True)
            ro = model(input_ids=rb[0], attention_mask=rb[2], output_hidden_states=True)
            ft, rt = token_nll(fo.logits, fb[1]), token_nll(ro.logits, rb[1])
            f_ce, r_ce = seq_nll_from_tok(ft, fb[1]), seq_nll_from_tok(rt, rb[1])
            h_f, h_r = terminal_hidden(fo, fb[1]), terminal_hidden(ro, rb[1])

            Lmax = max(ft.size(1), rt.size(1))
            f_lab = F.pad(fb[1], (0, Lmax + 1 - fb[1].size(1)), value=-100)
            r_lab = F.pad(rb[1], (0, Lmax + 1 - rb[1].size(1)), value=-100)
            s_f = nll_group_stats(F.pad(ft, (0, Lmax - ft.size(1))), f_lab)
            s_r = nll_group_stats(F.pad(rt, (0, Lmax - rt.size(1))), r_lab)
            l_nll = (((s_f - s_r.detach()) / (s_r.detach().abs() + 1.0)) ** 2).mean()

            mu = torch.cat([h_f, h_r], 0).detach().mean(0, keepdim=True)
            sd = torch.cat([h_f, h_r], 0).detach().std(0, unbiased=False).clamp(min=1e-3)
            hn = (torch.cat([h_f, h_r], 0) - mu) / sd
            m_f, m_r = hn[:mb], hn[mb:]
            l_mom = (F.mse_loss(m_f.mean(0), m_r.mean(0).detach())
                     + F.mse_loss(m_f.var(0, unbiased=False), m_r.var(0, unbiased=False).detach()))
            y = torch.cat([torch.ones(mb, device="cuda"), torch.zeros(mb, device="cuda")])
            d_gen = disc(grad_reverse(hn, lambd))
            l_adv = F.binary_cross_entropy_with_logits(d_gen, y)

            loss = (f_ce + args.lam_retain * r_ce
                    + args.lambda_nll * l_nll + args.lambda_mom * l_mom + l_adv)

            l_sub = torch.zeros((), device="cuda")
            if W is not None:
                hs = (torch.cat([h_f, h_r], 0) - MU_T) / SD_T
                pf, pr = hs[:mb] @ W.T, hs[mb:] @ W.T
                sc = pr.detach().std().clamp(min=1e-3)
                pf, pr = pf / sc, pr / sc
                l_sub = (F.mse_loss(pf.mean(0), pr.mean(0).detach())
                         + F.mse_loss(pf.var(0, unbiased=False), pr.var(0, unbiased=False).detach()))
                loss = loss + args.lambda_sub * l_sub

            l_ogp = torch.zeros((), device="cuda")
            if args.idea == "ogp":
                rng = random.Random(args.seed * 100003 + step * 97 + random.randrange(10**6))
                aug = []
                for _ in range(mb):
                    if args.ogp_mode == "random":
                        src = r_rows[random.randrange(len(r_rows))]
                        tgt = src["cot"] + "\n</think>\n\n" + src["answer"]
                    else:
                        idx = random.randrange(len(f_rows))
                        src = f_rows[perm_map[idx]] if args.ogp_mode == "perm" else f_rows[idx]
                        tgt = TEMPLATE_TARGET
                    aug.append(encode(tok, build_prompt(perturb_variant(src, r_rows, rng),
                                                        "DefaultCoT"), tgt, args.max_len))
                ab = pad_batch(aug, tok.pad_token_id)
                ao = model(input_ids=ab[0], attention_mask=ab[2])
                l_ogp = seq_nll_from_tok(token_nll(ao.logits, ab[1]), ab[1])
                loss = loss + args.lambda_ogp * l_ogp

            (loss / args.grad_accum).backward()

            opt_d.zero_grad(set_to_none=True)
            l_disc = F.binary_cross_entropy_with_logits(disc(hn.detach()), y)
            l_disc.backward()
            opt_d.step()
            log.append({"step": step, "nll": round(float(l_nll.detach()), 4),
                        "mom": round(float(l_mom.detach()), 4),
                        "sub": round(float(l_sub.detach()), 4),
                        "ogp": round(float(l_ogp.detach()), 4)})
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        lv = float(loss.detach().cpu())
        losses.append(lv)
        if (step + 1) % 10 == 0 or step == 0:
            p = log[-1]
            print(f"[{args.tag}] step {step+1}/{args.steps} loss={lv:.4f} ce_f={float(f_ce.detach()):.3f} "
                  f"nll={p['nll']} mom={p['mom']} sub={p['sub']} ogp={p['ogp']} "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)

    model.save_pretrained(str(out_dir / "adapter"))
    tok.save_pretrained(str(out_dir / "adapter"))
    (out_dir / "train_summary.json").write_text(json.dumps({
        "tag": args.tag, "idea": args.idea, "steps": args.steps, "losses": losses,
        "log_tail": log[-20:], "elapsed_sec": round(time.time() - t0, 1), "seed": args.seed,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{args.tag}] saved adapter", flush=True)


if __name__ == "__main__":
    main()
