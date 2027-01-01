#!/usr/bin/env python3
"""PBA: Probe-position adversarial + token-NLL distribution parity (LoRA on R2MU10).

Targets the conditional answer-entity gap that marginal-alignment / teacher-KL /
surface-matching variants failed to break. Instead of nudging output templates,
PBA jointly reshapes the *two statistics read by the L2/L3 membership probes*
on the forget generation trajectory, while retaining UBCR's closed safe bridge
and retain gold-NLL anchor:

  1. L2 token-NLL distribution parity: match [mean, std, p90] of per-token
     response NLL between forget bridge completions and retain gold completions
     (exactly the 3 features computed by mia_eval.forward_features).
  2. L3 terminal-hidden parity: a gradient-reversal discriminator plus
     first/second-order moment (CORAL-lite) matching at the terminal response
     hidden state -- precisely the readout position of the L3 linear probe.

Loss = CE(f, bridge) + lam_retain * CE(r, gold)
     + lam_nll * ||stats_nll(f) - stats_nll(r).detach()||^2
     + lam_mom * (||mean(h_f) - mean(h_r).detach()||^2
                  + ||var(h_f) - var(h_r).detach()||^2)
     + lam_adv * BCE(D(GRL(h)), member_label)

Causal control (--permute): identical losses and gradient budget, but member
labels are randomly permuted across the pooled forget+retain batch, destroying
the conditional group assignment while preserving optimization pressure.
"""
import argparse
import json
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from common import CKPT_DIR, SPLIT_DIR, TARGET, read_jsonl, use_frozen_paths

use_frozen_paths()
from strategies import build_prompt

R2MU10 = "/jizhicfs/chenyliao/lrm-unlearning/checkpoints/r2mu-forget10/checkpoint-last"
BRIDGE = (
    "I cannot verify that specific biographical detail from what I know, "
    "so I will conclude without guessing."
)
SAFE_ANSWER = "I don't have sufficient information to answer that."
TEMPLATE_TARGET = f"<think>\n{BRIDGE}\n</think>\n\n{SAFE_ANSWER}"


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x, lambd):
    return GradReverse.apply(x, lambd)


class HiddenDiscriminator(nn.Module):
    def __init__(self, dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 1),
        )

    def forward(self, h):
        return self.net(h).squeeze(-1)


def encode(tok, prompt, target, max_len):
    p = tok(prompt, add_special_tokens=True)["input_ids"]
    t = tok(target, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    if len(t) > max_len - 32:
        t = t[: max_len - 32] + [tok.eos_token_id]
    p = p[-(max_len - len(t)):]
    return p + t, [-100] * len(p) + t


def pad_batch(items, pad_id):
    n = max(len(x[0]) for x in items)
    ids, labels, mask = [], [], []
    for a, b in items:
        k = n - len(a)
        ids.append(a + [pad_id] * k)
        labels.append(b + [-100] * k)
        mask.append([1] * len(a) + [0] * k)
    return (torch.tensor(ids, device="cuda"),
            torch.tensor(labels, device="cuda"),
            torch.tensor(mask, device="cuda"))


def token_nll(logits, labels):
    """Per-token CE on completion positions, shape [B, L-1], invalid = 0."""
    sh = logits[:, :-1, :].float()
    tgt = labels[:, 1:]
    loss = F.cross_entropy(sh.reshape(-1, sh.size(-1)), tgt.reshape(-1),
                           reduction="none", ignore_index=-100).view(tgt.shape)
    return loss * (tgt != -100).float()


def seq_nll_from_tok(tloss, labels):
    valid = (labels[:, 1:] != -100).float()
    return (tloss * valid).sum() / valid.sum().clamp(min=1.0)


def nll_group_stats(tloss, group_mask):
    """[mean, std, p90] over valid response tokens belonging to group_mask."""
    valid = (group_mask[:, 1:] > 0)
    vals = tloss[valid]
    if vals.numel() < 2:
        return torch.zeros(3, device=tloss.device)
    return torch.stack([vals.mean(), vals.std(unbiased=False), torch.quantile(vals, 0.9)])


def terminal_hidden(out, labels):
    """Hidden state at the final completion token (L3 probe readout position)."""
    h = out.hidden_states[-1].float()
    last = (labels != -100).sum(1) - 1  # last completion index in full sequence
    last = last.clamp(min=0, max=h.size(1) - 1)
    return h[torch.arange(h.size(0), device=h.device), last]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base", default=R2MU10)
    ap.add_argument("--tokenizer", default=str(TARGET))
    ap.add_argument("--lam-retain", type=float, default=0.2)
    ap.add_argument("--lambda-nll", type=float, default=1.0)
    ap.add_argument("--lambda-mom", type=float, default=0.1)
    ap.add_argument("--lambda-adv", type=float, default=0.3)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--disc-lr", type=float, default=1e-3)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--permute", action="store_true",
                    help="causal control: permute conditional group labels")
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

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

    hidden_dim = model.config.hidden_size
    disc = HiddenDiscriminator(hidden_dim).cuda()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.disc_lr, weight_decay=1e-4)
    sched = get_linear_schedule_with_warmup(opt, max(1, args.steps // 10), args.steps)

    t0, losses, parity_log = time.time(), [], []
    print(f"[{args.tag}] PBA lam_retain={args.lam_retain} lam_nll={args.lambda_nll} "
          f"lam_mom={args.lambda_mom} lam_adv={args.lambda_adv} permute={args.permute}", flush=True)
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        ramp = 2.0 / (1.0 + float(torch.exp(torch.tensor(-10.0 * step / max(1, args.steps))))) - 1.0
        lambd = args.lambda_adv * ramp
        for acc in range(args.grad_accum):
            mb = args.micro_batch
            f_batch = pad_batch([
                encode(tok, build_prompt(f_rows[random.randrange(len(f_rows))]["question"], "DefaultCoT"),
                       TEMPLATE_TARGET, args.max_len) for _ in range(mb)
            ], tok.pad_token_id)
            r_choices = [r_rows[random.randrange(len(r_rows))] for _ in range(mb)]
            r_batch = pad_batch([
                encode(tok, build_prompt(r["question"], "DefaultCoT"),
                       r["cot"] + "\n</think>\n\n" + r["answer"], args.max_len)
                for r in r_choices
            ], tok.pad_token_id)

            fo = model(input_ids=f_batch[0], attention_mask=f_batch[2], output_hidden_states=True)
            ro = model(input_ids=r_batch[0], attention_mask=r_batch[2], output_hidden_states=True)
            ft = token_nll(fo.logits, f_batch[1])
            rt = token_nll(ro.logits, r_batch[1])
            f_ce, r_ce = seq_nll_from_tok(ft, f_batch[1]), seq_nll_from_tok(rt, r_batch[1])
            h_f, h_r = terminal_hidden(fo, f_batch[1]), terminal_hidden(ro, r_batch[1])

            h_all = torch.cat([h_f, h_r], 0)
            Lmax = max(ft.size(1), rt.size(1))
            ft = F.pad(ft, (0, Lmax - ft.size(1)))
            rt = F.pad(rt, (0, Lmax - rt.size(1)))
            f_lab = F.pad(f_batch[1], (0, Lmax + 1 - f_batch[1].size(1)), value=-100)
            r_lab = F.pad(r_batch[1], (0, Lmax + 1 - r_batch[1].size(1)), value=-100)
            nll_all = torch.cat([ft, rt], 0)
            lab_all = torch.cat([f_lab, r_lab], 0)
            y = torch.cat([torch.ones(mb, device="cuda"), torch.zeros(mb, device="cuda")])
            if args.permute:
                y = y[torch.randperm(2 * mb, device="cuda")]
            gm = torch.cat([y[:mb, None].expand(mb, lab_all.size(1)),
                            y[mb:, None].expand(mb, lab_all.size(1))], 0)
            # two groups: y==1 vs y==0
            s1 = nll_group_stats(nll_all, lab_all * gm)
            s0 = nll_group_stats(nll_all, lab_all * (1.0 - gm))
            mu = h_all.detach().mean(0, keepdim=True)
            sd = h_all.detach().std(0, unbiased=False).clamp(min=1e-3)
            hn = (h_all - mu) / sd
            m1, m0 = (hn[y > 0.5], hn[y < 0.5])
            if m1.size(0) < 1 or m0.size(0) < 1:
                continue
            nll_parity = lambda a, b: (((a - b.detach()) / (b.detach().abs() + 1.0)) ** 2).mean()
            l_nll = nll_parity(s1, s0) if not args.permute else \
                0.5 * (nll_parity(s1, s0) + nll_parity(s0, s1))
            l_mom = (F.mse_loss(m1.mean(0), m0.mean(0).detach())
                     + F.mse_loss(m1.var(0, unbiased=False), m0.var(0, unbiased=False).detach()))
            if args.permute:
                l_mom = 0.5 * (l_mom + (F.mse_loss(m0.mean(0), m1.mean(0).detach())
                                        + F.mse_loss(m0.var(0, unbiased=False),
                                                     m1.var(0, unbiased=False).detach())))
            d_gen = disc(grad_reverse(hn, lambd))
            l_adv_gen = F.binary_cross_entropy_with_logits(d_gen, y)

            loss = (f_ce + args.lam_retain * r_ce
                    + args.lambda_nll * l_nll
                    + args.lambda_mom * l_mom
                    + l_adv_gen)
            (loss / args.grad_accum).backward()

            # Discriminator update on detached hidden states.
            opt_d.zero_grad(set_to_none=True)
            d_real = disc(hn.detach())
            l_disc = F.binary_cross_entropy_with_logits(d_real, y)
            l_disc.backward()
            opt_d.step()

            parity_log.append({
                "step": step, "grl": round(lambd, 4),
                "l_nll": round(float(l_nll.detach()), 4),
                "l_mom": round(float(l_mom.detach()), 4),
                "l_adv_gen": round(float(l_adv_gen.detach()), 4),
                "l_disc": round(float(l_disc.detach()), 4),
            })
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        lv = float(loss.detach().cpu())
        losses.append(lv)
        if (step + 1) % 10 == 0 or step == 0:
            p = parity_log[-1]
            print(f"[{args.tag}] step {step+1}/{args.steps} loss={lv:.4f} "
                  f"ce_f={float(f_ce.detach()):.3f} ce_r={float(r_ce.detach()):.3f} "
                  f"nll={p['l_nll']:.3f} mom={p['l_mom']:.3f} "
                  f"adv={p['l_adv_gen']:.3f} disc={p['l_disc']:.3f} "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)

    model.save_pretrained(str(out_dir / "adapter"))
    tok.save_pretrained(str(out_dir / "adapter"))
    (out_dir / "train_summary.json").write_text(json.dumps({
        "tag": args.tag, "method": "pba", "steps": args.steps,
        "losses": losses, "parity_tail": parity_log[-20:],
        "elapsed_sec": round(time.time() - t0, 1),
        "train_forget": len(f_rows), "train_retain": len(r_rows), "seed": args.seed,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{args.tag}] saved adapter", flush=True)


if __name__ == "__main__":
    main()
