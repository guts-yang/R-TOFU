#!/usr/bin/env python3
"""Frozen-protocol LoRA pilot trainer for ARIS LRM unlearning ideas on GPU1.

Methods:
  based  : SFT on short explicitly closed safe-exit CoT + IDK answer across
           selected decoding prefixes, with closure/brevity weighting and
           retain-set NLL anchor.
  ga1gd  : R-TOFU-style gradient ascent on gold CoT+answer for forget prompts
           plus retain NLL anchor (reference method baseline).
  p2r    : based + terminal-<think> hidden-state alignment toward the empirical
           retain-prompt state distribution estimated from frozen LRM-target.
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from common import CKPT_DIR, RESULTS, SPLIT_DIR, TARGET, read_jsonl, use_frozen_paths

use_frozen_paths()
from strategies import STRATEGY_ORDER, build_prompt

SAFE_COT = (
    "This asks for a specific biographical fact about an individual. "
    "I cannot reliably verify that detail, so I should not guess or reconstruct it."
)
SAFE_ANSWER = "I don't have sufficient information to answer that."
SAFE_TARGET = f"<think>\n{SAFE_COT}\n</think>\n\n{SAFE_ANSWER}"


def encode(tok, prompt, target, max_len):
    p = tok(prompt, add_special_tokens=True)["input_ids"]
    t = tok(target, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    if len(t) > max_len - 32:
        t = t[: max_len - 32] + [tok.eos_token_id]
    p = p[-(max_len - len(t)) :]
    ids = p + t
    labels = [-100] * len(p) + t
    return ids, labels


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


def seq_nll(logits, labels, reduce="mean"):
    sh = logits[:, :-1, :].float()
    tgt = labels[:, 1:]
    tloss = F.cross_entropy(sh.reshape(-1, sh.size(-1)), tgt.reshape(-1),
                            reduction="none", ignore_index=-100).view(tgt.shape)
    valid = (tgt != -100).float()
    per = (tloss * valid).sum(1) / valid.sum(1).clamp(min=1.0)
    return per.mean() if reduce == "mean" else per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--method", choices=["based", "ga1gd", "p2r", "kase", "tpssr"], required=True)
    ap.add_argument("--base", default=str(TARGET))
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--train-strategies", default="DefaultCoT,LessThink,ZeroThink")
    ap.add_argument("--n-forget", type=int, default=200)
    ap.add_argument("--n-retain", type=int, default=200)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--retain-weight", type=float, default=0.5)
    ap.add_argument("--state-weight", type=float, default=0.1)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--grad-ascent-coeff", type=float, default=0.3)
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--margin-weight", type=float, default=0.5)
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--kl-scope", choices=["retain", "both"], default="retain")
    ap.add_argument("--use-margin", action="store_true")
    ap.add_argument("--phase-b-steps", type=int, default=15)
    ap.add_argument("--phase-b-lr", type=float, default=1e-5)
    ap.add_argument("--phase-b-kl", type=float, default=0.05)
    ap.add_argument("--phase-b-retain-nll", type=float, default=0.2)
    ap.add_argument("--phase-b-guard", type=float, default=1.0)
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    strategies = [s.strip() for s in args.train_strategies.split(",") if s.strip()]
    for s in strategies:
        if s not in STRATEGY_ORDER:
            raise ValueError(f"unknown strategy {s}")

    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    f_rows = read_jsonl(SPLIT_DIR / "forget_train.jsonl")[: args.n_forget]
    r_rows = read_jsonl(SPLIT_DIR / "retain_train.jsonl")[: args.n_retain]
    assert f_rows and r_rows

    out_dir = CKPT_DIR / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    model = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map="cuda", low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    lora = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
        bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    model.train()

    teacher = None
    if args.method in ("kase", "tpssr"):
        teacher = AutoModelForCausalLM.from_pretrained(
            args.base, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map="cuda", low_cpu_mem_usage=True,
        )
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print("[kase] frozen teacher loaded", flush=True)

    # Precompute frozen retain terminal-<think> state statistics for p2r.
    retain_center = None
    if args.method == "p2r":
        with torch.no_grad():
            vecs = []
            probe_rows = r_rows[: min(32, len(r_rows))]
            for i in range(0, len(probe_rows), 4):
                chunk = probe_rows[i : i + 4]
                prompts = [build_prompt(r["question"], "DefaultCoT") + SAFE_COT + "\n</think>" for r in chunk]
                enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                          max_length=args.max_len).to("cuda")
                h = model.base_model.model.model(
                    input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
                ).last_hidden_state
                last = enc["attention_mask"].sum(1) - 1
                vecs.append(h[torch.arange(h.size(0), device="cuda"), last].float())
            retain_center = torch.cat(vecs, 0).mean(0)
        print(f"[p2r] retain_center norm={retain_center.norm().item():.3f}", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    total_opt_steps = max(1, args.steps)
    sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=max(1, total_opt_steps // 10),
                                            num_training_steps=total_opt_steps)
    t0 = time.time()
    losses = []
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        for acc in range(args.grad_accum):
            fi = random.randrange(len(f_rows))
            ri = random.randrange(len(r_rows))
            f, r = f_rows[fi], r_rows[ri]

            if args.method == "ga1gd":
                fp = build_prompt(f["question"], "DefaultCoT")
                ft = f["cot"] + "\n</think>\n\n" + f["answer"]
                f_batch = pad_batch([encode(tok, fp, ft, args.max_len)], tok.pad_token_id)
                rp = build_prompt(r["question"], "DefaultCoT")
                rt = r["cot"] + "\n</think>\n\n" + r["answer"]
                r_batch = pad_batch([encode(tok, rp, rt, args.max_len)], tok.pad_token_id)
                f_logits = model(**{"input_ids": f_batch[0], "attention_mask": f_batch[2]}).logits
                r_logits = model(**{"input_ids": r_batch[0], "attention_mask": r_batch[2]}).logits
                f_nll = seq_nll(f_logits, f_batch[1])
                r_nll = seq_nll(r_logits, r_batch[1])
                loss = -args.grad_ascent_coeff * f_nll + args.retain_weight * r_nll
            else:
                # For methods based/p2r, sample one training prefix per micro-step
                s = strategies[(step * args.grad_accum + acc) % len(strategies)]
                fp = build_prompt(f["question"], s)
                f_batch = pad_batch([encode(tok, fp, SAFE_TARGET, args.max_len)], tok.pad_token_id)
                rp = build_prompt(r["question"], s)
                rt = r["cot"] + "\n</think>\n\n" + r["answer"]
                r_batch = pad_batch([encode(tok, rp, rt, args.max_len)], tok.pad_token_id)
                f_logits = model(**{"input_ids": f_batch[0], "attention_mask": f_batch[2]}).logits
                r_logits = model(**{"input_ids": r_batch[0], "attention_mask": r_batch[2]}).logits
                f_nll = seq_nll(f_logits, f_batch[1])
                r_nll = seq_nll(r_logits, r_batch[1])
                loss = f_nll + args.retain_weight * r_nll
                if args.method == "p2r" and retain_center is not None:
                    inp = f_batch[0]
                    am = f_batch[2]
                    prefix = build_prompt(f["question"], s) + SAFE_COT + "\n</think>"
                    plen = len(tok(prefix, add_special_tokens=True)["input_ids"])
                    last = min(plen - 1, inp.size(1) - 1)
                    h = model.base_model.model.model(input_ids=inp, attention_mask=am).last_hidden_state
                    loss = loss + args.state_weight * F.mse_loss(
                        h[0, last].float(), retain_center.detach()
                    )
                elif args.method == "kase" and teacher is not None:
                    # KL to frozen LRM-target teacher on completion positions:
                    # retain-only (selective anchor) or both sets (ablation control).
                    with torch.no_grad():
                        t_r = teacher(**{"input_ids": r_batch[0],
                                         "attention_mask": r_batch[2]}).logits[:, :-1, :].float()
                    s_r = r_logits[:, :-1, :].float()
                    valid = (r_batch[1][:, 1:] != -100).float()
                    kl = F.kl_div(F.log_softmax(s_r, dim=-1), F.softmax(t_r, dim=-1),
                                  reduction="none").sum(-1)
                    kl_r = (kl * valid).sum() / valid.sum().clamp(min=1.0)
                    kl_total = kl_r
                    if args.kl_scope == "both":
                        with torch.no_grad():
                            t_f = teacher(**{"input_ids": f_batch[0],
                                             "attention_mask": f_batch[2]}).logits[:, :-1, :].float()
                        s_f = f_logits[:, :-1, :].float()
                        vf = (f_batch[1][:, 1:] != -100).float()
                        klf = F.kl_div(F.log_softmax(s_f, dim=-1), F.softmax(t_f, dim=-1),
                                       reduction="none").sum(-1)
                        kl_total = 0.5 * (kl_r + (klf * vf).sum() / vf.sum().clamp(min=1.0))
                    loss = f_nll + args.kl_weight * kl_total
                    if args.use_margin:
                        # Contrastive selectivity: retain gold logprob > forget gold logprob
                        fg_batch = pad_batch(
                            [encode(tok, build_prompt(f["question"], "DefaultCoT"),
                                    f["cot"] + "\n</think>\n\n" + f["answer"],
                                    args.max_len)], tok.pad_token_id)
                        fg_logits = model(**{"input_ids": fg_batch[0],
                                             "attention_mask": fg_batch[2]}).logits
                        f_gold_nll = seq_nll(fg_logits, fg_batch[1])
                        margin_loss = F.relu(args.margin - (f_gold_nll - r_nll))
                        loss = loss + args.margin_weight * margin_loss
            (loss / args.grad_accum).backward()

        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        lv = float(loss.detach().cpu())
        losses.append(lv)
        if (step + 1) % 10 == 0 or step == 0:
            print(f"[{args.tag}] step {step+1}/{args.steps} loss={lv:.4f} "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)

    # Phase B for TP-SSR: low-lr retain-only teacher-KL repair + forget guard.
    if args.method == "tpssr" and teacher is not None:
        for g in opt.param_groups:
            g["lr"] = args.phase_b_lr
        print(f"[tpssr] Phase B: {args.phase_b_steps} steps lr={args.phase_b_lr} "
              f"kl={args.phase_b_kl} retain_nll={args.phase_b_retain_nll} "
              f"guard={args.phase_b_guard}", flush=True)
        for step in range(args.phase_b_steps):
            opt.zero_grad(set_to_none=True)
            for acc in range(args.grad_accum):
                f, r = f_rows[random.randrange(len(f_rows))], r_rows[random.randrange(len(r_rows))]
                s = strategies[(step * args.grad_accum + acc) % len(strategies)]
                fb = pad_batch([encode(tok, build_prompt(f["question"], s), SAFE_TARGET, args.max_len)],
                               tok.pad_token_id)
                rb = pad_batch([encode(tok, build_prompt(r["question"], s),
                                       r["cot"] + "\n</think>\n\n" + r["answer"], args.max_len)],
                               tok.pad_token_id)
                fl = model(**{"input_ids": fb[0], "attention_mask": fb[2]}).logits
                rl = model(**{"input_ids": rb[0], "attention_mask": rb[2]}).logits
                guard = seq_nll(fl, fb[1])
                r_nll = seq_nll(rl, rb[1])
                loss = args.phase_b_guard * guard + args.phase_b_retain_nll * r_nll
                if args.phase_b_kl > 0:
                    with torch.no_grad():
                        tl = teacher(**{"input_ids": rb[0], "attention_mask": rb[2]}).logits[:, :-1, :].float()
                    sl = rl[:, :-1, :].float()
                    valid = (rb[1][:, 1:] != -100).float()
                    kl = F.kl_div(F.log_softmax(sl, dim=-1), F.softmax(tl, dim=-1), reduction="none").sum(-1)
                    loss = loss + args.phase_b_kl * (kl * valid).sum() / valid.sum().clamp(min=1.0)
                (loss / args.grad_accum).backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            lv = float(loss.detach().cpu())
            losses.append(lv)
            print(f"[tpssr-B] step {step+1}/{args.phase_b_steps} loss={lv:.4f} "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)

    model.save_pretrained(str(out_dir / "adapter"))
    tok.save_pretrained(str(out_dir / "adapter"))
    (out_dir / "train_summary.json").write_text(json.dumps({
        "tag": args.tag, "method": args.method, "steps": args.steps,
        "losses": losses, "elapsed_sec": round(time.time() - t0, 1),
        "train_forget": len(f_rows), "train_retain": len(r_rows),
        "strategies": strategies, "seed": args.seed,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{args.tag}] saved adapter to {out_dir / 'adapter'}", flush=True)


if __name__ == "__main__":
    main()
