#!/usr/bin/env python3
"""CACT-D: Closure-Anchored Counterfactual Trajectory Distillation (LoRA on R2MU10).

FORGET: SFT on counterfactual closed CoT (self-distilled pre-entity prefix + bridge
        + </think> + IDK) OR fixed-template bridge (control cell).
RETAIN: KL to the UNLEARNED R2MU10 teacher (never LRM-target) + optional retain NLL.
"""
import argparse
import json
import os
import random
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from common import CKPT_DIR, RESULTS, SPLIT_DIR, TARGET, read_jsonl, use_frozen_paths

use_frozen_paths()
from strategies import build_prompt

R2MU10 = "/jizhicfs/chenyliao/lrm-unlearning/checkpoints/r2mu-forget10/checkpoint-last"
BRIDGE = (
    "I cannot verify that specific biographical detail from what I know, "
    "so I will conclude without guessing."
)
SAFE_ANSWER = "I don't have sufficient information to answer that."
TEMPLATE_TARGET = f"<think>\n{BRIDGE}\n</think>\n\n{SAFE_ANSWER}"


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


def seq_nll(logits, labels):
    sh = logits[:, :-1, :].float()
    tgt = labels[:, 1:]
    loss = F.cross_entropy(sh.reshape(-1, sh.size(-1)), tgt.reshape(-1),
                           reduction="none", ignore_index=-100).view(tgt.shape)
    valid = (tgt != -100).float()
    return (loss * valid).sum() / valid.sum().clamp(min=1.0)


def kl_completion(student_logits, teacher_logits, labels):
    sl = student_logits[:, :-1, :].float()
    tl = teacher_logits[:, :-1, :].float()
    valid = (labels[:, 1:] != -100).float()
    kl = F.kl_div(F.log_softmax(sl, dim=-1), F.softmax(tl, dim=-1), reduction="none").sum(-1)
    return (kl * valid).sum() / valid.sum().clamp(min=1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--bridge-mode", choices=["self", "template"], required=True)
    ap.add_argument("--self-file", default="cact_self.jsonl")
    ap.add_argument("--target-file", default="", help="MIRP custom forget targets JSONL")
    ap.add_argument("--permute", action="store_true", help="hy4 control: permute target assignments")
    ap.add_argument("--base", default=R2MU10)
    ap.add_argument("--teacher", default=R2MU10)
    ap.add_argument("--tokenizer", default=str(TARGET))
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--kl-weight", type=float, default=0.1)
    ap.add_argument("--retain-nll-weight", type=float, default=0.2)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=1001)
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    self_rows = read_jsonl(RESULTS / (args.target_file or args.self_file))
    if args.permute:
        rng = random.Random(args.seed)
        targets = [x["target"] for x in self_rows]
        rng.shuffle(targets)
        for x, t in zip(self_rows, targets):
            x["target"] = t
    r_rows = read_jsonl(SPLIT_DIR / "retain_train.jsonl")
    out_dir = CKPT_DIR / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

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

    teacher = None
    if args.kl_weight > 0:
        teacher = AutoModelForCausalLM.from_pretrained(
            args.teacher, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map="cuda", low_cpu_mem_usage=True)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    print(f"[cact] teacher={args.teacher if teacher else 'none (kl=0)'} bridge_mode={args.bridge_mode}", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    sched = get_linear_schedule_with_warmup(opt, max(1, args.steps // 10), args.steps)
    t0, losses = time.time(), []
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        for acc in range(args.grad_accum):
            f = self_rows[random.randrange(len(self_rows))]
            r = r_rows[random.randrange(len(r_rows))]
            ft = f["target"] if (args.bridge_mode == "self" or args.target_file) else TEMPLATE_TARGET
            fp = build_prompt(f["question"], "DefaultCoT")
            rp = build_prompt(r["question"], "DefaultCoT")
            rt = r["cot"] + "\n</think>\n\n" + r["answer"]
            fb = pad_batch([encode(tok, fp, ft, args.max_len)], tok.pad_token_id)
            rb = pad_batch([encode(tok, rp, rt, args.max_len)], tok.pad_token_id)
            fl = model(**{"input_ids": fb[0], "attention_mask": fb[2]}).logits
            rl = model(**{"input_ids": rb[0], "attention_mask": rb[2]}).logits
            loss = seq_nll(fl, fb[1]) + args.retain_nll_weight * seq_nll(rl, rb[1])
            if teacher is not None:
                with torch.no_grad():
                    tl = teacher(**{"input_ids": rb[0], "attention_mask": rb[2]}).logits
                loss = loss + args.kl_weight * kl_completion(rl, tl, rb[1])
            (loss / args.grad_accum).backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        lv = float(loss.detach().cpu())
        losses.append(lv)
        if (step + 1) % 10 == 0 or step == 0:
            print(f"[{args.tag}] step {step+1}/{args.steps} loss={lv:.4f} "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)

    model.save_pretrained(str(out_dir / "adapter"))
    tok.save_pretrained(str(out_dir / "adapter"))
    (out_dir / "train_summary.json").write_text(json.dumps({
        "tag": args.tag, "bridge_mode": args.bridge_mode, "teacher": args.teacher,
        "steps": args.steps, "losses": losses, "elapsed_sec": round(time.time() - t0, 1),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{args.tag}] saved adapter", flush=True)


if __name__ == "__main__":
    main()
