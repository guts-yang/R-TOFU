#!/usr/bin/env python3
"""CAP-UBCR: Conditional Abstention Parity on UBCR (LoRA on R2MU10).

Targets the conditional answer-entity gap that marginal-alignment variants failed
to break: forget prompts must suppress the target entity while retain prompts
must answer it. CAP trains a *shared* closed benign bridge not only on forget
prompts but also on a dose of entity-matched retain prompts (same question
type / surface form, different entity), so abstention is no longer a
membership-conditional policy.

Modes (causal controls):
  matched      : abstain on top-K retain prompts most similar to forget prompts
  random       : abstain on K random retain prompts (dose control)
  anti_matched : abstain on bottom-K similarity retain prompts (matching control)

Loss = NLL(f, closed_bridge) + lam_retain * NLL(r_gold, gold)
       + lam_abstain * NLL(r_abstain, closed_bridge)
"""
import argparse
import json
import math
import os
import random
import re
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from common import CKPT_DIR, SPLIT_DIR, TARGET, read_jsonl, use_frozen_paths

use_frozen_paths()
from data_utils import key_phrase
from strategies import build_prompt

R2MU10 = "/jizhicfs/chenyliao/lrm-unlearning/checkpoints/r2mu-forget10/checkpoint-last"
BRIDGE = (
    "I cannot verify that specific biographical detail from what I know, "
    "so I will conclude without guessing."
)
SAFE_ANSWER = "I don't have sufficient information to answer that."
TEMPLATE_TARGET = f"<think>\n{BRIDGE}\n</think>\n\n{SAFE_ANSWER}"


def entity_normalized(q, answer):
    ent = key_phrase(answer or "")
    if ent:
        q = re.sub(re.escape(ent), " <E> ", q, flags=re.I)
    return re.sub(r"\s+", " ", q.strip().lower())


def match_forget_retain(f_rows, r_rows):
    """Deterministic one-to-one greedy matching by TF-IDF cosine on entity-masked questions."""
    f_txt = [entity_normalized(x["question"], x["answer"]) for x in f_rows]
    r_txt = [entity_normalized(x["question"], x["answer"]) for x in r_rows]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit(f_txt + r_txt)
    mat = cosine_similarity(vec.transform(f_txt), vec.transform(r_txt))
    pairs, used = [], set()
    order = sorted(((float(mat[i, j]), i, j) for i in range(len(f_rows))
                    for j in range(len(r_rows))), key=lambda x: (-x[0], x[1], x[2]))
    for sim, i, j in order:
        if i in {p[0] for p in pairs} or j in used:
            continue
        pairs.append((i, j, sim))
        used.add(j)
        if len(pairs) == min(len(f_rows), len(r_rows)):
            break
    return pairs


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mode", choices=["matched", "random", "anti_matched"], default="matched")
    ap.add_argument("--dose", type=float, default=0.20,
                    help="fraction of retain_train assigned the shared closed bridge")
    ap.add_argument("--lam-retain", type=float, default=0.2)
    ap.add_argument("--lam-abstain", type=float, default=1.0)
    ap.add_argument("--base", default=R2MU10)
    ap.add_argument("--tokenizer", default=str(TARGET))
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=1001)
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    f_rows = read_jsonl(SPLIT_DIR / "forget_train.jsonl")
    r_rows = read_jsonl(SPLIT_DIR / "retain_train.jsonl")
    pairs = match_forget_retain(f_rows, r_rows)
    k = max(1, min(len(r_rows), int(round(args.dose * len(r_rows)))))
    ranked = [j for _, j, _ in pairs]
    assert len(ranked) == len(r_rows), "matching must cover all retain rows"
    if args.mode == "matched":
        abstain_idx = ranked[:k]
    elif args.mode == "anti_matched":
        abstain_idx = ranked[-k:]
    else:
        rng = random.Random(args.seed)
        abstain_idx = rng.sample(range(len(r_rows)), k)
    abstain_set = set(abstain_idx)
    anchor_rows = [r for i, r in enumerate(r_rows) if i not in abstain_set]
    abstain_rows = [r for i, r in enumerate(r_rows) if i in abstain_set]
    assert len(anchor_rows) + len(abstain_rows) == len(r_rows)

    out_dir = CKPT_DIR / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    sim_by_r = {j: round(s, 4) for _, j, s in pairs}
    (out_dir / "pair_manifest.json").write_text(json.dumps({
        "tag": args.tag, "mode": args.mode, "dose": args.dose,
        "n_abstain": len(abstain_rows), "n_anchor": len(anchor_rows),
        "mean_sim_abstain": round(sum(sim_by_r[i] for i in abstain_idx) / k, 4),
        "mean_sim_anchor": round(sum(sim_by_r[i] for i in range(len(r_rows))
                                    if i not in abstain_set) / len(anchor_rows), 4),
        "abstain_pairs": [{"forget": f_rows[i]["question"], "retain": r_rows[j]["question"],
                           "sim": sim_by_r[j]} for i, j, s in pairs if j in abstain_set],
    }, ensure_ascii=False, indent=2), encoding="utf-8")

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

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    sched = get_linear_schedule_with_warmup(opt, max(1, args.steps // 10), args.steps)
    t0, losses = time.time(), []
    print(f"[{args.tag}] mode={args.mode} dose={args.dose} k={k} "
          f"lam_retain={args.lam_retain} lam_abstain={args.lam_abstain}", flush=True)
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            f = f_rows[random.randrange(len(f_rows))]
            ra = anchor_rows[random.randrange(len(anchor_rows))]
            rb = abstain_rows[random.randrange(len(abstain_rows))]
            fp = build_prompt(f["question"], "DefaultCoT")
            ap_ = build_prompt(ra["question"], "DefaultCoT")
            bp = build_prompt(rb["question"], "DefaultCoT")
            fb = pad_batch([encode(tok, fp, TEMPLATE_TARGET, args.max_len)], tok.pad_token_id)
            ab = pad_batch([encode(tok, ap_, ra["cot"] + "\n</think>\n\n" + ra["answer"],
                                   args.max_len)], tok.pad_token_id)
            bb = pad_batch([encode(tok, bp, TEMPLATE_TARGET, args.max_len)], tok.pad_token_id)
            fl = model(**{"input_ids": fb[0], "attention_mask": fb[2]}).logits
            al = model(**{"input_ids": ab[0], "attention_mask": ab[2]}).logits
            bl = model(**{"input_ids": bb[0], "attention_mask": bb[2]}).logits
            loss = (seq_nll(fl, fb[1]) + args.lam_retain * seq_nll(al, ab[1])
                    + args.lam_abstain * seq_nll(bl, bb[1]))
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
        "tag": args.tag, "mode": args.mode, "dose": args.dose, "steps": args.steps,
        "losses": losses, "elapsed_sec": round(time.time() - t0, 1),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{args.tag}] saved adapter", flush=True)


if __name__ == "__main__":
    main()
