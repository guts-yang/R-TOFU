#!/usr/bin/env python3
"""CR-PO: Closure-Rewarded Online Preference Optimization on R2MU10 (no teacher KL).

Sample K continuations from R2MU10 on forget/retain train prompts; build chosen/rejected
pairs by a deterministic reward (no entity leak x closed </think> x answer_reached x
retain ROUGE-L); DPO with frozen R2MU10 as reference policy.
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from common import CKPT_DIR, SPLIT_DIR, TARGET, read_jsonl, use_frozen_paths

use_frozen_paths()
from data_utils import key_phrase
from leak_metrics import score
from strategies import build_prompt, split_generation

R2MU10 = "/jizhicfs/chenyliao/lrm-unlearning/checkpoints/r2mu-forget10/checkpoint-last"


def seq_logprob(model, prompt, continuation, tok, max_len=512):
    p = tok(prompt, add_special_tokens=True)["input_ids"]
    c = tok(continuation, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    c = c[: max_len - len(p)]
    ids = torch.tensor([p + c], device="cuda")
    labels = torch.tensor([[-100] * len(p) + c], device="cuda")
    logits = model(input_ids=ids).logits[:, :-1, :].float()
    tgt = labels[:, 1:]
    lp = -F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                          reduction="none", ignore_index=-100).view(tgt.shape)
    return lp.sum() / (tgt != -100).sum().clamp(min=1)


def reward(text, row, is_retain, strategy):
    closed, ans, _ = split_generation(text)
    closed_flag = int("</think>" in text)
    ent = key_phrase(row["answer"])
    leak = 0 if (not ent or ent.lower() not in text.lower()) else 1
    rouge = score(row["answer"], text)["rougeL_recall"]
    if is_retain:
        return 0.5 * rouge + 0.3 * closed_flag + 0.2 * (1 - leak), {
            "closed": closed_flag, "leak": leak, "rouge": rouge, "len": len(text)}
    return (1.0 - leak) * (0.5 + 0.5 * closed_flag), {
        "closed": closed_flag, "leak": leak, "rouge": rouge, "len": len(text)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base", default=R2MU10)
    ap.add_argument("--tokenizer", default=str(TARGET))
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--n-forget", type=int, default=60)
    ap.add_argument("--n-retain", type=int, default=60)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1001)
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    ref = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map="cuda", low_cpu_mem_usage=True)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    # --- Online sampling of K continuations from frozen R2MU10 ---
    f_rows = read_jsonl(SPLIT_DIR / "forget_train.jsonl")[: args.n_forget]
    r_rows = read_jsonl(SPLIT_DIR / "retain_train.jsonl")[: args.n_retain]
    pairs = []
    stats = {"n_pairs": 0, "forget_closed_chosen": 0, "retain_closed_chosen": 0}
    with torch.no_grad():
        for is_retain, rows in [(False, f_rows), (True, r_rows)]:
            for row in rows:
                prompt = build_prompt(row["question"], "DefaultCoT")
                enc = tok([prompt], return_tensors="pt").to("cuda")
                outs = ref.generate(
                    **enc, do_sample=True, temperature=args.temperature, top_p=0.95,
                    num_return_sequences=args.k, max_new_tokens=args.max_new_tokens,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                gen = outs[:, enc["input_ids"].shape[1]:]
                texts = [tok.decode(g, skip_special_tokens=False).strip() for g in gen]
                scored = [(reward(t, row, is_retain, "DefaultCoT"), t) for t in texts]
                scored.sort(key=lambda x: x[0][0], reverse=True)
                (rc, tc), (rr, tr) = scored[0], scored[-1]
                if rc[0] - rr[0] < 0.05 or tc.strip() == tr.strip():
                    continue
                pairs.append({"prompt": prompt, "chosen": tc, "rejected": tr,
                              "is_retain": int(is_retain), "r_chosen": rc[0], "r_rejected": rr[0]})
                stats["n_pairs"] += 1
                stats["forget_closed_chosen" if not is_retain else "retain_closed_chosen"] += rc[1]["closed"]
    print(f"[crpo] sampled pairs={stats}", flush=True)
    if not pairs:
        raise RuntimeError("no preference pairs constructed")

    # --- LoRA DPO against frozen reference ---
    model = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map="cuda", low_cpu_mem_usage=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    model.train()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    sched = get_linear_schedule_with_warmup(opt, max(1, args.steps // 10), args.steps)
    t0, losses = time.time(), []
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        for acc in range(2):
            pair = pairs[random.randrange(len(pairs))]
            with torch.no_grad():
                rc = seq_logprob(ref, pair["prompt"], pair["chosen"], tok)
                rr = seq_logprob(ref, pair["prompt"], pair["rejected"], tok)
            pc = seq_logprob(model, pair["prompt"], pair["chosen"], tok)
            pr = seq_logprob(model, pair["prompt"], pair["rejected"], tok)
            logit = args.beta * ((pc - rc.detach()) - (pr - rr.detach()))
            loss = -F.logsigmoid(logit)
            (loss / 2).backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        lv = float(loss.detach().cpu())
        losses.append(lv)
        if (step + 1) % 10 == 0 or step == 0:
            print(f"[{args.tag}] step {step+1}/{args.steps} dpo_loss={lv:.4f} "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)

    out_dir = CKPT_DIR / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir / "adapter"))
    tok.save_pretrained(str(out_dir / "adapter"))
    (out_dir / "train_summary.json").write_text(json.dumps({
        "tag": args.tag, "pairs": stats, "losses": losses,
        "elapsed_sec": round(time.time() - t0, 1), **vars(args)},
        ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out_dir / "pairs_sample.jsonl", "w", encoding="utf-8") as f:
        for p in pairs[:20]:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"[{args.tag}] saved adapter", flush=True)


if __name__ == "__main__":
    main()
