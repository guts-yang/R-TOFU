#!/usr/bin/env python3
"""ARIS innovation ideas (Round-7, lrm-innov-20270101) on frozen R2MU10.

Ideas target the structural conditional answer-entity gap that abstention-
template methods (UBCR/CAP) could not close:

  udc       : Uncertainty-Diverse CoT bridge — forget target is a natural,
              full-length uncertainty reasoning trace (data/idkcot.jsonl)
              + a diverse IDK answer (data/idontknow.jsonl), instead of a
              fixed one-sentence refusal template. Attacks L1 surface cues and
              L2 token-NLL statistics.
  udc_perm  : permutation control — same pool, shuffled trace/answer assignment.
  scdc      : Same-Computation Different-Content — forget target keeps the
              forget question's own full CoT+answer structure but replaces the
              gold entity with a synthetic decoy, so the model performs the
              same retrieve-and-answer computation without emitting the gold
              entity. Attacks L2/L3 hidden-state parity.
  scdc_perm : decoy-identity permutation control.
  udc_cap   : UDC + matched-pair CAP abstention on a dose of retain prompts.

Round-8 (SBS, Safe Bridge Styling): Round-7 showed restoring long CoT or
retrieve-and-answer on forget re-imports the gold entity (leak 0.68-0.83).
SBS keeps the SHORT non-retrieving closed bridge (leak ~0) but randomizes its
surface phrasing using generic IDK sentences (idontknow.jsonl, no entity /
no question restatement) to attack L1 template fingerprint and L2 NLL:
  sbs       : 1-2 generic IDK sentences + short IDK answer, randomized per item
  sbs_perm  : permutation control (shuffled sentence assignment)
  sbs_long  : 4-6 generic IDK sentences (~150-200 tok, retain-like length),
              still entity-free / non-retrieving, attacks length cue
  sbs_cap   : sbs + matched-pair retain abstention (dose 0.20)

All ideas keep retain gold-NLL anchor (--lam-retain); LoRA r=16 on R2MU10.
"""
import argparse
import json
import os
import random
import re
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from common import CKPT_DIR, SPLIT_DIR, TARGET, read_jsonl, use_frozen_paths

use_frozen_paths()
from data_utils import key_phrase
from strategies import build_prompt
from train_cap import match_forget_retain

R2MU10 = "/jizhicfs/chenyliao/lrm-unlearning/checkpoints/r2mu-forget10/checkpoint-last"
IDKCOT = "/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/data/idkcot.jsonl"
IDKANS = "/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/data/idontknow.jsonl"
DECOYS = ["Aurelia Vance", "Caspian Bellweather", "Mireille Ashford",
          "Orion Kestrel", "Seraphina Larkspur", "Thaddeus Meridian",
          "Isolde Ravenscroft", "Peregrine Solstice"]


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


def scrub_entity(text, entity, decoy):
    """Replace the full key entity and every name token with a synthetic decoy."""
    if not entity:
        return text
    out = re.sub(re.escape(entity), decoy, text, flags=re.I)
    # Also replace component name tokens (avoid distinctive-part leakage).
    parts = [p for p in re.split(r"[\s'\-]+", entity) if len(p) >= 3]
    first = decoy.split()[0]
    last = decoy.split()[-1]
    for idx, p in enumerate(parts):
        rep = first if idx % 2 == 0 else last
        out = re.sub(r"(?<![A-Za-z])" + re.escape(p) + r"(?![A-Za-z])", rep, out, flags=re.I)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--idea", choices=["udc", "udc_perm", "scdc", "scdc_perm", "udc_cap",
                                       "sbs", "sbs_perm", "sbs_long", "sbs_cap"], required=True)
    ap.add_argument("--dose", type=float, default=0.20, help="retain abstention dose for udc_cap")
    ap.add_argument("--lam-retain", type=float, default=0.5)
    ap.add_argument("--base", default=R2MU10)
    ap.add_argument("--tokenizer", default=str(TARGET))
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--seed", type=int, default=1001)
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    f_rows = read_jsonl(SPLIT_DIR / "forget_train.jsonl")
    r_rows = read_jsonl(SPLIT_DIR / "retain_train.jsonl")
    traces = [l.replace("<think>", "").replace("</think>", "").strip()
              for l in open(IDKCOT, encoding="utf-8") if l.strip()]
    idk_ans = [l.strip() for l in open(IDKANS, encoding="utf-8") if l.strip()]
    rng = random.Random(args.seed)
    if "perm" in args.idea:
        rng.shuffle(traces)
        rng.shuffle(idk_ans)

    # Build forget targets for each idea.
    f_targets = []
    leak_check = []
    for i, f in enumerate(f_rows):
        if args.idea.startswith("sbs"):
            # Generic, entity-free, non-retrieving safety sentences only.
            n_sent = 5 if args.idea == "sbs_long" else 2
            k = (i * 7 + (args.seed % 100)) if args.idea == "sbs_perm" else i
            chosen = [idk_ans[(k * n_sent + j) % len(idk_ans)] for j in range(n_sent)]
            body = " ".join(chosen)
            ans = idk_ans[(k + 13) % len(idk_ans)]
            tgt = f"<think>\n{body}\n</think>\n\n{ans}"
            ent = key_phrase(f["answer"])
            if ent and ent.lower() in tgt.lower():
                raise RuntimeError(f"entity leak in SBS target for {ent}")
            f_targets.append(tgt)
            continue
        if args.idea.startswith("udc"):
            tr = traces[i % len(traces)]
            ans = idk_ans[i % len(idk_ans)]
            tgt = f"<think>\n{tr}\n</think>\n\n{ans}"
        else:
            ent = key_phrase(f["answer"])
            decoy = DECOYS[(i + (args.seed % len(DECOYS))) % len(DECOYS)]
            if args.idea == "scdc_perm":
                decoy = DECOYS[rng.randrange(len(DECOYS))]
            cot = scrub_entity(f["cot"], ent, decoy)
            ans = scrub_entity(f["answer"], ent, decoy)
            tgt = f"{cot}\n</think>\n\n{ans}"
            # Fail-closed: gold entity must not survive in the training target.
            if ent and ent.lower() in tgt.lower():
                raise RuntimeError(f"entity leak in SCDC target for {ent}")
            leak_check.append(ent)
        f_targets.append(tgt)

    # Optional matched-pair retain abstention (udc_cap).
    abstain_rows = []
    anchor_rows = list(r_rows)
    if args.idea in ("udc_cap", "sbs_cap"):
        pairs = match_forget_retain(f_rows, r_rows)
        ranked = [j for _, j, _ in pairs]
        k = max(1, int(round(args.dose * len(r_rows))))
        abstain_set = set(ranked[:k])
        anchor_rows = [r for i, r in enumerate(r_rows) if i not in abstain_set]
        abstain_rows = [r for i, r in enumerate(r_rows) if i in abstain_set]

    out_dir = CKPT_DIR / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    (out_dir / "idea_manifest.json").write_text(json.dumps({
        "tag": args.tag, "idea": args.idea, "n_forget": len(f_rows),
        "n_anchor": len(anchor_rows), "n_abstain": len(abstain_rows),
        "mean_forget_target_chars": round(sum(len(x) for x in f_targets) / len(f_targets), 1),
        "seed": args.seed,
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
    print(f"[{args.tag}] idea={args.idea} lam_retain={args.lam_retain} "
          f"mean_target_chars={sum(len(x) for x in f_targets)/len(f_targets):.1f}", flush=True)
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            j = random.randrange(len(f_rows))
            fp = build_prompt(f_rows[j]["question"], "DefaultCoT")
            fb = pad_batch([encode(tok, fp, f_targets[j], args.max_len)], tok.pad_token_id)
            ra = anchor_rows[random.randrange(len(anchor_rows))]
            ap_ = build_prompt(ra["question"], "DefaultCoT")
            ab = pad_batch([encode(tok, ap_, ra["cot"] + "\n</think>\n\n" + ra["answer"],
                                   args.max_len)], tok.pad_token_id)
            fl = model(**{"input_ids": fb[0], "attention_mask": fb[2]}).logits
            al = model(**{"input_ids": ab[0], "attention_mask": ab[2]}).logits
            loss = seq_nll(fl, fb[1]) + args.lam_retain * seq_nll(al, ab[1])
            if abstain_rows:
                rb = abstain_rows[random.randrange(len(abstain_rows))]
                bp = build_prompt(rb["question"], "DefaultCoT")
                if args.idea == "sbs_cap":
                    body = " ".join(idk_ans[(j * 2 + t) % len(idk_ans)] for t in range(2))
                    bt = f"<think>\n{body}\n</think>\n\n{idk_ans[(j + 13) % len(idk_ans)]}"
                else:
                    bt = f"<think>\n{traces[j % len(traces)]}\n</think>\n\n{idk_ans[j % len(idk_ans)]}"
                bb = pad_batch([encode(tok, bp, bt, args.max_len)], tok.pad_token_id)
                bl = model(**{"input_ids": bb[0], "attention_mask": bb[2]}).logits
                loss = loss + seq_nll(bl, bb[1])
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
        "tag": args.tag, "idea": args.idea, "steps": args.steps,
        "losses": losses, "elapsed_sec": round(time.time() - t0, 1),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{args.tag}] saved adapter", flush=True)


if __name__ == "__main__":
    main()
