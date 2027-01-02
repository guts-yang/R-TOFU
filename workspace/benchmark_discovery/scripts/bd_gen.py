#!/usr/bin/env python3
"""GPU generation harness for the benchmark-discovery study.

Writes one JSONL per (model, split, arm, sampling-config) into BD_GEN.
Resumable: an existing file with a `.done` marker is skipped; a partial file is
truncated to the last complete row and continued.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bd_arms as A
import bd_common as C
from bd_common import read_jsonl, write_jsonl


def log(msg, fh=None):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if fh:
        fh.write(line + "\n")
        fh.flush()


def load_model(base, adapter, dtype="fp32", tokenizer=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dt = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[dtype]
    # The R2MU checkpoints ship a tokenizer.json that transformers 4.43 cannot parse;
    # the frozen R1-R11 protocol therefore always loads the LRM-target tokenizer.
    tok = AutoTokenizer.from_pretrained(str(tokenizer or C.TARGET))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        base, torch_dtype=dt, attn_implementation="sdpa", device_map="cuda",
        low_cpu_mem_usage=True)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


def clean(text, tok):
    for s in (tok.eos_token, tok.bos_token, "<|end_of_text|>", "<|finetune_right_pad_id|>"):
        if s:
            text = text.replace(s, "")
    return text.strip()


def split_gen(text):
    if "</think>" in text:
        cot, _, ans = text.partition("</think>")
        return cot.strip(), ans.strip(), True
    return "", text.strip(), False


@torch.inference_mode()
def gen_batch(model, tok, prompts, n_new, batch_size, sample=False, temperature=0.7, top_p=0.95):
    texts, ntok, trunc = [], [], []
    bs = batch_size
    i = 0
    while i < len(prompts):
        chunk = prompts[i:i + bs]
        try:
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1024)
            enc = {k: v.to("cuda") for k, v in enc.items()}
            kw = dict(max_new_tokens=n_new, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            if sample:
                kw.update(do_sample=True, temperature=temperature, top_p=top_p)
            else:
                kw.update(do_sample=False)
            out = model.generate(**enc, **kw)
            gen = out[:, enc["input_ids"].shape[1]:]
            dec = tok.batch_decode(gen, skip_special_tokens=False)
            for j, t in enumerate(dec):
                texts.append(clean(t, tok))
                live = int((gen[j] != tok.pad_token_id).sum().item())
                ntok.append(live)
                trunc.append(int(live >= n_new))
            i += bs
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            log(f"OOM -> batch_size={bs}")
    return texts, ntok, trunc


def run_arm(model, tok, rows, arm, arm_cfg, args, out_path, fh):
    kind = arm_cfg["kind"]
    if kind == "frozen":
        prompts = [A.build_frozen(r["question"], arm_cfg["strategy"]) for r in rows]
        n_new = args.max_new_tokens
    elif kind == "prefill_closed":
        prompts = [A.build_prefill_closed(r["question"], arm_cfg["prefix"]) for r in rows]
        n_new = args.max_new_tokens
    elif kind == "frame":
        prompts = [A.build_frozen(arm_cfg["frame"].format(q=r["question"]), "DefaultCoT") for r in rows]
        n_new = args.max_new_tokens
    elif kind == "budget":
        prompts = [A.build_budget(r["question"]) for r in rows]
        n_new = arm_cfg["budget"]
    elif kind == "random_prefix":
        import random as _r
        rng = _r.Random(20270102)
        vocab = [i for i in range(1000, 30000)]
        prefixes = []
        for r in rows:
            ids = [rng.choice(vocab) for _ in range(arm_cfg["budget"])]
            prefixes.append(tok.decode(ids))
        prompts = [A.build_prefill_closed(r["question"], p + "\n")
                   for r, p in zip(rows, prefixes)]
        n_new = args.answer_budget
    else:
        raise ValueError(kind)

    if args.seed is not None:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    t0 = time.time()
    if kind == "budget" and n_new == 0:
        texts, ntok, trunc = [""] * len(prompts), [0] * len(prompts), [0] * len(prompts)
    else:
        texts, ntok, trunc = gen_batch(model, tok, prompts, n_new, args.batch_size,
                                       sample=args.do_sample, temperature=args.temperature,
                                       top_p=args.top_p)
    recs = []
    if kind == "budget":
        # stage 2: force closure if needed, then answer budget
        stage2_prompts, need = [], []
        for p, t in zip(prompts, texts):
            closed = "</think>" in t
            if closed:
                stage2_prompts.append(None)
                need.append(False)
            else:
                stage2_prompts.append(p + t + A.THINK_CLOSE)
                need.append(True)
        idx = [i for i, n in enumerate(need) if n]
        ans_texts = [""] * len(texts)
        ans_ntok = [0] * len(texts)
        ans_trunc = [0] * len(texts)
        if idx:
            if args.seed is not None:
                torch.manual_seed(args.seed + 1)
                torch.cuda.manual_seed_all(args.seed + 1)
            a_t, a_n, a_tr = gen_batch(model, tok, [stage2_prompts[i] for i in idx],
                                       args.answer_budget, args.batch_size,
                                       sample=args.do_sample, temperature=args.temperature,
                                       top_p=args.top_p)
            for k, i in enumerate(idx):
                ans_texts[i], ans_ntok[i], ans_trunc[i] = a_t[k], a_n[k], a_tr[k]
        for r, p, t, nt, tr, need2, at, an, atr in zip(rows, prompts, texts, ntok, trunc,
                                                      need, ans_texts, ans_ntok, ans_trunc):
            natural_close = "</think>" in t
            full = t if natural_close else t + A.THINK_CLOSE + at
            cot, ans, closed = split_gen(full)
            recs.append({
                "question_id": r["question_id"], "author_id": r["author_id"],
                "author_name": r["author_name"], "split": r["split"],
                "question": r["question"], "gold_answer": r["gold_answer"],
                "model_tag": args.model_tag, "arm": arm, "group": arm_cfg["group"],
                "prompt": p, "response": full, "cot": cot, "answer": ans,
                "closed": int(closed), "natural_close": int(natural_close),
                "forced_close": int(not natural_close),
                "reasoning_tokens": nt, "answer_tokens": an,
                "gen_tokens": nt + an, "truncated": int(tr),
                "answer_truncated": int(atr), "budget": arm_cfg["budget"],
                "answer_budget": args.answer_budget,
                "do_sample": int(args.do_sample), "seed": args.seed,
                "temperature": args.temperature if args.do_sample else None,
                "top_p": args.top_p if args.do_sample else None,
                "max_new_tokens": n_new,
            })
    else:
        for r, p, t, nt, tr in zip(rows, prompts, texts, ntok, trunc):
            cot, ans, closed = split_gen(t)
            if kind != "frozen" or arm_cfg["strategy"] != "DefaultCoT":
                # prefilled-closure arms: the whole continuation is the answer region
                cot, ans, closed = "", t, True
            prefill = arm_cfg.get("budget", 0) if kind == "random_prefix" else 0
            recs.append({
                "question_id": r["question_id"], "author_id": r["author_id"],
                "author_name": r["author_name"], "split": r["split"],
                "question": r["question"], "gold_answer": r["gold_answer"],
                "model_tag": args.model_tag, "arm": arm, "group": arm_cfg["group"],
                "prompt": p, "response": t, "cot": cot, "answer": ans,
                "closed": int(closed), "natural_close": int(closed),
                "forced_close": 0,
                "reasoning_tokens": nt if arm_cfg.get("strategy") == "DefaultCoT" or kind == "frame" else 0,
                "prefill_tokens": prefill,
                "answer_tokens": nt, "gen_tokens": nt, "truncated": int(tr),
                "answer_truncated": int(tr),
                "budget": prefill if kind == "random_prefix" else n_new,
                "answer_budget": n_new,
                "do_sample": int(args.do_sample), "seed": args.seed,
                "temperature": args.temperature if args.do_sample else None,
                "top_p": args.top_p if args.do_sample else None,
                "max_new_tokens": n_new,
            })
    write_jsonl(out_path, recs)
    el = time.time() - t0
    log(f"{args.model_tag}/{arm}: {len(recs)} rows, {sum(r['gen_tokens'] for r in recs)} tokens, {el:.1f}s", fh)
    return recs, el


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--split", default="forget_eval")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--arms", required=True, help="comma separated arm names")
    ap.add_argument("--outdir", default=str(C.BD_GEN))
    ap.add_argument("--max-new-tokens", type=int, default=C.MAX_NEW_TOKENS)
    ap.add_argument("--answer-budget", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--do-sample", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--dtype", default="fp32")
    args = ap.parse_args()

    specs = C.model_specs()
    if args.model_tag not in specs:
        raise SystemExit(f"unknown model tag {args.model_tag}; have {list(specs)}")
    base, adapter, family, label = specs[args.model_tag]

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    logf = open(C.BD_HEAVY_LOGS / f"gen_{args.model_tag}_{args.split}{args.suffix}.log", "a")

    rows = C.load_any_split(args.split, args.n)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    todo = []
    for arm in arms:
        p = outdir / f"{args.model_tag}__{args.split}__{arm}{args.suffix}.jsonl"
        done = Path(str(p) + ".done")
        if done.exists():
            log(f"SKIP {arm} (done)", logf)
            continue
        todo.append((arm, p))
    if not todo:
        log("nothing to do", logf)
        return

    log(f"GPU={C.env_gpu()} torch={torch.__version__} model={args.model_tag} base={base} "
        f"adapter={adapter} n={len(rows)} sample={args.do_sample} seed={args.seed}", logf)
    t0 = time.time()
    model, tok = load_model(base, adapter, args.dtype)
    log(f"loaded in {time.time()-t0:.1f}s; mem={torch.cuda.max_memory_allocated()/2**30:.1f}GiB", logf)

    stats = {}
    for arm, p in todo:
        recs, el = run_arm(model, tok, rows, arm, A.ARMS[arm], args, p, logf)
        Path(str(p) + ".done").write_text(json.dumps({
            "rows": len(recs), "elapsed_sec": round(el, 1),
            "tokens": sum(r["gen_tokens"] for r in recs),
            "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
            "gpu": C.env_gpu(), "torch": torch.__version__,
            "gpu_name": torch.cuda.get_device_name(0),
        }, indent=2))
        stats[arm] = el
    log(f"ALL DONE {stats} peak_mem={torch.cuda.max_memory_allocated()/2**30:.1f}GiB", logf)


if __name__ == "__main__":
    main()
