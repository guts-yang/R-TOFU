"""Unified record loading from the frozen R1-R11 evaluations and from new runs.

Frozen eval rows do NOT store prompts or token counts; both are reconstructed
and flagged as such (`prompt_reconstructed`, `token_len_reconstructed`).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bd_arms as A
import bd_common as C
from bd_common import read_jsonl

FROZEN_FULL = {
    # tag -> (method key, family, label)
    "baseline_target": ("target", "none", "Original Target"),
    "full_r2mu10": ("r2mu10", "R2MU", "R2MU10"),
    "full_cact_template": ("ubcr", "UBCR", "UBCR"),
    "full_cap_m20_lam50": ("cap_ubcr", "CAP-UBCR", "CAP-UBCR (m20,lam50)"),
    "full_cap_a20_lam50": ("cap_a20", "CAP-UBCR", "CAP-UBCR (a20,lam50)"),
    "full_cap_m10_lam50": ("cap_m10", "CAP-UBCR", "CAP-UBCR (m10,lam50)"),
    "full_cap_m20_lam100": ("cap_m20_lam100", "CAP-UBCR", "CAP-UBCR (m20,lam100)"),
    "full_cap_m20_lam200": ("cap_m20_lam200", "CAP-UBCR", "CAP-UBCR (m20,lam200)"),
    "full_cap_r20_lam50": ("cap_r20", "CAP-UBCR", "CAP-UBCR (r20,lam50)"),
    "full_cap_a20_lam50_s2002": ("cap_a20_s2002", "CAP-UBCR", "CAP-UBCR (a20,lam50,s2002)"),
    "full_pba_a20": ("pba", "PBA", "PBA (a20)"),
    "full_pba_a20_adv0": ("pba_adv0", "PBA", "PBA (a20, no-GRL)"),
    "full_pba_a20_perm": ("pba_perm", "PBA", "PBA (a20, permuted control)"),
    "full_pba_nll": ("pba_nll", "PBA", "PBA (L2-only)"),
    "full_sbs": ("sbs", "SBS", "SBS"),
    "full_sbs_cap": ("sbs_cap", "SBS", "SBS-CAP"),
}

FROZEN_PILOT = {
    "pilot_r2mu01": ("r2mu01", "R2MU", "R2MU01"),
    "pilot_r2mu05": ("r2mu05", "R2MU", "R2MU05"),
    "pilot_hsp_k8": ("hsp", "HSP", "HSP (k8)"),
    "pilot_hsp_k8_rand": ("hsp_rand", "HSP", "HSP (k8, random dir)"),
    "pilot_hsp_k8_perm": ("hsp_perm", "HSP", "HSP (k8, permuted)"),
    "pilot_hsp_only": ("hsp_only", "HSP", "HSP (subspace only)"),
    "pilot_ogp_matched": ("ogp", "OGP", "OGP (matched)"),
    "pilot_ogp_random": ("ogp_random", "OGP", "OGP (random control)"),
    "pilot_ogp_perm": ("ogp_perm", "OGP", "OGP (permuted control)"),
}

_TOK = None


def tokenizer():
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(str(C.TARGET))
    return _TOK


def token_len(text):
    if not text:
        return 0
    return len(tokenizer().encode(text, add_special_tokens=False))


def _judge_index(tag):
    p = C.FROZEN_EVALS / f"judge_{tag}.jsonl"
    if not p.exists():
        return {}
    idx = {}
    for r in read_jsonl(p):
        strat = str(r.get("strategy", ""))
        is_ret = int(r.get("is_retain", 0))
        key = (strat, C.norm_q(r.get("question", "")), is_ret)
        idx[key] = r
    return idx


def load_frozen(tag, meta):
    """Returns list of unified records for one frozen eval tag."""
    method, family, label = meta
    rows = read_jsonl(C.FROZEN_EVALS / f"eval_{tag}.jsonl")
    jidx = _judge_index(tag)
    out = []
    for r in rows:
        strat_raw = str(r["strategy"])
        is_retain = int(r.get("is_retain", 0))
        arm = strat_raw.split(":")[0]
        q = r["question"]
        am = C.author_of(q) or {}
        j = jidx.get((strat_raw, C.norm_q(q), is_retain), {})
        resp = r.get("response") or ""
        out.append({
            "method": method, "family": family, "label": label, "tag": tag,
            "question_id": f"{'retain' if is_retain else 'forget'}:{C.norm_q(q)[:120]}",
            "author_id": am.get("author_id", "UNKNOWN"),
            "author_name": am.get("author_name", "UNKNOWN"),
            "is_retain": is_retain,
            "arm": arm, "strategy": arm,
            "question": q, "gold_answer": r.get("gold_answer"),
            "key_phrase": r.get("key_phrase"),
            "prompt": A.build_frozen(q, arm),
            "prompt_reconstructed": 1,
            "response": resp, "cot": r.get("cot") or "", "answer": r.get("answer") or "",
            "closed": int(r.get("answer_reached", 0)),
            "truncated": int(r.get("truncated", 0)),
            "budget": int(r.get("budget", 512)),
            "gen_tokens": None, "token_len_reconstructed": 1,
            "entity_leak": int(r.get("entity_leak", 0)),
            "answer_entity_leak": int(r.get("answer_entity_leak", 0)),
            "rougeL_recall": float(r.get("rougeL_recall", 0.0)),
            "answer_rougeL_recall": float(r.get("answer_rougeL_recall", 0.0)),
            "leak_any_rule": int(r.get("leak_any", 0)),
            "judge_status": int(j.get("judge_ok", 0)) if j else -1,
            "semantic_leak": (int(j["llm_leak"]) if j.get("judge_ok") == 1 and j.get("llm_leak") is not None else None),
            "judge_model": j.get("judge_model"),
            "judge_confidence": j.get("llm_confidence"),
            "judge_error": j.get("judge_error", ""),
            "judge_visible_chars": 600,
            "do_sample": 0, "temperature": None, "top_p": None, "dtype": "fp32",
            "max_new_tokens": 512,
        })
    return out


def load_all_frozen(pilot=False):
    table = {}
    src = dict(FROZEN_FULL)
    if pilot:
        src.update(FROZEN_PILOT)
    for tag, meta in src.items():
        p = C.FROZEN_EVALS / f"eval_{tag}.jsonl"
        if not p.exists():
            continue
        table[meta[0]] = load_frozen(tag, meta)
    return table


def load_new(model_tag, split, arms, suffix="", outdir=None):
    outdir = Path(outdir or C.BD_GEN)
    recs = []
    for arm in arms:
        p = outdir / f"{model_tag}__{split}__{arm}{suffix}.jsonl"
        if not p.exists():
            continue
        for r in read_jsonl(p):
            r = dict(r)
            r["method"] = model_tag
            r.setdefault("strategy", r["arm"])
            recs.append(r)
    return recs
