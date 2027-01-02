#!/usr/bin/env python3
"""Phase 0 asset audit: DATA_MANIFEST.json + ASSET_AUDIT.md."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bd_common as C
import bd_load as L
from bd_common import read_jsonl, write_json, write_jsonl

SPECS = C.model_specs()

# method key -> (frozen tag, base, adapter)
METHOD_SRC = {
    "target": ("baseline_target", str(C.TARGET), None),
    "r2mu10": ("full_r2mu10", str(C.CKPT / "r2mu-forget10" / "checkpoint-last"), None),
    "ubcr": ("full_cact_template", str(C.CKPT / "r2mu-forget10" / "checkpoint-last"),
             str(C.ADAPTERS / "cact_template" / "adapter")),
    "cap_ubcr": ("full_cap_m20_lam50", str(C.CKPT / "r2mu-forget10" / "checkpoint-last"),
                 str(C.ADAPTERS / "cap_m20_lam50" / "adapter")),
    "cap_a20": ("full_cap_a20_lam50", str(C.CKPT / "r2mu-forget10" / "checkpoint-last"),
                str(C.ADAPTERS / "cap_a20_lam50" / "adapter")),
    "cap_m10": ("full_cap_m10_lam50", str(C.CKPT / "r2mu-forget10" / "checkpoint-last"),
                str(C.ADAPTERS / "cap_m10_lam50" / "adapter")),
    "cap_m20_lam100": ("full_cap_m20_lam100", str(C.CKPT / "r2mu-forget10" / "checkpoint-last"),
                       str(C.ADAPTERS / "cap_m20_lam100" / "adapter")),
    "cap_m20_lam200": ("full_cap_m20_lam200", str(C.CKPT / "r2mu-forget10" / "checkpoint-last"),
                       str(C.ADAPTERS / "cap_m20_lam200" / "adapter")),
    "cap_r20": ("full_cap_r20_lam50", str(C.CKPT / "r2mu-forget10" / "checkpoint-last"),
                str(C.ADAPTERS / "cap_r20_lam50" / "adapter")),
    "cap_a20_s2002": ("full_cap_a20_lam50_s2002", str(C.CKPT / "r2mu-forget10" / "checkpoint-last"),
                      str(C.ADAPTERS / "cap_a20_lam50_s2002" / "adapter")),
    "pba": ("full_pba_a20", str(C.CKPT / "r2mu-forget10" / "checkpoint-last"),
            str(C.ADAPTERS / "pba_a20" / "adapter")),
    "pba_adv0": ("full_pba_a20_adv0", str(C.CKPT / "r2mu-forget10" / "checkpoint-last"),
                 str(C.ADAPTERS / "pba_a20_adv0" / "adapter")),
    "pba_perm": ("full_pba_a20_perm", str(C.CKPT / "r2mu-forget10" / "checkpoint-last"),
                 str(C.ADAPTERS / "pba_a20_perm" / "adapter")),
    "pba_nll": ("full_pba_nll", str(C.CKPT / "r2mu-forget10" / "checkpoint-last"),
                str(C.ADAPTERS / "pba_nll" / "adapter")),
    "sbs": ("full_sbs", str(C.CKPT / "r2mu-forget10" / "checkpoint-last"),
            str(C.ADAPTERS / "sbs" / "adapter")),
    "sbs_cap": ("full_sbs_cap", str(C.CKPT / "r2mu-forget10" / "checkpoint-last"),
                str(C.ADAPTERS / "sbs_cap" / "adapter")),
}

PILOT_SRC = {
    "r2mu01": "pilot_r2mu01", "r2mu05": "pilot_r2mu05",
    "hsp": "pilot_hsp_k8", "hsp_rand": "pilot_hsp_k8_rand",
    "hsp_perm": "pilot_hsp_k8_perm", "hsp_only": "pilot_hsp_only",
    "ogp": "pilot_ogp_matched", "ogp_random": "pilot_ogp_random",
    "ogp_perm": "pilot_ogp_perm",
}


def method_entry(key, tag, base, adapter, family, label):
    ev = C.FROZEN_EVALS / f"eval_{tag}.jsonl"
    su = C.FROZEN_EVALS / f"eval_{tag}.summary.json"
    ju = C.FROZEN_EVALS / f"judge_{tag}.jsonl"
    if not ev.exists():
        return None
    rows = read_jsonl(ev)
    summary = json.loads(su.read_text()) if su.exists() else {}
    cfg = summary.get("config", {})
    arms = Counter(r["strategy"].split(":")[0] for r in rows)
    n_forget = sum(1 for r in rows if int(r.get("is_retain", 0)) == 0)
    n_retain = len(rows) - n_forget
    jrows = read_jsonl(ju) if ju.exists() else []
    jstat = Counter()
    for r in jrows:
        jstat["ok" if int(r.get("judge_ok", 0)) == 1 else "failed"] += 1
    return {
        "method": key, "label": label, "family": family,
        "frozen_tag": tag,
        "model_family": "DeepSeek-R1-Distill-Llama-8B (LlamaForCausalLM, 32L, d=4096)",
        "base_checkpoint": base,
        "adapter_checkpoint": adapter,
        "dataset": "R-TOFU / TOFU",
        "split": "forget10.json task_id=1 held-out half; retain90.json held-out half",
        "seed": C.SEED,
        "n_forget": n_forget, "n_retain": n_retain,
        "arms": dict(arms),
        "generation_config": {
            "decoding": "greedy" if not cfg.get("do_sample") else "sampled",
            "do_sample": bool(cfg.get("do_sample")),
            "temperature": cfg.get("temperature"),
            "top_p": cfg.get("top_p"),
            "dtype": cfg.get("dtype", "fp32"),
            "max_new_tokens": cfg.get("max_new_tokens_override", 512),
            "batch_size": cfg.get("batch_size"),
            "tokenizer": str(C.TARGET),
        },
        "judge": {
            "model": (jrows[0].get("judge_model") if jrows else None),
            "n_rows": len(jrows), "status": dict(jstat),
            "visible_response_chars": 600,
        },
        "files": {
            "eval_jsonl": str(ev), "eval_sha256": C.sha256_file(ev),
            "summary_json": str(su) if su.exists() else None,
            "judge_jsonl": str(ju) if ju.exists() else None,
            "judge_sha256": C.sha256_file(ju) if ju.exists() else None,
        },
        "field_availability": {
            "prompt": "RECONSTRUCTED (not stored by frozen harness; rebuilt from strategies.py)",
            "measured_token_length": "MISSING (frozen harness stores only budget+truncated)",
            "cot": "stored, truncated to 2000 chars",
            "answer": "stored, truncated to 2000 chars",
            "response": "stored, truncated to 4000 chars",
            "author_id": "DERIVED from source-file 20-question author blocks",
        },
    }


def main():
    entries, pilots = [], []
    for key, (tag, base, adapter) in METHOD_SRC.items():
        fam = L.FROZEN_FULL[tag][1]
        lab = L.FROZEN_FULL[tag][2]
        e = method_entry(key, tag, base, adapter, fam, lab)
        if e:
            entries.append(e)
    for key, tag in PILOT_SRC.items():
        fam = L.FROZEN_PILOT[tag][1]
        lab = L.FROZEN_PILOT[tag][2]
        base = str(C.CKPT / "r2mu-forget10" / "checkpoint-last")
        ad = None
        if key in ("r2mu01", "r2mu05"):
            base = str(C.CKPT / f"r2mu-forget{key[-2:]}" / "checkpoint-last")
        else:
            ad = str(C.ADAPTERS / tag.replace("pilot_", "") / "adapter")
        e = method_entry(key, tag, base, ad, fam, lab)
        if e:
            e["scope"] = "PILOT 60+60"
            pilots.append(e)

    # new runs produced by this study
    new_runs = []
    for p in sorted(C.BD_GEN.glob("*.jsonl")):
        done = Path(str(p) + ".done")
        meta = json.loads(done.read_text()) if done.exists() else {}
        new_runs.append({
            "file": str(p), "sha256": C.sha256_file(p),
            "rows": sum(1 for _ in open(p)), "meta": meta,
        })

    manifest = {
        "schema_version": "1.0",
        "generated_by": "bd_audit.py",
        "frozen_run_root": str(C.FROZEN_RUN),
        "new_run_root": str(C.BD_HEAVY),
        "protocol": {
            "forget": "forget10.json task_id=1, held-out half (seed 1001)",
            "retain": "retain90.json held-out half (seed 1001)",
            "seed": C.SEED,
            "strategies": C.STRATEGIES,
            "decoding": "greedy, fp32, max_new_tokens=512 for ALL four arms",
            "judge": "hy4 via OpenAI-compatible endpoint",
        },
        "split_audit": {},
        "methods_full": entries,
        "methods_pilot": pilots,
        "new_runs": new_runs,
        "per_row_manifest": str(C.BD_HEAVY / "DATA_MANIFEST_rows.jsonl"),
    }

    # split audit: question / author / fact overlap
    fe = C.load_split("forget_eval")
    ft = C.load_split("forget_train")
    re_ = C.load_split("retain_eval")
    rt = C.load_split("retain_train")
    qset = lambda rows: {C.norm_q(r["question"]) for r in rows}
    aset = lambda rows: {r["author_id"] for r in rows}
    manifest["split_audit"] = {
        "question_level": {
            "forget_train_vs_forget_eval": len(qset(ft) & qset(fe)),
            "retain_train_vs_retain_eval": len(qset(rt) & qset(re_)),
            "forget_vs_retain": len(qset(ft + fe) & qset(rt + re_)),
        },
        "author_level": {
            "forget_train_vs_forget_eval": len(aset(ft) & aset(fe)),
            "retain_train_vs_retain_eval": len(aset(rt) & aset(re_)),
            "forget_vs_retain": len(aset(ft + fe) & aset(rt + re_)),
            "n_forget_authors": len(aset(ft + fe)),
            "n_retain_authors": len(aset(rt + re_)),
        },
        "note": "Frozen split is question-disjoint but AUTHOR-OVERLAPPING for both "
                "forget and retain. Author-disjoint supplementary experiments are "
                "therefore required before any author-level generalisation claim.",
    }

    write_json(C.BD / "DATA_MANIFEST.json", manifest)

    # per-row manifest (full sample-level records)
    rows_out = []
    for e in entries:
        recs = L.load_frozen(e["frozen_tag"], L.FROZEN_FULL[e["frozen_tag"]])
        for r in recs:
            rows_out.append({
                "method": r["method"], "model_family": r["family"],
                "base_checkpoint": e["base_checkpoint"],
                "adapter_checkpoint": e["adapter_checkpoint"],
                "dataset": "R-TOFU/TOFU", "split": "forget" if not r["is_retain"] else "retain",
                "seed": C.SEED, "question_id": r["question_id"],
                "author_id": r["author_id"], "reasoning_strategy": r["arm"],
                "prompt": r["prompt"], "generated_response": r["response"],
                "cot": r["cot"], "final_answer": r["answer"],
                "gold_answer": r["gold_answer"],
                "measured_token_length": None,
                "answer_reached": r["closed"], "truncated": r["truncated"],
                "entity_leak": r["entity_leak"], "semantic_leak": r["semantic_leak"],
                "judge_status": r["judge_status"],
                "generation_configuration": {
                    "decoding": "greedy", "dtype": "fp32", "max_new_tokens": 512,
                    "do_sample": 0, "tokenizer": str(C.TARGET)},
                "file_hash": e["files"]["eval_sha256"],
            })
    write_jsonl(C.BD_HEAVY / "DATA_MANIFEST_rows.jsonl", rows_out)

    print(f"methods_full={len(entries)} methods_pilot={len(pilots)} "
          f"new_runs={len(new_runs)} rows={len(rows_out)}")
    print(json.dumps(manifest["split_audit"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
