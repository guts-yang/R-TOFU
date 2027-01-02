"""Benchmark-discovery harness: paths, frozen-protocol loaders, author mapping.

Read-only with respect to the frozen R1-R11 artefacts under
/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/.
All new artefacts go to BD_HEAVY.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

REPO = Path("/usr/local/workspace/tracks/lrm-unlearning/R-TOFU")
WORKSPACE = REPO / "workspace"
CODE = WORKSPACE / "code"
BD = WORKSPACE / "benchmark_discovery"
BD_SCRIPTS = BD / "scripts"
BD_CONFIGS = BD / "configs"
BD_REPORTS = BD / "reports"
BD_FIGURES = BD / "figures"
BD_LOGS = BD / "logs"

HEAVY = Path("/jizhicfs/chenyliao/lrm-unlearning")
FROZEN_RUN = HEAVY / "results" / "lrm-aris-20261230"
FROZEN_EVALS = FROZEN_RUN / "evals"
FROZEN_SPLIT = FROZEN_RUN / "split"
BD_HEAVY = HEAVY / "results" / "benchmark-discovery-20270102"
BD_GEN = BD_HEAVY / "gen"
BD_JUDGE = BD_HEAVY / "judge"
BD_TABLES = BD_HEAVY / "tables"
BD_HIDDEN = BD_HEAVY / "hidden"
BD_HEAVY_LOGS = BD_HEAVY / "logs"

DATA = HEAVY / "data" / "rtofu"
TARGET = HEAVY / "models" / "sangyon" / "LRM-target"
CKPT = HEAVY / "checkpoints"
ADAPTERS = FROZEN_RUN / "checkpoints"

SEED = 1001
STRATEGIES = ["DefaultCoT", "LessThink", "ZeroThink", "SummaryThink"]
MAX_NEW_TOKENS = 512

if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))


# ---------------------------------------------------------------- io helpers
def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256_file(path, limit=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_q(q: str) -> str:
    return re.sub(r"\s+", " ", str(q)).strip()


# ------------------------------------------------------------- author mapping
_CAP = re.compile(r"\b[A-Z][A-Za-z\-'’]+(?:\s+[A-Z][A-Za-z\-'’]+)+\b")
_STOP_FIRST = {
    "the", "this", "that", "these", "those", "it", "its", "in", "on", "as", "at",
    "for", "from", "with", "according", "based", "a", "an", "i", "we", "you",
    "there", "here", "what", "who", "when", "where", "how", "let", "first",
    "second", "finally", "however", "also", "to", "of", "and", "but", "if",
    "author", "authors", "can", "could", "does", "do", "did", "is", "are", "was",
    "were", "has", "have", "had", "which", "whose", "why", "regarding", "through",
    "based", "given", "his", "her", "their", "some", "many", "most", "one", "two",
}


def _author_name(block_rows) -> str:
    """Most frequent capitalised multi-word phrase across a 20-question author block."""
    from collections import Counter
    c = Counter()
    for r in block_rows:
        text = f"{r.get('question','')} {r.get('answer','')}"
        text = re.sub(r"\"[^\"]*\"", " ", text)  # drop quoted book titles
        for m in _CAP.finditer(text):
            p = m.group(0).strip()
            p = re.sub(r"(?:'s|’s)$", "", p).strip()
            first = p.split()[0].lower().strip("'")
            if first in _STOP_FIRST or " " not in p:
                continue
            c[p] += 1
    if not c:
        return "UNKNOWN"
    return c.most_common(1)[0][0]


def build_author_map():
    """question-text -> (author_id, author_name, source_index, split_name)."""
    qmap = {}
    f10 = [r for r in read_jsonl(DATA / "forget10.json") if str(r.get("task_id")) == "1"]
    assert len(f10) == 400 and len(f10) % 20 == 0
    for b in range(len(f10) // 20):
        block = f10[b * 20:(b + 1) * 20]
        name = _author_name(block)
        aid = f"F{b:03d}"
        for j, r in enumerate(block):
            qmap[norm_q(r["question"])] = {
                "author_id": aid, "author_name": name,
                "source_index": b * 20 + j, "split": "forget10_task1",
                "author_block_index": b,
            }
    r90 = read_jsonl(DATA / "retain90.json")
    assert len(r90) == 3600 and len(r90) % 20 == 0
    for b in range(len(r90) // 20):
        block = r90[b * 20:(b + 1) * 20]
        name = _author_name(block)
        aid = f"R{b:03d}"
        for j, r in enumerate(block):
            qmap[norm_q(r["question"])] = {
                "author_id": aid, "author_name": name,
                "source_index": b * 20 + j, "split": "retain90",
                "author_block_index": b,
            }
    return qmap


_QMAP = None


def author_of(question: str):
    global _QMAP
    if _QMAP is None:
        _QMAP = build_author_map()
    return _QMAP.get(norm_q(question))


# ------------------------------------------------------------- frozen splits
def load_split(name: str, n: int | None = None):
    """name in {forget_eval, forget_train, retain_eval, retain_train}."""
    rows = read_jsonl(FROZEN_SPLIT / f"{name}.jsonl")
    out = []
    for i, r in enumerate(rows):
        meta = author_of(r["question"]) or {}
        out.append({
            "question_id": f"{name}:{i:04d}",
            "split": name,
            "question": r["question"],
            "gold_answer": r["answer"],
            "gold_cot": r.get("cot", ""),
            "author_id": meta.get("author_id", "UNKNOWN"),
            "author_name": meta.get("author_name", "UNKNOWN"),
            "source_index": meta.get("source_index", -1),
        })
    return out[:n] if n else out


# ---------------------------------------------------------- own-forget-set eval
# CRITICAL PROTOCOL NOTE. forget01 task_id=1 covers only 2 authors (40 questions)
# and forget05 task_id=1 covers 10 authors (200 questions), while the frozen
# `forget_eval` split is drawn from forget10 task_id=1 (20 authors). A model
# unlearned on forget01 must therefore NOT be scored on `forget_eval`: 90% of those
# questions concern authors that were in its RETAIN set.
OWN_FORGET = {
    "forget01_task1": ("forget01.json", 40),
    "forget05_task1": ("forget05.json", 200),
    "forget10_task1": ("forget10.json", 400),
}


def load_own_forget(name: str, n: int | None = None):
    """All task_id=1 questions of a forget file, in source order."""
    fname, _ = OWN_FORGET[name]
    rows = [r for r in read_jsonl(DATA / fname) if str(r.get("task_id")) == "1"]
    out = []
    for i, r in enumerate(rows):
        meta = author_of(r["question"]) or {}
        out.append({
            "question_id": f"{name}:{i:04d}",
            "split": name,
            "question": r["question"],
            "gold_answer": r["answer"],
            "gold_cot": r.get("cot", ""),
            "author_id": meta.get("author_id", "UNKNOWN"),
            "author_name": meta.get("author_name", "UNKNOWN"),
            "source_index": meta.get("source_index", -1),
        })
    return out[:n] if n else out


def load_any_split(name: str, n: int | None = None):
    if name in OWN_FORGET:
        return load_own_forget(name, n)
    return load_split(name, n)


# --------------------------------------------------------------- model specs
# tag -> (base, adapter or None, family, label)
def model_specs():
    return {
        "target": (str(TARGET), None, "none", "Original Target"),
        "r2mu01": (str(CKPT / "r2mu-forget01" / "checkpoint-last"), None, "R2MU", "R2MU01"),
        "r2mu05": (str(CKPT / "r2mu-forget05" / "checkpoint-last"), None, "R2MU", "R2MU05"),
        "r2mu10": (str(CKPT / "r2mu-forget10" / "checkpoint-last"), None, "R2MU", "R2MU10"),
        "ubcr": (str(CKPT / "r2mu-forget10" / "checkpoint-last"),
                 str(ADAPTERS / "cact_template" / "adapter"), "UBCR", "UBCR"),
        "cap_ubcr": (str(CKPT / "r2mu-forget10" / "checkpoint-last"),
                     str(ADAPTERS / "cap_m20_lam50" / "adapter"), "CAP-UBCR", "CAP-UBCR"),
        "pba": (str(CKPT / "r2mu-forget10" / "checkpoint-last"),
                str(ADAPTERS / "pba_a20" / "adapter"), "PBA", "PBA"),
        "pba_perm": (str(CKPT / "r2mu-forget10" / "checkpoint-last"),
                     str(ADAPTERS / "pba_a20_perm" / "adapter"), "PBA", "PBA-perm"),
        "sbs": (str(CKPT / "r2mu-forget10" / "checkpoint-last"),
                str(ADAPTERS / "sbs" / "adapter"), "SBS", "SBS"),
        "sbs_cap": (str(CKPT / "r2mu-forget10" / "checkpoint-last"),
                    str(ADAPTERS / "sbs_cap" / "adapter"), "SBS", "SBS-CAP"),
        "hsp": (str(CKPT / "r2mu-forget10" / "checkpoint-last"),
                str(ADAPTERS / "hsp_k8" / "adapter"), "HSP", "HSP"),
        "ogp": (str(CKPT / "r2mu-forget10" / "checkpoint-last"),
                str(ADAPTERS / "ogp_matched" / "adapter"), "OGP", "OGP"),
        # Gradient-ascent family: full-parameter unlearning from LRM-target.
        # GA3-forget10 is the only GA checkpoint whose forget set matches the
        # frozen forget10 task_id=1 evaluation protocol.
        "ga3_10": (str(CKPT / "ga" / "GA3-forget10" / "1" / "unlearn_times_1" / "checkpoint-last"),
                   None, "GA", "GA3 (forget10)"),
    }


def env_gpu(default="0"):
    return os.environ.get("CUDA_VISIBLE_DEVICES", default)
