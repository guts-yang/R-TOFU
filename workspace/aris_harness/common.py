"""Frozen ARIS LRM track harness: single source of path/split protocol."""
import json
import random
import sys
from pathlib import Path

REPO = Path("/usr/local/workspace/tracks/lrm-unlearning/R-TOFU")
WORKSPACE = REPO / "workspace"
CODE = WORKSPACE / "code"
HEAVY = Path("/jizhicfs/chenyliao/lrm-unlearning")
RUN_ID = "lrm-aris-20261230"
RUN_ROOT = HEAVY / "results" / RUN_ID
RESULTS = RUN_ROOT / "evals"
SPLIT_DIR = RUN_ROOT / "split"
LOG_DIR = RUN_ROOT / "logs"
CKPT_DIR = RUN_ROOT / "checkpoints"
SEED = 1001
DATA = HEAVY / "data" / "rtofu"
TARGET = HEAVY / "models" / "sangyon" / "LRM-target"
STRATEGIES = "DefaultCoT,LessThink,ZeroThink,SummaryThink"


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def freeze_split():
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    f10 = [r for r in read_jsonl(DATA / "forget10.json") if str(r.get("task_id")) == "1"]
    r90 = read_jsonl(DATA / "retain90.json")
    rng = random.Random(SEED)
    f = list(f10)
    rng.shuffle(f)
    r = list(r90)
    rng.shuffle(r)

    f_train, f_eval = f[:200], f[200:400]
    r_train, r_eval = r[:200], r[200:400]

    q = lambda rows: {str(x["question"]).strip() for x in rows}
    assert len(f_train) == 200 and len(f_eval) == 200
    assert len(r_train) == 200 and len(r_eval) == 200
    assert not (q(f_train) & q(f_eval)), "forget train/eval overlap"
    assert not (q(r_train) & q(r_eval)), "retain train/eval overlap"
    assert not (q(f_train + f_eval) & q(r_train + r_eval)), "forget/retain overlap"

    for name, rows in [
        ("forget_train.jsonl", f_train), ("forget_eval.jsonl", f_eval),
        ("retain_train.jsonl", r_train), ("retain_eval.jsonl", r_eval),
    ]:
        write_jsonl(SPLIT_DIR / name, rows)

    manifest = {
        "run_id": RUN_ID,
        "seed": SEED,
        "base": str(TARGET),
        "forget_source": str(DATA / "forget10.json"),
        "forget_task_id": "1",
        "retain_source": str(DATA / "retain90.json"),
        "counts": {"forget_train": 200, "forget_eval": 200,
                   "retain_train": 200, "retain_eval": 200},
        "question_overlap": {
            "forget_train_vs_forget_eval": 0,
            "retain_train_vs_retain_eval": 0,
            "forget_vs_retain": 0,
        },
        "utility_probes": ["real_authors_perturbed.json", "world_facts_perturbed.json"],
    }
    (SPLIT_DIR / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def use_frozen_paths():
    """Point the legacy workspace code at the frozen run's result directory."""
    if str(CODE) not in sys.path:
        sys.path.insert(0, str(CODE))
    import paths
    paths.RESULTS = RESULTS
    paths.LOGS = LOG_DIR
    paths.ensure_dirs = lambda: (RESULTS.mkdir(parents=True, exist_ok=True),
                                 LOG_DIR.mkdir(parents=True, exist_ok=True))
    return paths
