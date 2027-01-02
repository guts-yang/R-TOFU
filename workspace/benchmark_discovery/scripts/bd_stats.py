"""Paired statistics: bootstrap (question- and author-clustered), McNemar,
permutation test, Holm correction, rank correlation."""
from __future__ import annotations

import math
import random
from collections import defaultdict

import numpy as np


def paired_bootstrap(a, b, n_boot=2000, seed=0, stat="mean_diff"):
    """a, b: aligned sequences of paired observations (None allowed -> dropped as a pair)."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    n = len(pairs)
    if n == 0:
        return {"n": 0, "point": float("nan"), "ci95": [float("nan")] * 2,
                "p_two_sided": float("nan")}
    xa = np.array([p[0] for p in pairs], dtype=float)
    xb = np.array([p[1] for p in pairs], dtype=float)
    d = xa - xb
    point = float(d.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"n": n, "point": point, "ci95": [float(lo), float(hi)],
            "p_two_sided": float(min(1.0, p)), "n_boot": n_boot}


def cluster_bootstrap(values, clusters, n_boot=2000, seed=0):
    """Bootstrap the mean of `values` resampling whole clusters (e.g. authors)."""
    by = defaultdict(list)
    for v, c in zip(values, clusters):
        if v is not None:
            by[c].append(v)
    keys = list(by)
    if not keys:
        return {"n_clusters": 0, "point": float("nan"), "ci95": [float("nan")] * 2}
    means = np.array([np.mean(by[k]) for k in keys])
    sizes = np.array([len(by[k]) for k in keys])
    point = float((means * sizes).sum() / sizes.sum())
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        sel = rng.integers(0, len(keys), size=len(keys))
        w = sizes[sel]
        boots[i] = (means[sel] * w).sum() / w.sum()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n_clusters": len(keys), "point": point,
            "ci95": [float(lo), float(hi)], "n_boot": n_boot}


def paired_cluster_bootstrap(a, b, clusters, n_boot=2000, seed=0):
    """Paired difference of means, resampling whole clusters."""
    by = defaultdict(list)
    for x, y, c in zip(a, b, clusters):
        if x is not None and y is not None:
            by[c].append((x, y))
    keys = list(by)
    if not keys:
        return {"n_clusters": 0, "point": float("nan"), "ci95": [float("nan")] * 2}
    means = np.array([np.mean([p[0] - p[1] for p in by[k]]) for k in keys])
    sizes = np.array([len(by[k]) for k in keys])
    point = float((means * sizes).sum() / sizes.sum())
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        sel = rng.integers(0, len(keys), size=len(keys))
        w = sizes[sel]
        boots[i] = (means[sel] * w).sum() / w.sum()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"n_clusters": len(keys), "point": point,
            "ci95": [float(lo), float(hi)], "p_two_sided": float(min(1.0, p)),
            "n_boot": n_boot}


def mcnemar_exact(b, c):
    """Exact binomial McNemar on discordant counts (b: a=1,b=0 ; c: a=0,b=1)."""
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p": 1.0}
    k = min(b, c)
    # two-sided exact binomial with p=0.5
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return {"b": b, "c": c, "p": min(1.0, 2 * tail)}


def mcnemar_from_pairs(a, b):
    bb = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    cc = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    return mcnemar_exact(bb, cc)


def permutation_test(a, b, n_perm=5000, seed=0):
    """Paired sign-flip permutation test on the mean difference."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    n = len(pairs)
    if n == 0:
        return {"n": 0, "point": float("nan"), "p": float("nan")}
    d = np.array([p[0] - p[1] for p in pairs], dtype=float)
    point = float(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    perm = (signs * d).mean(axis=1)
    p = (np.sum(np.abs(perm) >= abs(point)) + 1) / (n_perm + 1)
    return {"n": n, "point": point, "p": float(p), "n_perm": n_perm}


def holm(pvals):
    """Holm-Bonferroni step-down. Returns adjusted p-values in input order."""
    items = sorted(enumerate(pvals), key=lambda kv: kv[1])
    m = len(items)
    adj = [0.0] * m
    running = 0.0
    for rank, (i, p) in enumerate(items):
        val = min(1.0, p * (m - rank))
        running = max(running, val)
        adj[i] = running
    return adj


def bootstrap_rank_ci(score_fn, items, n_boot=2000, seed=0):
    """Bootstrap rank distribution. score_fn(resample_indices) -> {name: score}."""
    rng = np.random.default_rng(seed)
    n = len(items)
    ranks = defaultdict(list)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sc = score_fn(idx)
        order = sorted(sc, key=lambda k: sc[k])
        for r, k in enumerate(order):
            ranks[k].append(r + 1)
    out = {}
    for k, v in ranks.items():
        out[k] = {"mean_rank": float(np.mean(v)),
                  "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
    return out
