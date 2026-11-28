#!/usr/bin/env python3
"""Exact upper-tail Euclidean-centroid permutation (technical module).

Enumerates every k-subset of n units. Never reads condition labels.
Statistic T = ||mean(group k) - mean(complement)||_2.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np


def t_from_idx(X: np.ndarray, idx_k: np.ndarray, n_k: int, n_comp: int, total: np.ndarray) -> float:
    s_k = X[idx_k].sum(axis=0)
    return float(np.linalg.norm(s_k / n_k - (total - s_k) / n_comp))


def t_from_mask(X: np.ndarray, mask: np.ndarray) -> float:
    return float(np.linalg.norm(X[mask].mean(axis=0) - X[~mask].mean(axis=0)))


def increment_combination(idx: np.ndarray, n: int, k: int) -> bool:
    """Advance idx in-place through combinations in lexicographic order.

    Returns False when the last combination has already been consumed.
    """
    for j in range(k - 1, -1, -1):
        if idx[j] != j + n - k:
            idx[j] += 1
            for jj in range(j + 1, k):
                idx[jj] = idx[jj - 1] + 1
            return True
    return False


def iter_combination_batches(n: int, k: int, batch_size: int):
    if k < 0 or k > n:
        raise ValueError(f"invalid (n,k)=({n},{k})")
    idx = np.arange(k, dtype=np.int16)
    buf = np.empty((batch_size, k), dtype=np.int16)
    i = 0
    while True:
        buf[i] = idx
        i += 1
        more = increment_combination(idx, n, k)
        if i == batch_size or not more:
            yield buf[:i]
            i = 0
            if not more:
                return


def batch_T(X: np.ndarray, idx: np.ndarray, n_k: int, n_comp: int, total: np.ndarray) -> np.ndarray:
    """idx shape (B, k) -> T shape (B,)."""
    s_k = np.zeros((idx.shape[0], X.shape[1]), dtype=np.float64)
    for j in range(idx.shape[1]):
        s_k += X[idx[:, j]]
    d = s_k / n_k - (total - s_k) / n_comp
    return np.sqrt(np.einsum("ij,ij->i", d, d))


def exact_upper_tail(
    X: np.ndarray,
    n_k: int,
    t_obs: float,
    batch_size: int = 8192,
    store_null: bool = True,
    progress_every: int = 10_000_000,
    progress_cb: Callable[[int, int], None] | None = None,
) -> dict:
    n = int(X.shape[0])
    n_comp = n - n_k
    n_alloc = math.comb(n, n_k)
    total = X.sum(axis=0)
    if store_null:
        null = np.empty(n_alloc, dtype=np.float32)
    else:
        null = None
    exceed = 0
    acc = 0
    sum_t = 0.0
    sum_t2 = 0.0
    t_min = np.inf
    t_max = -np.inf
    for idx in iter_combination_batches(n, n_k, batch_size):
        t = batch_T(X, idx, n_k, n_comp, total)
        b = int(t.shape[0])
        exceed += int(np.count_nonzero(t >= t_obs))
        sum_t += float(t.sum())
        sum_t2 += float(np.dot(t, t))
        t_min = min(t_min, float(t.min()))
        t_max = max(t_max, float(t.max()))
        if store_null:
            null[acc : acc + b] = t.astype(np.float32, copy=False)
        acc += b
        if progress_cb and acc % progress_every < batch_size:
            progress_cb(acc, n_alloc)
    if acc != n_alloc:
        raise RuntimeError(f"enumeration incomplete: {acc} != {n_alloc}")
    mean = sum_t / n_alloc
    var = sum_t2 / n_alloc - mean * mean
    sd = math.sqrt(max(var, 0.0))
    if store_null:
        median = float(np.median(null))
        q = np.quantile(null, [0.90, 0.95, 0.975, 0.99])
        n_lt = int(np.count_nonzero(null < t_obs))
        n_le = int(np.count_nonzero(null <= t_obs))
        percentile_rank = 100.0 * n_le / n_alloc
    else:
        median = float("nan")
        q = [float("nan")] * 4
        n_lt = None
        n_le = None
        percentile_rank = float("nan")
    p = exceed / n_alloc
    return {
        "n": n,
        "n_k": n_k,
        "n_complement": n_comp,
        "n_allocations": n_alloc,
        "method": "EXACT_ENUMERATION",
        "T_obs": float(t_obs),
        "exceedance_count": exceed,
        "p": float(p),
        "null_mean": float(mean),
        "null_sd": float(sd),
        "null_median": median,
        "null_p90": float(q[0]),
        "null_p95": float(q[1]),
        "null_p975": float(q[2]),
        "null_p99": float(q[3]),
        "null_min": float(t_min),
        "null_max": float(t_max),
        "n_perm_lt_Tobs": n_lt,
        "n_perm_le_Tobs": n_le,
        "percentile_rank": float(percentile_rank),
        "R_null": float(t_obs / median) if median and median > 0 else float("nan"),
        "null": null,
    }


def monte_carlo_upper_tail(
    X: np.ndarray,
    labels_k_mask: np.ndarray,
    t_obs: float,
    B: int,
    seed: int,
) -> dict:
    n = int(X.shape[0])
    n_k = int(labels_k_mask.sum())
    n_comp = n - n_k
    total = X.sum(axis=0)
    rng = np.random.default_rng(seed)
    null = np.empty(B, dtype=np.float64)
    for i in range(B):
        idx = rng.choice(n, size=n_k, replace=False)
        null[i] = t_from_idx(X, idx, n_k, n_comp, total)
    exceed = int(np.count_nonzero(null >= t_obs))
    p = (exceed + 1) / (B + 1)
    median = float(np.median(null))
    q = np.quantile(null, [0.90, 0.95, 0.975, 0.99])
    return {
        "n": n,
        "n_k": n_k,
        "n_complement": n_comp,
        "n_allocations_sampled": B,
        "method": "FROZEN_MONTE_CARLO_FALLBACK",
        "B": B,
        "seed": seed,
        "T_obs": float(t_obs),
        "exceedance_count": exceed,
        "p": float(p),
        "null_mean": float(null.mean()),
        "null_sd": float(null.std(ddof=1)),
        "null_median": median,
        "null_p90": float(q[0]),
        "null_p95": float(q[1]),
        "null_p975": float(q[2]),
        "null_p99": float(q[3]),
        "null_min": float(null.min()),
        "null_max": float(null.max()),
        "percentile_rank": float(100.0 * np.count_nonzero(null <= t_obs) / B),
        "R_null": float(t_obs / median) if median > 0 else float("nan"),
        "null": null,
    }
