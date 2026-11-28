#!/usr/bin/env python3
"""Reliability metrics for the SRL pilot. No row dropping. No silent coercion."""

from __future__ import annotations

import math
from collections import Counter

RAW_MIN = 0.80
KAPPA_MIN = 0.75
ALPHA_MIN = 0.75
RARE_SUPPORT_MIN = 8
REQUIRED_N = 100

KAPPA_UNDEFINED_REASON = "1-p_e=0; Cohen's kappa is undefined under a single-class label distribution"
ALPHA_UNDEFINED_REASON = "D_e=0; Krippendorff's alpha is non-identifiable with no observed category variation"


def finite(x: float) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(float(x))


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa. Returns NaN when 1-p_e=0. Never substitutes 1.0 or 0.0."""
    n = len(a)
    if n == 0:
        return float("nan")
    p0 = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    keys = set(ca) | set(cb)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in keys)
    if math.isclose(1 - pe, 0.0):
        return float("nan")
    return (p0 - pe) / (1 - pe)


def krippendorff_alpha_nominal(a: list[str], b: list[str]) -> float:
    """Two-coder NOMINAL Krippendorff's alpha.

    Distance is 0 if labels match, 1 otherwise.
    Do = disagreeing item-pairs / n
    De = chance disagreement from the pooled category margins
         sum_c n_c * (N - n_c) / (N * (N - 1)), N = 2n

    Returns NaN when De=0 (no category variation). Never substitutes 1.0 or 0.0.
    """
    n = len(a)
    if n == 0:
        return float("nan")
    n_val = 2 * n
    counts = Counter(a) + Counter(b)
    do = sum(x != y for x, y in zip(a, b)) / n
    denom = n_val * (n_val - 1)
    if denom <= 0:
        return float("nan")
    de = sum(counts[c] * (n_val - counts[c]) for c in counts) / denom
    if math.isclose(de, 0.0):
        return float("nan")
    return 1.0 - (do / de)


def positive_agreement(a: list[str], b: list[str], cat: str) -> float:
    """Category-specific positive agreement.

    PA(c)=2*n11/(n_A(c)+n_B(c))=2*n11/(2*n11+n10+n01).

    This is the symmetric Dice agreement coefficient. It is numerically
    equivalent to binary F1 under an arbitrary reference-coder orientation,
    but here neither coder is treated as ground truth and the statistic is
    interpreted strictly as inter-rater positive agreement.

    Do not interpret it as predictive-model precision/recall performance.
    """
    n11 = sum(x == cat and y == cat for x, y in zip(a, b))
    n_a = sum(x == cat for x in a)
    n_b = sum(y == cat for y in b)
    if n_a + n_b == 0:
        return float("nan")
    return (2 * n11) / (n_a + n_b)


def category_support_union(a: list[str], b: list[str], cat: str) -> int:
    """Unique items where coder A OR coder B assigns cat as PRIMARY."""
    return sum(x == cat or y == cat for x, y in zip(a, b))


def category_cells(a: list[str], b: list[str], cat: str) -> dict[str, float]:
    n_a = sum(x == cat for x in a)
    n_b = sum(y == cat for y in b)
    n_both = sum(x == cat and y == cat for x, y in zip(a, b))
    n_union = sum(x == cat or y == cat for x, y in zip(a, b))
    return {
        "n_A": n_a,
        "n_B": n_b,
        "n_both": n_both,
        "n_union": n_union,
        "positive_agreement": positive_agreement(a, b, cat),
    }


def is_degenerate_label_distribution(a: list[str], b: list[str]) -> bool:
    return len(set(a) | set(b)) <= 1


def gate_pass(raw: float, kappa: float, alpha: float) -> bool:
    """PASS only if all three are finite and meet thresholds. NaN cannot PASS."""
    return (
        finite(raw) and raw >= RAW_MIN and finite(kappa) and kappa >= KAPPA_MIN and finite(alpha) and alpha >= ALPHA_MIN
    )


def gate_status(raw: float, kappa: float, alpha: float) -> str:
    if not finite(kappa) or not finite(alpha):
        return "INDETERMINATE"
    if gate_pass(raw, kappa, alpha):
        return "PASS"
    return "FAIL"
