import itertools
import math

import numpy as np

from srlhina.permutation import exact_upper_tail, t_from_mask


def test_exact_upper_tail_matches_brute_force():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(9, 4))
    n_k = 4
    mask = np.zeros(9, dtype=bool)
    mask[:n_k] = True
    observed = t_from_mask(X, mask)

    brute = [t_from_mask(X, np.isin(np.arange(9), idx)) for idx in itertools.combinations(range(9), n_k)]
    # A threshold away from any floating-point tie, so summation order cannot matter.
    t_obs = float(np.quantile(brute, 0.9)) + 1e-7
    expected_exceed = sum(t >= t_obs for t in brute)

    res = exact_upper_tail(X, n_k=n_k, t_obs=t_obs, batch_size=16, store_null=True)
    assert res["n_allocations"] == math.comb(9, n_k) == len(brute)
    assert res["exceedance_count"] == expected_exceed
    assert res["p"] == expected_exceed / len(brute)
    assert abs(observed - t_from_mask(X, mask)) == 0.0


def test_study_enumeration_sizes():
    assert math.comb(30, 16) == 145_422_675
    assert math.comb(28, 14) == 40_116_600
