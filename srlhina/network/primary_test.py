"""PRIMARY-CLEANED fractional
session representation + primary global test (all 30 sessions, 16/14,
12-dim shared-partner matrix, no renormalization after dimension
selection), using the cleaned event table (Class D excluded, A+B1+B2
retained, 1/k fractional multi-target allocation)."""

import json
from math import comb

import numpy as np
import pandas as pd

from srlhina.network.config import (
    AUDIT,
    CLEANED,
    COMMON_DIMS,
    DERIVED,
    HINA_PROCESSES,
    PARTNERS_ALL,
    PARTNERS_COMMON,
    RESULTS,
    SEED,
)
from srlhina.permutation import exact_upper_tail

FULL_DIMS_MULTI = [f"{p}__{pt}" for p in HINA_PROCESSES for pt in PARTNERS_ALL]
FULL_DIMS_SINGLE = [f"{p}__{pt}" for p in HINA_PROCESSES for pt in PARTNERS_COMMON]


def build_fractional_sessions(events, out_prefix):
    events = events.copy()
    events["frac_weight"] = 1.0 / events["k_targets_in_message"]
    per_msg = events.groupby("message_id")["frac_weight"].sum()
    assert np.allclose(per_msg.to_numpy(), 1.0)

    pa_full = pd.read_csv(DERIVED / "message_partner_assignment.csv")
    pa_full["student_session_id"] = (
        pa_full["session_id"].astype(str) + "::" + pa_full["student_id_within_session"].astype(str)
    )
    all_sessions = pa_full.drop_duplicates("session_id")[["session_id", "condition"]]

    frac_session = (
        events.groupby(["session_id", "condition", "composite_node"])["frac_weight"]
        .sum()
        .reset_index()
        .pivot_table(index=["session_id", "condition"], columns="composite_node", values="frac_weight", fill_value=0)
        .reset_index()
    )
    frac_session = all_sessions.merge(frac_session, on=["session_id", "condition"], how="left").fillna(0)
    for c in set(FULL_DIMS_MULTI) | set(FULL_DIMS_SINGLE):
        if c not in frac_session.columns:
            frac_session[c] = 0.0

    multi_mask = frac_session["condition"] == "Multi-Agent"
    single_mask = frac_session["condition"] == "Single-Agent"
    multi_total = frac_session.loc[multi_mask, FULL_DIMS_MULTI].sum(axis=1)
    single_total = frac_session.loc[single_mask, FULL_DIMS_SINGLE].sum(axis=1)

    norm = frac_session.copy()
    for c in FULL_DIMS_MULTI:
        norm.loc[multi_mask, c] = np.where(
            multi_total > 0, frac_session.loc[multi_mask, c] / multi_total.replace(0, np.nan), 0.0
        )
    for c in FULL_DIMS_SINGLE:
        norm.loc[single_mask, c] = np.where(
            single_total > 0, frac_session.loc[single_mask, c] / single_total.replace(0, np.nan), 0.0
        )
    norm.to_csv(RESULTS / f"{out_prefix}_session_full_fractional_normalized.csv", index=False)

    multi_sum = norm.loc[multi_mask, FULL_DIMS_MULTI].sum(axis=1)
    single_sum = norm.loc[single_mask, FULL_DIMS_SINGLE].sum(axis=1)
    assert np.allclose(multi_sum.to_numpy(), 1.0) and np.allclose(single_sum.to_numpy(), 1.0)

    shared = norm[["session_id", "condition"] + COMMON_DIMS].copy()
    shared["shared_partner_mass_sum"] = shared[COMMON_DIMS].sum(axis=1)
    shared.to_csv(RESULTS / f"{out_prefix}_session_shared_partner.csv", index=False)
    assert len(shared) == 30
    assert shared["condition"].value_counts().to_dict() == {"Multi-Agent": 16, "Single-Agent": 14}
    return shared, norm


def global_test(vecs_multi, vecs_single, label):
    n_multi, n_single = len(vecs_multi), len(vecs_single)
    n_total = n_multi + n_single
    T_obs = float(np.linalg.norm(vecs_multi.mean(axis=0) - vecs_single.mean(axis=0)))
    ordered = np.vstack([vecs_multi, vecs_single])
    n_exact = comb(n_total, n_multi)
    res = exact_upper_tail(ordered, n_k=n_multi, t_obs=T_obs, store_null=True)
    assert res["n_allocations"] == n_exact
    res.pop("null")
    return {
        "label": label,
        "inference_unit": f"collaborative session (n={n_total}; {n_multi} Multi-Agent, {n_single} Single-Agent)",
        "statistic": "Euclidean distance between 12-dim shared-partner condition-mean profiles",
        "T_obs": T_obs,
        "n_exact_allocations": int(n_exact),
        "exact_enumeration_used": True,
        "exact_p": res["p"],
        "null_mean": res["null_mean"],
        "null_median": res["null_median"],
        "null_p95": res["null_p95"],
        "percentile_rank_of_T_obs": res["percentile_rank"],
        "interpretation": (
            "Permutation REFERENCE comparison / association between recorded condition "
            "labels and observed 12-dim HINA shared-partner profiles. NOT randomization-"
            "based causal inference."
        ),
    }


def local_descriptive(df_multi, df_single, prefix):
    multi_mean = df_multi[COMMON_DIMS].mean(axis=0)
    single_mean = df_single[COMMON_DIMS].mean(axis=0)
    means_df = pd.DataFrame(
        {
            "edge": COMMON_DIMS,
            "multi_mean": multi_mean.values,
            "single_mean": single_mean.values,
            "difference_multi_minus_single": (multi_mean - single_mean).values,
            "n_multi_nonzero": [int((df_multi[c] > 0).sum()) for c in COMMON_DIMS],
            "n_single_nonzero": [int((df_single[c] > 0).sum()) for c in COMMON_DIMS],
        }
    )
    B, rng = 10_000, np.random.default_rng(SEED + 2)
    n_m, n_s = len(df_multi), len(df_single)
    boot = np.empty((B, len(COMMON_DIMS)))
    for b in range(B):
        m_samp = df_multi.iloc[rng.integers(0, n_m, n_m)][COMMON_DIMS].to_numpy(dtype=float)
        s_samp = df_single.iloc[rng.integers(0, n_s, n_s)][COMMON_DIMS].to_numpy(dtype=float)
        boot[b] = m_samp.mean(axis=0) - s_samp.mean(axis=0)
    means_df["bootstrap_ci_lo"] = np.percentile(boot, 2.5, axis=0)
    means_df["bootstrap_ci_hi"] = np.percentile(boot, 97.5, axis=0)
    means_df.to_csv(RESULTS / f"{prefix}_local_descriptive.csv", index=False)
    return means_df


def main():
    events = pd.read_csv(CLEANED / "hina_events_raw_full_final.csv")
    shared, norm = build_fractional_sessions(events, "primary_cleaned")

    multi = shared[shared["condition"] == "Multi-Agent"]
    single = shared[shared["condition"] == "Single-Agent"]

    result = global_test(
        multi[COMMON_DIMS].to_numpy(dtype=float), single[COMMON_DIMS].to_numpy(dtype=float), "PRIMARY_CLEANED_n30"
    )
    print(json.dumps(result, indent=2))
    (RESULTS / "primary_cleaned_global_test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    means_df = local_descriptive(multi, single, "primary_cleaned")
    print(means_df.to_string())

    zero_rows = shared[shared["shared_partner_mass_sum"] == 0]
    checks = {
        "n_sessions": int(len(shared)),
        "split": shared["condition"].value_counts().to_dict(),
        "n_all_zero_shared_partner_sessions": int(len(zero_rows)),
        "all_zero_sessions": zero_rows["session_id"].tolist(),
    }
    print(json.dumps(checks, indent=2))
    AUDIT.mkdir(parents=True, exist_ok=True)
    (AUDIT / "final_primary_test_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    assert checks["n_sessions"] == 30
    print("Primary-cleaned global test: PASS")


if __name__ == "__main__":
    main()
