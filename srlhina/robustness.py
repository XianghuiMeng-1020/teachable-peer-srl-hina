#!/usr/bin/env python3
"""Robustness and sensitivity analyses over the final labels and partner assignments.

Read-only: never modifies labels, partner assignments, or the cleaned event layer.
Runs the RQ1 session bootstrap (B = 10,000 and 20,000), the complete-ecology and\nshared-partner HINA profiles, rate and activity comparisons, the routing-ambiguity\nsensitivity, and the exact centroid permutation tests.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from srlhina.paths import (
    AIACALLS_CSV,
    CLEANED,
    DERIVED,
    FINAL_LABELS_CSV,
    MANIFEST_CSV,
    MESSAGES_CSV,
    PARTICIPANTS_CSV,
    RESULTS,
    ROBUSTNESS_DIR,
    TA_STATE_CSV,
)
from srlhina.permutation import exact_upper_tail, t_from_mask
from srlhina.rq1 import session_masks

OUT = ROBUSTNESS_DIR
LABELS = FINAL_LABELS_CSV
MANIFEST = MANIFEST_CSV
ASSIGN = DERIVED / "message_partner_assignment.csv"
EVENTS = CLEANED / "hina_events_raw_full_final.csv"
CATS = DERIVED / "multi_target_measurement_final_categories.csv"
FROZEN_PROFILE = RESULTS / "primary_cleaned_session_full_fractional_normalized.csv"
MESSAGES = MESSAGES_CSV
PARTICIPANTS = PARTICIPANTS_CSV
AIACALLS = AIACALLS_CSV
TA_STATE = TA_STATE_CSV

SRL5 = ["ORIENT_TASK", "PLAN", "MONITOR", "EVALUATE", "ADAPT"]
CODES7 = SRL5 + ["TASK_WORK", "NO_SRL_EVIDENCE"]
HINA6 = SRL5 + ["TASK_WORK"]
PARTNERS = ["HUMAN_PEER", "AI_ASSISTANT", "AI_PEER"]
SHARED = ["HUMAN_PEER", "AI_ASSISTANT"]
SEED = 20260913
N_WORKERS = 3


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dims(processes, partners):
    return [f"{c}__{p}" for c in processes for p in partners]


def boot_diff(a, b, B, seed):
    """Line-equivalent to analysis/srl_lib.py:session_bootstrap_mean_diff."""
    rng = np.random.default_rng(seed)
    diffs = np.empty(B)
    ma = np.empty(B)
    mb = np.empty(B)
    for i in range(B):
        aa = rng.choice(a, size=len(a), replace=True)
        bb = rng.choice(b, size=len(b), replace=True)
        ma[i] = aa.mean()
        mb[i] = bb.mean()
        diffs[i] = ma[i] - mb[i]
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    mlo, mhi = np.quantile(ma, [0.025, 0.975])
    slo, shi = np.quantile(mb, [0.025, 0.975])
    return {
        "B": B,
        "seed": seed,
        "mean_multi": float(a.mean()),
        "mean_single": float(b.mean()),
        "diff": float(a.mean() - b.mean()),
        "diff_ci95": [float(lo), float(hi)],
        "multi_ci95": [float(mlo), float(mhi)],
        "single_ci95": [float(slo), float(shi)],
        "multi_range": [float(a.min()), float(a.max())],
        "single_range": [float(b.min()), float(b.max())],
        "note": (
            "Difference interval uses the original within-condition resample loop. "
            "Condition-specific intervals are the means of those same resamples; "
            "the stored original function did not persist them."
        ),
    }


def volume(x):
    return {
        "n_sessions": int(len(x)),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "sd": float(np.std(x, ddof=1)),
        "q1": float(np.quantile(x, 0.25)),
        "q3": float(np.quantile(x, 0.75)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
    }


def aggregate(events, value):
    """Session x 18-dimension sums. Missing sessions are not inserted here."""
    g = events.groupby(["session_id", "condition", "process", "partner"], as_index=False)[value].sum()
    wide = g.pivot_table(
        index=["session_id", "condition"], columns=["process", "partner"], values=value, fill_value=0.0
    )
    wide.columns = [f"{c}__{p}" for c, p in wide.columns]
    wide = wide.reset_index()
    for col in dims(HINA6, PARTNERS):
        if col not in wide:
            wide[col] = 0.0
    return wide


def complete_profile(wide, processes):
    """Normalize over the processes supplied and all structurally available partners."""
    rows = []
    for rec in wide.itertuples(index=False):
        cond = rec.condition
        partners = SHARED if cond == "Single-Agent" else PARTNERS
        cols = dims(processes, partners)
        raw = np.array([getattr(rec, c) for c in cols], dtype=float)
        total = raw.sum()
        out = {"session_id": rec.session_id, "condition": cond, "denominator": float(total)}
        if total > 0:
            scaled = raw / total
        else:
            scaled = np.full(len(cols), np.nan)
        for c, v in zip(cols, scaled):
            out[c] = float(v) if np.isfinite(v) else np.nan
        rows.append(out)
    return pd.DataFrame(rows)


def shared_from_complete(profile, processes):
    cols = dims(processes, SHARED)
    keep = profile[["session_id", "condition", "denominator"] + [c for c in cols if c in profile]].copy()
    for c in cols:
        if c not in keep:
            keep[c] = np.where(keep["denominator"] > 0, 0.0, np.nan)
    return keep


def conditional_profile(wide, processes):
    cols = dims(processes, SHARED)
    rows = []
    for rec in wide.itertuples(index=False):
        raw = np.array([getattr(rec, c) for c in cols], dtype=float)
        total = raw.sum()
        out = {
            "session_id": rec.session_id,
            "condition": rec.condition,
            "shared_mass": float(total),
            "defined": bool(total > 0),
        }
        if total > 0:
            scaled = raw / total
        else:
            scaled = np.full(len(cols), np.nan)
        for c, v in zip(cols, scaled):
            out[c] = float(v) if np.isfinite(v) else np.nan
        rows.append(out)
    return pd.DataFrame(rows)


def matrix_for_test(profile, columns):
    defined = profile.dropna(subset=columns).copy()
    defined = defined.sort_values(["condition", "session_id"])
    # Stable order: all rows, mask marks Multi-Agent.
    X = defined[columns].to_numpy(float)
    mask = (defined["condition"] == "Multi-Agent").to_numpy()
    return defined, X, mask


def perm_job(payload):
    name, X, mask = payload
    X = np.asarray(X, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    t_obs = t_from_mask(X, mask)
    n_k = int(mask.sum())
    res = exact_upper_tail(X, n_k, t_obs, batch_size=8192, store_null=False)
    return {
        "analysis": name,
        "dimensions": int(X.shape[1]),
        "n_multi": n_k,
        "n_single": int((~mask).sum()),
        "T": res["T_obs"],
        "p": res["p"],
        "exceedance_count": res["exceedance_count"],
        "n_allocations": res["n_allocations"],
        "method": "EXACT_ENUMERATION",
        "tail": "t >= T_obs, floating-point comparison, no added epsilon",
        "null_mean": res["null_mean"],
        "null_sd": res["null_sd"],
    }


def centroid(profile, columns):
    out = {}
    for cond in ["Multi-Agent", "Single-Agent"]:
        sub = profile[(profile["condition"] == cond)].dropna(subset=columns)
        out[cond] = {c: float(sub[c].mean()) if len(sub) else None for c in columns}
        out[cond + "_n"] = int(len(sub))
    out["difference_multi_minus_single"] = {
        c: (
            None
            if out["Multi-Agent"][c] is None or out["Single-Agent"][c] is None
            else out["Multi-Agent"][c] - out["Single-Agent"][c]
        )
        for c in columns
    }
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inventory = []
    for p in [LABELS, MANIFEST, ASSIGN, EVENTS, CATS, FROZEN_PROFILE, MESSAGES, PARTICIPANTS, AIACALLS, TA_STATE]:
        inventory.append(
            {
                "path": p.name,
                "bytes": p.stat().st_size,
                "sha256": sha256(p),
                "exists": True,
            }
        )

    labels = pd.read_csv(LABELS)
    manifest = pd.read_csv(MANIFEST)
    assign = pd.read_csv(ASSIGN)
    events = pd.read_csv(EVENTS)
    cats = pd.read_csv(CATS)
    messages = pd.read_csv(MESSAGES)

    master = labels.merge(manifest, on="coding_id", how="inner", validate="one_to_one")
    assert len(master) == 1208
    assert master["coding_id"].is_unique
    assert set(master["condition"]) == {"c2", "c3"}
    assert master["final_primary_srl_code"].isin(CODES7).all()
    master["configuration"] = master["condition"].map({"c2": "Multi-Agent", "c3": "Single-Agent"})
    code_match = assign.merge(
        labels[["coding_id", "final_primary_srl_code"]],
        left_on="message_id",
        right_on="coding_id",
        how="outer",
        indicator=True,
    )
    assert (code_match["_merge"] == "both").all()
    assert (code_match["primary_srl_code"] == code_match["final_primary_srl_code"]).all()

    # A1 pooled and session RQ1
    pooled_rows = []
    for cond, name in (("c2", "Multi-Agent"), ("c3", "Single-Agent")):
        sub = master[master["condition"] == cond]
        row = {"configuration": name, "n_messages": int(len(sub)), "n_sessions": int(sub["session_id"].nunique())}
        for code in CODES7:
            row[f"n_{code}"] = int((sub["final_primary_srl_code"] == code).sum())
            row[f"pct_of_all_messages_{code}"] = 100 * row[f"n_{code}"] / len(sub)
        row["n_ANY_SRL"] = sum(row[f"n_{c}"] for c in SRL5)
        row["pct_of_all_messages_ANY_SRL"] = 100 * row["n_ANY_SRL"] / len(sub)
        for code in SRL5:
            row[f"pct_conditional_on_ANY_SRL_{code}"] = 100 * row[f"n_{code}"] / row["n_ANY_SRL"]
        pooled_rows.append(row)
    pooled = pd.DataFrame(pooled_rows)
    pooled.to_csv(OUT / "rq1_pooled.csv", index=False)

    sess_rows = []
    for (sid, cond), g in master.groupby(["session_id", "condition"]):
        rec = {
            "session_id": sid,
            "condition": "Multi-Agent" if cond == "c2" else "Single-Agent",
            "n_student_messages": int(len(g)),
        }
        for code in CODES7:
            rec[f"n_{code}"] = int((g["final_primary_srl_code"] == code).sum())
            rec[f"p_{code}"] = rec[f"n_{code}"] / len(g)
        rec["n_ANY_SRL"] = sum(rec[f"n_{c}"] for c in SRL5)
        rec["p_ANY_SRL"] = rec["n_ANY_SRL"] / len(g)
        sess_rows.append(rec)
    sess = pd.DataFrame(sess_rows).sort_values(["condition", "session_id"])
    assert len(sess) == 30
    sess.to_csv(OUT / "rq1_session_level.csv", index=False)
    # The bootstrap loop consumes sessions in session_masked order (see srlhina.rq1).
    sess["session_masked"] = sess["session_id"].map(session_masks(master))
    ordered = sess.sort_values("session_masked")
    multi_p = ordered.loc[ordered.condition == "Multi-Agent", "p_ANY_SRL"].to_numpy()
    single_p = ordered.loc[ordered.condition == "Single-Agent", "p_ANY_SRL"].to_numpy()
    boot_check = {
        "B10000": boot_diff(multi_p, single_p, 10_000, SEED),
        "B20000_same_seed": boot_diff(multi_p, single_p, 20_000, SEED),
    }

    cat_desc = []
    for code in SRL5:
        for cond, name, denom in (
            ("c2", "Multi-Agent", 574),
            ("c3", "Single-Agent", 634),
        ):
            n = int((master.loc[master.condition == cond, "final_primary_srl_code"] == code).sum())
            cat_desc.append(
                {
                    "category": code,
                    "condition": name,
                    "pooled_count": n,
                    "pooled_pct_of_all_messages": 100 * n / denom,
                    "mean_session_proportion": float(sess.loc[sess.condition == name, f"p_{code}"].mean()),
                }
            )
    cat_df = pd.DataFrame(cat_desc)
    cat_df.to_csv(OUT / "rq1_regulatory_category_descriptive.csv", index=False)

    vol = {
        name: volume(sess.loc[sess.condition == name, "n_student_messages"].to_numpy())
        for name in ["Multi-Agent", "Single-Agent"]
    }

    # A2 event layer
    events = events.copy()
    events["frac"] = 1.0 / events["k_targets_in_message"]
    per_msg = events.groupby("message_id")["frac"].sum()
    assert np.allclose(per_msg, 1.0)
    k_counts = events.groupby("message_id")["partner"].nunique()
    multiplicity = {
        "all": {str(k): int(v) for k, v in k_counts.value_counts().sort_index().items()},
    }
    for cond in ["Multi-Agent", "Single-Agent"]:
        ids = set(events.loc[events.condition == cond, "message_id"])
        vc = k_counts.loc[list(ids)].value_counts().sort_index()
        multiplicity[cond] = {str(int(k)): int(v) for k, v in vc.items()}
    incidence_check = int(sum(int(k) * v for k, v in multiplicity["all"].items()))

    eligible = assign[assign["primary_srl_code"].isin(HINA6)]
    excluded = eligible[~eligible["message_id"].isin(set(events["message_id"]))]
    exclusion = (
        excluded.groupby(["partner_type", "partner_assignment_rule", "ambiguity_reason"], dropna=False)
        .size()
        .reset_index(name="n_messages")
    )
    exclusion.to_csv(OUT / "hina_exclusion_audit.csv", index=False)

    b2 = events["evidence_class"].eq("B2_PLATFORM_RECORDED_AI_PEER_UNCERTAIN_MECHANISM") & events["partner"].eq(
        "AI_PEER"
    )
    ai_peer = events[events.partner.eq("AI_PEER")]
    event_audit = {
        "process_eligible_messages": int(len(eligible)),
        "excluded_messages": int(excluded["message_id"].nunique()),
        "retained_messages": int(events["message_id"].nunique()),
        "incidences": int(len(events)),
        "incidence_from_multiplicity": incidence_check,
        "fractional_weight_total": float(events["frac"].sum()),
        "ai_peer_incidences": int(len(ai_peer)),
        "routing_ambiguous_ai_peer_incidences": int(b2.sum()),
        "ai_peer_not_b2": int((~b2 & events.partner.eq("AI_PEER")).sum()),
        "ai_peer_sessions": int(ai_peer["session_id"].nunique()),
        "ai_peer_only_multi": bool((ai_peer["condition"] == "Multi-Agent").all()),
        "class_D_in_final": int(events["message_id"].isin(set(cats.loc[cats.category.eq("D"), "coding_id"])).sum()),
    }

    # weights
    wide_f = aggregate(events, "frac")
    # insert the 30 sessions in case of a structural all-zero session
    base_sessions = sess[["session_id", "condition"]].drop_duplicates()
    wide_f = base_sessions.merge(wide_f.drop(columns="condition"), on="session_id", how="left")
    for c in dims(HINA6, PARTNERS):
        wide_f[c] = wide_f[c].fillna(0.0)
    events_full = events.copy()
    events_full["one"] = 1.0
    wide_one = aggregate(events_full, "one")
    wide_one = base_sessions.merge(wide_one.drop(columns="condition"), on="session_id", how="left")
    for c in dims(HINA6, PARTNERS):
        wide_one[c] = wide_one[c].fillna(0.0)

    # routing reconstruction: drop 23 B2 AI_PEER rows, recompute k
    keep = events.loc[~b2].copy()
    keep["k_new"] = keep.groupby("message_id")["message_id"].transform("size")
    keep["frac"] = 1.0 / keep["k_new"]
    lost = set(events.loc[b2, "message_id"]) - set(keep["message_id"])
    wide_r = aggregate(keep, "frac")
    wide_r = base_sessions.merge(wide_r.drop(columns="condition"), on="session_id", how="left")
    for c in dims(HINA6, PARTNERS):
        wide_r[c] = wide_r[c].fillna(0.0)
    routing_audit = {
        "removed_incidences": int(b2.sum()),
        "affected_messages": int(events.loc[b2, "message_id"].nunique()),
        "messages_losing_every_partner": int(len(lost)),
        "messages_retaining_a_partner": int(events.loc[b2, "message_id"].nunique() - len(lost)),
        "retained_messages": int(keep["message_id"].nunique()),
        "retained_incidences": int(len(keep)),
        "fractional_weight_total": float(keep["frac"].sum()),
        "convention": (
            "Remove B2 AI_PEER incidence only; redistribute 1/k over remaining supported partners; "
            "this is the original FINAL conservative sensitivity convention."
        ),
    }

    def pack(wide, processes, label):
        comp = complete_profile(wide, processes)
        shared = shared_from_complete(comp, processes)
        condp = conditional_profile(wide, processes)
        comp.to_csv(OUT / f"{label}_complete_profile.csv", index=False)
        shared.to_csv(OUT / f"{label}_shared_extracted.csv", index=False)
        condp.to_csv(OUT / f"{label}_shared_conditional.csv", index=False)
        return comp, shared, condp

    p_orig = pack(wide_f, HINA6, "original_fractional")
    p_route = pack(wide_r, HINA6, "routing_fractional")
    p_full = pack(wide_one, HINA6, "full_incidence")

    # SRL-only wide tables are the same weights with TASK_WORK ignored by process list.
    p_srl = pack(wide_f, SRL5, "srl_fractional")
    p_srl_route = pack(wide_r, SRL5, "srl_routing_fractional")

    # Compare recomputed original shared extraction to frozen normalized file.
    frozen = pd.read_csv(FROZEN_PROFILE)
    merged = p_orig[1].merge(frozen, on=["session_id", "condition"], suffixes=("_new", "_frozen"))
    cols = dims(HINA6, SHARED)
    max_abs = float(
        np.nanmax(
            np.abs(merged[[c + "_new" for c in cols]].to_numpy() - merged[[c + "_frozen" for c in cols]].to_numpy())
        )
    )

    # rates per 100 student messages, fractional shared weights, denominator = all student messages
    nmap = sess.set_index("session_id")["n_student_messages"]
    rate = wide_f[["session_id", "condition"]].copy()
    for c in dims(HINA6, SHARED):
        rate[c] = 100.0 * wide_f[c].to_numpy() / rate["session_id"].map(nmap).to_numpy()
    rate.to_csv(OUT / "rate_per_100_student_messages.csv", index=False)

    def partner_summary(wide, value_name):
        rows = []
        for cond in ["Multi-Agent", "Single-Agent"]:
            sub = wide[wide.condition == cond]
            for partner in PARTNERS if cond == "Multi-Agent" else SHARED:
                all_cols = [f"{c}__{partner}" for c in HINA6]
                srl_cols = [f"{c}__{partner}" for c in SRL5]
                tw = f"TASK_WORK__{partner}"
                rows.append(
                    {
                        "condition": cond,
                        "partner": partner,
                        "representation": value_name,
                        "mean_per_session_all_processes": float(sub[all_cols].sum(axis=1).mean()),
                        "mean_per_session_SRL": float(sub[srl_cols].sum(axis=1).mean()),
                        "mean_per_session_TASK_WORK": float(sub[tw].mean()),
                        "n_sessions": int(len(sub)),
                    }
                )
        return rows

    activity_rows = []
    activity_rows.extend(partner_summary(wide_one, "raw_incidence_count"))
    activity_rows.extend(partner_summary(wide_f, "fractional_weight"))
    rate_partner_rows = []
    for cond in ["Multi-Agent", "Single-Agent"]:
        sub = rate[rate.condition == cond]
        for partner in SHARED:
            all_cols = [f"{c}__{partner}" for c in HINA6]
            srl_cols = [f"{c}__{partner}" for c in SRL5]
            tw = f"TASK_WORK__{partner}"
            rate_partner_rows.append(
                {
                    "condition": cond,
                    "partner": partner,
                    "mean_rate_per_100_all": float(sub[all_cols].sum(axis=1).mean()),
                    "mean_rate_per_100_SRL": float(sub[srl_cols].sum(axis=1).mean()),
                    "mean_rate_per_100_TASK_WORK": float(sub[tw].mean()),
                }
            )
    # AI peer rates from fractional weights / all student messages
    ai_rate = wide_f[wide_f.condition.eq("Multi-Agent")][["session_id"]].copy()
    denom = ai_rate["session_id"].map(nmap)
    for kind, cols in (
        ("all", [f"{c}__AI_PEER" for c in HINA6]),
        ("SRL", [f"{c}__AI_PEER" for c in SRL5]),
        ("TASK_WORK", ["TASK_WORK__AI_PEER"]),
    ):
        ai_rate[kind] = (
            100.0 * wide_f.loc[wide_f.condition.eq("Multi-Agent"), cols].sum(axis=1).to_numpy() / denom.to_numpy()
        )
    activity = {
        "by_representation": activity_rows,
        "shared_rates": rate_partner_rows,
        "multi_ai_peer_rate_per_100": {k: float(ai_rate[k].mean()) for k in ["all", "SRL", "TASK_WORK"]},
    }
    pd.DataFrame(activity_rows).to_csv(OUT / "activity_means.csv", index=False)
    pd.DataFrame(rate_partner_rows).to_csv(OUT / "activity_rates.csv", index=False)

    # Complete-ecology partner shares from original normalized profiles.
    share_rows = []
    comp = p_orig[0]
    for cond, partners in (("Multi-Agent", PARTNERS), ("Single-Agent", SHARED)):
        sub = comp[comp.condition.eq(cond)].dropna(subset=["denominator"])
        sub = sub[sub.denominator > 0]
        for partner in partners:
            cols = [f"{c}__{partner}" for c in HINA6 if f"{c}__{partner}" in sub]
            share_rows.append(
                {
                    "condition": cond,
                    "partner": partner,
                    "mean_complete_ecology_share": float(sub[cols].sum(axis=1).mean()),
                    "n_defined_sessions": int(len(sub)),
                }
            )
    pd.DataFrame(share_rows).to_csv(OUT / "complete_ecology_partner_shares.csv", index=False)

    # Eligibility table
    representations = {
        "original_complete_shared12": (p_orig[1], dims(HINA6, SHARED)),
        "original_routing_shared12": (p_route[1], dims(HINA6, SHARED)),
        "shared_conditional12": (p_orig[2], dims(HINA6, SHARED)),
        "rates12": (rate, dims(HINA6, SHARED)),
        "srl_complete_shared10": (p_srl[1], dims(SRL5, SHARED)),
        "srl_conditional10": (p_srl[2], dims(SRL5, SHARED)),
        "full_incidence_complete_shared12": (p_full[1], dims(HINA6, SHARED)),
        "full_incidence_conditional12": (p_full[2], dims(HINA6, SHARED)),
        "routing_conditional12": (p_route[2], dims(HINA6, SHARED)),
        "srl_routing_conditional10": (p_srl_route[2], dims(SRL5, SHARED)),
    }
    eligibility = []
    jobs = []
    centroids = {}
    for name, (profile, columns) in representations.items():
        defined, X, mask = matrix_for_test(profile, columns)
        eligibility.append(
            {
                "analysis": name,
                "dimensions": len(columns),
                "original_multi": 16,
                "original_single": 14,
                "eligible_multi": int(mask.sum()),
                "eligible_single": int((~mask).sum()),
                "undefined_multi": 16 - int(mask.sum()),
                "undefined_single": 14 - int((~mask).sum()),
                "conditional_population": "conditional" in name,
            }
        )
        centroids[name] = centroid(defined, columns)
        jobs.append((name, X.tolist(), mask.tolist()))
    pd.DataFrame(eligibility).to_csv(OUT / "eligibility.csv", index=False)
    (OUT / "centroids.json").write_text(json.dumps(centroids, indent=2), encoding="utf-8")

    # A9 participant identifier overlap inside the 30 sessions.
    speakers = master.groupby(["session_id", "speaker_id", "condition"]).size().reset_index(name="n")
    dup = speakers.groupby("speaker_id")["session_id"].nunique()
    repeated_ids = dup[dup > 1]
    participant_audit = {
        "speaker_rows_in_30_sessions": int(len(speakers)),
        "distinct_speaker_ids": int(speakers["speaker_id"].nunique()),
        "speaker_ids_appearing_in_multiple_analytical_sessions": int(len(repeated_ids)),
        "repeated_speaker_ids": repeated_ids.sort_values(ascending=False).head(20).to_dict(),
        "interpretation_limit": (
            "Speaker identifiers are export pseudonyms. Project documentation does not establish "
            "that a repeated identifier is the same person, nor that a unique identifier proves "
            "a globally unique person. A9.2 is therefore not executable as a verified "
            "participant-disjoint sensitivity."
        ),
    }

    # A10 agent messages and a documented trigger classification.
    session_cond = master[["session_id", "condition"]].drop_duplicates().set_index("session_id")["condition"]
    msg = messages[messages["session_id"].isin(session_cond.index)].copy()
    msg["true_condition"] = msg["session_id"].map(session_cond)
    agents = msg[msg["sender_type"].isin(["AIA", "TA"])].copy()
    agent_counts = agents.groupby(["true_condition", "sender_type"]).size().to_dict()
    per_session_agent = agents.groupby(["session_id", "true_condition", "sender_type"]).size().rename("n").reset_index()
    per_session_agent.to_csv(OUT / "agent_messages_per_session.csv", index=False)

    def as_bool(series):
        if series.dtype == bool:
            return series.fillna(False)
        return series.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])

    def classify(df):
        df = df.sort_values(["session_id", "sequence_number"]).copy()
        for col in ["greeting", "proactive", "mentions_aia", "mentions_ta"]:
            df[col] = as_bool(df[col])
        labels_out = []
        for sid, g in df.groupby("session_id", sort=False):
            last_human = None
            for rec in g.itertuples(index=False):
                if rec.sender_type == "human":
                    last_human = rec
                    continue
                if rec.sender_type not in {"AIA", "TA"}:
                    continue
                if rec.greeting:
                    mechanism = "session_opening"
                elif rec.proactive:
                    mechanism = "proactive_platform_stall"
                else:
                    directed = False
                    if last_human is not None:
                        if rec.sender_type == "AIA" and last_human.mentions_aia:
                            directed = True
                        if rec.sender_type == "TA" and last_human.mentions_ta:
                            directed = True
                    mechanism = (
                        "response_after_explicit_partner_flag" if directed else "response_without_explicit_partner_flag"
                    )
                labels_out.append((rec.true_condition, rec.sender_type, mechanism))
        return pd.DataFrame(labels_out, columns=["condition", "sender_type", "mechanism"])

    classified = classify(msg)
    trigger = classified.groupby(["condition", "sender_type", "mechanism"]).size().rename("n").reset_index()
    trigger.to_csv(OUT / "agent_trigger_classification.csv", index=False)

    model_info = {}
    if AIACALLS.exists():
        calls = pd.read_csv(AIACALLS)
        model_info["aiaCalls_rows"] = int(len(calls))
        model_info["aiaCalls_columns"] = calls.columns.tolist()
        calls = calls[calls["session_id"].isin(session_cond.index)].copy()
        model_info["aiaCalls_rows_in_30_sessions"] = int(len(calls))
        model_info["aiaCalls_sessions"] = int(calls["session_id"].nunique()) if len(calls) else 0
        for col in ["model_name", "prompt_version", "trigger_type", "agent_type"]:
            if col in calls.columns:
                model_info[f"aia_{col}_counts"] = calls[col].astype(str).value_counts(dropna=False).to_dict()
    if TA_STATE.exists():
        ta = pd.read_csv(TA_STATE)
        ta = ta[ta["session_id"].isin(session_cond.index)].copy() if "session_id" in ta.columns else ta
        model_info["taInitialState_rows_in_30_sessions"] = int(len(ta))
        model_info["taInitialState_columns"] = ta.columns.tolist()
        for col in [
            "base_model",
            "model_name",
            "serving_mode",
            "unlearned_adapter_version",
            "persona_tone_version",
            "condition",
        ]:
            if col in ta.columns:
                model_info[f"ta_{col}_counts"] = ta[col].astype(str).value_counts(dropna=False).head(12).to_dict()

    # Permutations. SRL_SKIP_PERM=1 reloads a completed exact enumeration.
    prior = OUT / "robustness_summary.json"
    if os.environ.get("SRL_SKIP_PERM") == "1" and prior.exists():
        perm_results = json.loads(prior.read_text())["permutations"]
    else:
        with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
            perm_results = list(pool.map(perm_job, jobs))
        pd.DataFrame(perm_results).to_csv(OUT / "permutation_results.csv", index=False)

    summary = {
        "inventory": inventory,
        "dataset": {
            "messages": int(len(master)),
            "sessions": int(sess.shape[0]),
            "multi_sessions": int((sess.condition == "Multi-Agent").sum()),
            "single_sessions": int((sess.condition == "Single-Agent").sum()),
            "multi_messages": int((master.condition == "c2").sum()),
            "single_messages": int((master.condition == "c3").sum()),
            "code_counts": master["final_primary_srl_code"].value_counts().to_dict(),
            "any_srl": int(master["final_primary_srl_code"].isin(SRL5).sum()),
            "label_assignment_code_agreement": True,
        },
        "pooled": pooled.to_dict(orient="records"),
        "bootstrap": boot_check,
        "message_volume": vol,
        "event_audit": event_audit,
        "multiplicity": multiplicity,
        "routing_audit": routing_audit,
        "frozen_profile_max_abs_difference": max_abs,
        "eligibility": eligibility,
        "permutations": perm_results,
        "complete_ecology_partner_shares": share_rows,
        "activity": activity,
        "participant_audit": {
            **participant_audit,
            "repeated_speaker_ids": {str(k): int(v) for k, v in participant_audit["repeated_speaker_ids"].items()},
        },
        "agent_counts": {str(k): int(v) for k, v in agent_counts.items()},
        "agent_trigger": trigger.to_dict(orient="records"),
        "model_info": model_info,
        "environment": {
            "python": sys.version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "bootstrap_seed": SEED,
            "permutation": "srlhina.permutation.exact_upper_tail",
        },
    }
    (OUT / "robustness_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(
        json.dumps(
            {
                "retained_messages": event_audit["retained_messages"],
                "incidences": event_audit["incidences"],
                "frozen_profile_max_abs_difference": max_abs,
                "permutations": [
                    {k: r[k] for k in ["analysis", "n_multi", "n_single", "T", "p"]} for r in perm_results
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
