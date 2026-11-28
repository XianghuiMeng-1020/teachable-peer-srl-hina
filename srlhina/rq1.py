"""RQ1: pooled and session-level regulatory-evidence rates, with session bootstrap.

Sessions are resampled within condition. The resampling loop consumes sessions in
``session_masked`` order (chronological order of each session's first coded message),
which fixes the random-number path and therefore the reported interval exactly.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from srlhina.paths import FINAL_LABELS_CSV, MANIFEST_CSV, RQ1_DIR

SEED = 20260913
BOOT_B = 10_000

NODES = ("ORIENT_TASK", "PLAN", "MONITOR", "EVALUATE", "ADAPT", "TASK_WORK")
SRL5 = ("ORIENT_TASK", "PLAN", "MONITOR", "EVALUATE", "ADAPT")
CODES7 = SRL5 + ("TASK_WORK", "NO_SRL_EVIDENCE")
CONFIGURATION = {"c2": "Multi-Agent", "c3": "Single-Agent"}
N_TURNS = {"c2": 574, "c3": 634}


def load_master() -> pd.DataFrame:
    """Final labels joined to the private manifest (one row per student message)."""
    labels = pd.read_csv(FINAL_LABELS_CSV)
    manifest = pd.read_csv(MANIFEST_CSV)
    master = labels.merge(manifest, on="coding_id", how="inner", validate="one_to_one")
    assert len(master) == 1208
    assert set(master["condition"]) == {"c2", "c3"}
    assert master["final_primary_srl_code"].isin(CODES7).all()
    master["session_masked"] = master["session_id"].map(session_masks(master))
    return master


def session_masks(master: pd.DataFrame) -> dict[str, str]:
    """SESS01..SESS30 in order of each session's earliest coded message."""
    first = (
        master.assign(_ts=pd.to_datetime(master["timestamp_utc"], utc=True, errors="coerce"))
        .sort_values(["_ts", "session_id"])
        .drop_duplicates("session_id", keep="first")
    )
    masks = {sid: f"SESS{i:02d}" for i, sid in enumerate(first["session_id"].tolist(), start=1)}
    if len(masks) != 30:
        raise SystemExit(f"STOP: sessions={len(masks)} != 30")
    return masks


def session_table(master: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sid, g in master.groupby("session_masked"):
        cond = g["condition"].iloc[0]
        rec = {
            "session_masked": sid,
            "session_id": g["session_id"].iloc[0],
            "condition": cond,
            "configuration": CONFIGURATION[cond],
            "n_student_messages": len(g),
        }
        for code in CODES7:
            rec[f"n_{code}"] = int((g["final_primary_srl_code"] == code).sum())
            rec[f"p_{code}"] = rec[f"n_{code}"] / len(g)
        rec["n_ANY_SRL"] = sum(rec[f"n_{c}"] for c in SRL5)
        rec["p_ANY_SRL"] = rec["n_ANY_SRL"] / len(g)
        rows.append(rec)
    return pd.DataFrame(rows).sort_values("session_masked").reset_index(drop=True)


def pooled_table(master: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cond, name in CONFIGURATION.items():
        sub = master[master["condition"] == cond]
        if len(sub) != N_TURNS[cond]:
            raise RuntimeError(f"{name}: {len(sub)} messages != {N_TURNS[cond]}")
        row = {"configuration": name, "n_sessions": int(sub["session_id"].nunique()), "n_messages": len(sub)}
        for code in CODES7:
            row[f"n_{code}"] = int((sub["final_primary_srl_code"] == code).sum())
            row[f"pct_{code}"] = 100.0 * row[f"n_{code}"] / len(sub)
        row["n_ANY_SRL"] = sum(row[f"n_{c}"] for c in SRL5)
        row["pct_ANY_SRL"] = 100.0 * row["n_ANY_SRL"] / len(sub)
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_mean_diff(a: np.ndarray, b: np.ndarray, seed: int = SEED, B: int = BOOT_B) -> dict:
    """Percentile bootstrap of mean(a) - mean(b) with sessions resampled within condition."""
    rng = np.random.default_rng(seed)
    obs = float(a.mean() - b.mean())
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
    pooled_sd = np.sqrt(((a.var(ddof=1) * (len(a) - 1)) + (b.var(ddof=1) * (len(b) - 1))) / (len(a) + len(b) - 2))
    return {
        "mean_multi": float(a.mean()),
        "mean_single": float(b.mean()),
        "mean_diff_multi_minus_single": obs,
        "sd_multi": float(a.std(ddof=1)),
        "sd_single": float(b.std(ddof=1)),
        "median_multi": float(np.median(a)),
        "median_single": float(np.median(b)),
        "min_multi": float(a.min()),
        "max_multi": float(a.max()),
        "min_single": float(b.min()),
        "max_single": float(b.max()),
        "cohens_d": float(obs / pooled_sd) if pooled_sd > 0 else 0.0,
        "bootstrap_B": B,
        "bootstrap_seed": seed,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "multi_ci95": [float(x) for x in np.quantile(ma, [0.025, 0.975])],
        "single_ci95": [float(x) for x in np.quantile(mb, [0.025, 0.975])],
        "unit": "collaborative_session",
    }


def session_arrays(sess: pd.DataFrame, column: str) -> tuple[np.ndarray, np.ndarray]:
    """(Multi-Agent, Single-Agent) session values in ``session_masked`` order."""
    ordered = sess.sort_values("session_masked")
    return (
        ordered.loc[ordered["condition"] == "c2", column].to_numpy(),
        ordered.loc[ordered["condition"] == "c3", column].to_numpy(),
    )


def main() -> dict:
    RQ1_DIR.mkdir(parents=True, exist_ok=True)
    master = load_master()
    sess = session_table(master)
    pooled = pooled_table(master)
    sess.to_csv(RQ1_DIR / "rq1_session_level.csv", index=False)
    pooled.to_csv(RQ1_DIR / "rq1_pooled.csv", index=False)

    summary = {"pooled": pooled.to_dict(orient="records")}
    for key, column in (
        ("session_ANY_SRL", "p_ANY_SRL"),
        ("session_TASK_WORK", "p_TASK_WORK"),
        ("session_NO_SRL_EVIDENCE", "p_NO_SRL_EVIDENCE"),
    ):
        summary[key] = bootstrap_mean_diff(*session_arrays(sess, column))
    (RQ1_DIR / "rq1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    any_srl = summary["session_ANY_SRL"]
    print(
        f"RQ1 ANY_SRL session means {100 * any_srl['mean_multi']:.2f}% vs {100 * any_srl['mean_single']:.2f}%; "
        f"diff CI95 [{100 * any_srl['ci95_lo']:.2f}, {100 * any_srl['ci95_hi']:.2f}] pp"
    )
    return summary


if __name__ == "__main__":
    main()
