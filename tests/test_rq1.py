import numpy as np
import pandas as pd

from srlhina.rq1 import bootstrap_mean_diff, session_masks, session_table


def _master():
    rows = []
    for i in range(30):
        cond = "c2" if i < 16 else "c3"
        for j in range(4):
            rows.append(
                {
                    "session_id": f"s{29 - i:02d}",  # id order is the reverse of chronology
                    "condition": cond,
                    "timestamp_utc": f"2026-01-{i + 1:02d}T10:00:0{j}Z",
                    "final_primary_srl_code": "PLAN" if (i + j) % 3 == 0 else "TASK_WORK",
                }
            )
    return pd.DataFrame(rows)


def test_session_masks_follow_first_message_chronology():
    master = _master()
    masks = session_masks(master)
    assert masks["s29"] == "SESS01"
    assert masks["s00"] == "SESS30"


def test_session_table_rates_and_order():
    master = _master()
    master["session_masked"] = master["session_id"].map(session_masks(master))
    table = session_table(master)
    assert list(table["session_masked"]) == sorted(table["session_masked"])
    assert (table["n_student_messages"] == 4).all()
    assert np.allclose(table["p_ANY_SRL"], table["n_PLAN"] / 4)


def test_bootstrap_is_deterministic():
    a = np.array([0.1, 0.2, 0.4, 0.3])
    b = np.array([0.2, 0.25, 0.15])
    first = bootstrap_mean_diff(a, b, seed=7, B=500)
    second = bootstrap_mean_diff(a, b, seed=7, B=500)
    assert first == second
    assert first["ci95_lo"] < first["mean_diff_multi_minus_single"] < first["ci95_hi"]
