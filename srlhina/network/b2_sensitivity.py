"""CONSERVATIVE B2 SENSITIVITY.

For the 42 Class-B2 messages only (irreducibly ambiguous AI_PEER mechanism):
remove the uncertain AI_PEER incidence row and re-derive k_targets_in_message
for that message's REMAINING (directly literal-or-mechanism-verified)
targets, so fractional mass is redistributed only among the
recoverable-evidence targets. Does NOT discard the whole message when
another partner is directly supported (e.g. a HUMAN_PEER;AI_PEER B2 message
keeps its HUMAN_PEER edge with full weight 1, becoming a single-target
event; an AI_ASSISTANT;AI_PEER;HUMAN_PEER B2 message -- if any existed --
would keep AI_ASSISTANT+HUMAN_PEER as a 2-target 1/2-1/2 event).

Recomputes the same 30-session shared-partner global comparison on this
conservative variant, starting from the PRIMARY-CLEANED (Class D excluded)
event table.
"""

import json

import pandas as pd

from srlhina.network import primary_test as primary_mod  # noqa: E402
from srlhina.network.config import AUDIT, CLEANED, COMMON_DIMS, DERIVED, RESULTS


def main():
    cats = pd.read_csv(DERIVED / "multi_target_measurement_final_categories.csv")

    def has_mech(row, mech):
        d = json.loads(row["mechanism_by_target"])
        return mech in d.values()

    b_rows = cats[cats["category"] == "B"]
    b1_mask = b_rows.apply(lambda r: has_mech(r, "EXPLICIT_PERSONALIZED_NAME_UNRECOVERABLE"), axis=1)
    b2_ids = set(b_rows[~b1_mask]["coding_id"])
    assert len(b2_ids) == 42

    events = pd.read_csv(CLEANED / "hina_events_raw_full_final.csv")
    n_b2_in_events = events[events["message_id"].isin(b2_ids)]["message_id"].nunique()

    # Drop the AI_PEER row for each B2 message; recompute k for its surviving rows.
    is_b2 = events["message_id"].isin(b2_ids)
    drop_mask = is_b2 & (events["partner"] == "AI_PEER")
    n_dropped = int(drop_mask.sum())
    conservative = events[~drop_mask].copy()

    new_k = conservative.groupby("message_id")["message_id"].transform("count")
    changed = conservative["message_id"].isin(b2_ids) & (conservative["k_targets_in_message"] != new_k)
    n_k_adjusted = int(changed.sum())
    conservative.loc[conservative["message_id"].isin(b2_ids), "k_targets_in_message"] = new_k[
        conservative["message_id"].isin(b2_ids)
    ]

    out_path = CLEANED / "hina_events_conservative_b2.csv"
    conservative.to_csv(out_path, index=False)

    checks = {
        "n_B2_messages_total": len(b2_ids),
        "n_B2_messages_in_cleaned_event_table": int(n_b2_in_events),
        "n_AI_PEER_rows_dropped": n_dropped,
        "n_rows_with_k_adjusted": n_k_adjusted,
        "n_incidence_rows_before": int(len(events)),
        "n_incidence_rows_after": int(len(conservative)),
    }
    print(json.dumps(checks, indent=2))
    AUDIT.mkdir(parents=True, exist_ok=True)
    (AUDIT / "final_b2_sensitivity_construction.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")

    # Sanity: fractional mass per message must still sum to 1 (each B2 message's remaining
    # target(s) absorb the full unit mass).
    import numpy as np

    frac_check = conservative.copy()
    frac_check["frac_weight"] = 1.0 / frac_check["k_targets_in_message"]
    per_msg = frac_check.groupby("message_id")["frac_weight"].sum()
    assert np.allclose(per_msg.to_numpy(), 1.0)

    shared, norm = primary_mod.build_fractional_sessions(conservative, "conservative_b2")
    multi = shared[shared["condition"] == "Multi-Agent"]
    single = shared[shared["condition"] == "Single-Agent"]

    result = primary_mod.global_test(
        multi[COMMON_DIMS].to_numpy(dtype=float),
        single[COMMON_DIMS].to_numpy(dtype=float),
        "CONSERVATIVE_B2_SENSITIVITY_n30",
    )
    print(json.dumps(result, indent=2))
    (RESULTS / "conservative_b2_global_test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    means_df = primary_mod.local_descriptive(multi, single, "conservative_b2")
    print(means_df.to_string())

    print("Conservative B2 sensitivity: DONE")


if __name__ == "__main__":
    main()
