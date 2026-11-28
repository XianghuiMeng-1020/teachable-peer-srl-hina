"""PRIMARY-CLEANED event table.

Excludes the 15 Class-D (UNEXPLAINED / OTHER) MULTI_TARGET messages
identified in `audit/multi_target_measurement_final.md` from the
partner-specific HINA entirely. Retains Class A (both/all targets literal),
B1 (one literal + one structured-but-mechanism-verified via AIA co-targeting
ruling out the fallback default), and B2 (one literal + one structured with
irreducibly ambiguous AI_PEER mechanism -- retained per instruction, since
mentions_ta is a platform-recorded, current-message signal even though
explicit-vs-default routing cannot be distinguished for B2).

Does not modify the all-incidence event table; outputs go to the cleaned layer.
"""

import json

import pandas as pd

from srlhina.network.config import AUDIT, CLEANED, DERIVED


def main():
    cats = pd.read_csv(DERIVED / "multi_target_measurement_final_categories.csv")
    assert len(cats) == 213

    def has_mech(row, mech):
        d = json.loads(row["mechanism_by_target"])
        return mech in d.values()

    d_ids = set(cats[cats["category"] == "D"]["coding_id"])
    b_rows = cats[cats["category"] == "B"]
    b1_mask = b_rows.apply(lambda r: has_mech(r, "EXPLICIT_PERSONALIZED_NAME_UNRECOVERABLE"), axis=1)
    b1_ids = set(b_rows[b1_mask]["coding_id"])
    b2_ids = set(b_rows[~b1_mask]["coding_id"])
    a_ids = set(cats[cats["category"] == "A"]["coding_id"])

    assert len(d_ids) == 15, len(d_ids)
    assert len(b1_ids) == 117, len(b1_ids)
    assert len(b2_ids) == 42, len(b2_ids)
    assert len(a_ids) == 39, len(a_ids)
    assert len(a_ids | b1_ids | b2_ids | d_ids) == 213

    events = pd.read_csv(DERIVED / "hina_events_raw_full.csv")
    n_before = len(events)
    n_multi_target_msgs_before = events[events["k_targets_in_message"] > 1]["message_id"].nunique()

    cleaned = events[~events["message_id"].isin(d_ids)].copy()
    n_after = len(cleaned)
    n_multi_target_msgs_after = cleaned[cleaned["k_targets_in_message"] > 1]["message_id"].nunique()

    def tag(mid, k):
        if k == 1:
            return "SINGLE_TARGET"
        if mid in a_ids:
            return "A_BOTH_LITERAL"
        if mid in b1_ids:
            return "B1_MECHANISM_VERIFIED"
        if mid in b2_ids:
            return "B2_PLATFORM_RECORDED_AI_PEER_UNCERTAIN_MECHANISM"
        raise AssertionError(f"unclassified multi-target message {mid}")

    cleaned["evidence_class"] = [tag(mid, k) for mid, k in zip(cleaned["message_id"], cleaned["k_targets_in_message"])]

    CLEANED.mkdir(parents=True, exist_ok=True)
    out_path = CLEANED / "hina_events_raw_full_final.csv"
    cleaned.to_csv(out_path, index=False)

    checks = {
        "n_incidence_rows_before_v2": int(n_before),
        "n_incidence_rows_after_cleanup": int(n_after),
        "n_incidence_rows_removed": int(n_before - n_after),
        "n_multi_target_messages_before": int(n_multi_target_msgs_before),
        "n_multi_target_messages_after": int(n_multi_target_msgs_after),
        "n_class_D_messages_removed_total": len(d_ids),
        "n_class_D_messages_that_were_actually_in_event_table": int(len(d_ids & set(events["message_id"]))),
        "n_class_A": len(a_ids),
        "n_class_B1": len(b1_ids),
        "n_class_B2": len(b2_ids),
        "n_class_D": len(d_ids),
        "evidence_class_counts_in_cleaned_multitarget_rows": (
            cleaned[cleaned["k_targets_in_message"] > 1]
            .drop_duplicates("message_id")["evidence_class"]
            .value_counts()
            .to_dict()
        ),
        "session_count": int(cleaned["session_id"].nunique()),
    }
    print(json.dumps(checks, indent=2))
    AUDIT.mkdir(parents=True, exist_ok=True)
    (AUDIT / "final_cleaned_events_validation.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")

    assert checks["session_count"] == 30
    print(f"Wrote {out_path}")
    print("Primary-cleaned event table: PASS")


if __name__ == "__main__":
    main()
