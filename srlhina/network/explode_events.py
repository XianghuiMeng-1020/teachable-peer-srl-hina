"""Build the raw full-incidence event table.

A message explicitly involving k
partners creates an observed edge to each of its k (PROCESS, PARTNER)
composite nodes (full incidence, weight 1 per edge in the RAW network).
MULTI_TARGET messages are exploded into k rows (one per indicated partner)
rather than excluded. AMBIGUOUS and NO_SRL_EVIDENCE remain excluded.

Output: derived/hina_events_raw_full.csv
Each row = one (message, partner) incidence. A message with k partners
contributes k rows sharing the same message_id (BY DESIGN -- this is the
explicit multi-target duplication policy, not an error).
"""

import json

import pandas as pd

from srlhina.network.config import AUDIT, DERIVED, HINA_PROCESSES, PARTNERS_ALL


def main():
    pa = pd.read_csv(DERIVED / "message_partner_assignment.csv")
    pa_srl = pa[pa["primary_srl_code"].isin(HINA_PROCESSES)].copy()

    single = pa_srl[pa_srl["partner_type"].isin(PARTNERS_ALL)].copy()
    single["student_session_id"] = (
        single["session_id"].astype(str) + "::" + single["student_id_within_session"].astype(str)
    )
    single_rows = pd.DataFrame(
        {
            "session_id": single["session_id"],
            "condition": single["condition"],
            "student_session_id": single["student_session_id"],
            "message_id": single["message_id"],
            "process": single["primary_srl_code"],
            "partner": single["partner_type"],
            "k_targets_in_message": 1,
            "partner_assignment_rule": single["partner_assignment_rule"],
            "sequence_index": single["sequence_index"],
            "timestamp": single["timestamp"],
        }
    )

    multi = pa_srl[pa_srl["partner_type"] == "MULTI_TARGET"].copy()
    multi["student_session_id"] = (
        multi["session_id"].astype(str) + "::" + multi["student_id_within_session"].astype(str)
    )
    exploded_rows = []
    for _, r in multi.iterrows():
        partners = [p for p in str(r["explicit_mentions"]).split(";") if p in PARTNERS_ALL]
        k = len(partners)
        for p in partners:
            exploded_rows.append(
                {
                    "session_id": r["session_id"],
                    "condition": r["condition"],
                    "student_session_id": r["student_session_id"],
                    "message_id": r["message_id"],
                    "process": r["primary_srl_code"],
                    "partner": p,
                    "k_targets_in_message": k,
                    "partner_assignment_rule": "multi_target_full_incidence_explode",
                    "sequence_index": r["sequence_index"],
                    "timestamp": r["timestamp"],
                }
            )
    multi_exploded = pd.DataFrame(exploded_rows)

    out = pd.concat([single_rows, multi_exploded], ignore_index=True)
    out["composite_node"] = out["process"] + "__" + out["partner"]
    out = out.sort_values(["session_id", "student_session_id", "sequence_index"])

    DERIVED.mkdir(parents=True, exist_ok=True)
    out_path = DERIVED / "hina_events_raw_full.csv"
    out.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(out)} incidence rows)")

    checks = {
        "n_incidence_rows": int(len(out)),
        "n_unique_messages": int(out["message_id"].nunique()),
        "n_single_target_messages": int(len(single_rows)),
        "n_multi_target_messages_exploded": int(multi["message_id"].nunique()),
        "n_multi_target_incidence_rows": int(len(multi_exploded)),
        "duplicated_message_ids_all_from_multi_target": bool(
            set(out[out["message_id"].duplicated(keep=False)]["message_id"]) == set(multi["message_id"])
        ),
        "no_NO_SRL_EVIDENCE": bool((out["process"] == "NO_SRL_EVIDENCE").sum() == 0),
        "no_AMBIGUOUS_partner": bool((out["partner"] == "AMBIGUOUS").sum() == 0),
        "ai_peer_only_multi_agent": bool(out[out["partner"] == "AI_PEER"]["condition"].eq("Multi-Agent").all()),
        "session_count": int(out["session_id"].nunique()),
        "k_targets_distribution": out.drop_duplicates("message_id")["k_targets_in_message"].value_counts().to_dict(),
    }
    print(json.dumps(checks, indent=2))
    AUDIT.mkdir(parents=True, exist_ok=True)
    (AUDIT / "v2_events_validation.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")

    assert checks["duplicated_message_ids_all_from_multi_target"], "unexpected message_id duplication source"
    assert checks["no_NO_SRL_EVIDENCE"]
    assert checks["ai_peer_only_multi_agent"]
    print("Incidence event table validation: PASS")


if __name__ == "__main__":
    main()
