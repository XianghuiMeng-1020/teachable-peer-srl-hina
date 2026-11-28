"""AI-PEER PROFILE after Class-D
exclusion, reported in THREE separate breakdowns:
  (a) ALL platform-recorded AI-peer interactions (A + B1 + B2 combined) --
      construct: 'platform-recorded interaction partner'.
  (b) MECHANISM-VERIFIED AI-peer interactions only (A + B1) -- these are the
      only AI_PEER edges for which literal/mechanistic evidence establishes
      explicit addressing.
  (c) UNCERTAIN-MECHANISM AI-peer interactions only (B2) -- platform-recorded
      but NOT described as explicit student addressing; explicit-vs-default
      routing is unresolved for these.
AI_PEER only exists in Multi-Agent sessions.
"""

import json

import pandas as pd

from srlhina.network.config import CLEANED, HINA_PROCESSES, RESULTS


def profile_for(ai_peer, label):
    raw_profile = (
        ai_peer.groupby("process")
        .agg(n_incidence_edges=("message_id", "count"), n_sessions_with_edge=("session_id", "nunique"))
        .reindex(HINA_PROCESSES)
        .fillna(0)
    )
    total = raw_profile["n_incidence_edges"].sum()
    raw_profile["pct_of_ai_peer_incidence"] = (100 * raw_profile["n_incidence_edges"] / total) if total > 0 else 0.0
    raw_profile = raw_profile.reset_index()
    raw_profile.insert(0, "breakdown", label)
    return raw_profile


def main():
    events = pd.read_csv(CLEANED / "hina_events_raw_full_final.csv")
    ai_peer_all = events[events["partner"] == "AI_PEER"].copy()
    assert (ai_peer_all["condition"] == "Multi-Agent").all()

    verified = ai_peer_all[
        ai_peer_all["evidence_class"].isin(["A_BOTH_LITERAL", "B1_MECHANISM_VERIFIED", "SINGLE_TARGET"])
    ]
    # SINGLE_TARGET AI_PEER edges are single-target messages whose only target is AI_PEER --
    # by construction those are literal (partner_assignment_rule == SINGLE_TARGET_EXPLICIT) or
    # a documented single-target rule; they are mechanism-verified/unambiguous by definition
    # (no multi-target ambiguity to resolve). Confirm explicitly:
    st = ai_peer_all[ai_peer_all["evidence_class"] == "SINGLE_TARGET"]
    print("SINGLE_TARGET AI_PEER partner_assignment_rule values:", st["partner_assignment_rule"].unique().tolist())

    uncertain = ai_peer_all[ai_peer_all["evidence_class"] == "B2_PLATFORM_RECORDED_AI_PEER_UNCERTAIN_MECHANISM"]

    frames = [
        profile_for(ai_peer_all, "ALL_PLATFORM_RECORDED"),
        profile_for(verified, "MECHANISM_VERIFIED_A_B1_AND_SINGLE_TARGET"),
        profile_for(uncertain, "UNCERTAIN_MECHANISM_B2"),
    ]
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(RESULTS / "ai_peer_profile_final_three_way.csv", index=False)

    summary = {
        "construct_label": "platform-recorded interaction partner",
        "n_ai_peer_edges_ALL_platform_recorded": int(len(ai_peer_all)),
        "n_ai_peer_edges_mechanism_verified_A_B1_plus_single_target": int(len(verified)),
        "n_ai_peer_edges_uncertain_mechanism_B2": int(len(uncertain)),
        "n_multi_agent_sessions_with_any_ai_peer_edge": int(ai_peer_all["session_id"].nunique()),
        "n_multi_agent_sessions_with_verified_ai_peer_edge": int(verified["session_id"].nunique()),
        "n_multi_agent_sessions_with_only_uncertain_ai_peer_edge": int(
            len(set(ai_peer_all["session_id"]) - set(verified["session_id"]))
        ),
        "raw_incidence_by_process_ALL": combined[combined["breakdown"] == "ALL_PLATFORM_RECORDED"]
        .set_index("process")["n_incidence_edges"]
        .to_dict(),
        "raw_incidence_by_process_VERIFIED": combined[
            combined["breakdown"] == "MECHANISM_VERIFIED_A_B1_AND_SINGLE_TARGET"
        ]
        .set_index("process")["n_incidence_edges"]
        .to_dict(),
        "raw_incidence_by_process_UNCERTAIN_B2": combined[combined["breakdown"] == "UNCERTAIN_MECHANISM_B2"]
        .set_index("process")["n_incidence_edges"]
        .to_dict(),
        "interpretation_note": (
            "B2 AI_PEER edges are platform-recorded interaction-partner signals (mentions_ta computed "
            "message-level, not from inherited history) but must NOT be described as explicit student "
            "addressing: whether the student clicked/typed the personalized AI_PEER chip name or the "
            "platform applied its documented substantive-turn fallback-summon default cannot be "
            "distinguished from the exported data for these 23 event-table edges (42 messages total, "
            "23 of which appear in the SRL-eligible event universe)."
        ),
    }
    print(json.dumps(summary, indent=2, default=str))
    (RESULTS / "ai_peer_profile_final_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print("AI-peer profile (three-way breakdown): DONE")


if __name__ == "__main__":
    main()
