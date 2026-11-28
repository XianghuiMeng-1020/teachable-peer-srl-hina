"""Normalize dialogue-like events. No pedagogical coding happens here."""

from __future__ import annotations

import pandas as pd

from srlhina.paths import export_csv


def parse_utc(values):
    """Parse ISO-8601 timestamps to UTC. Invalid values become NaT; nothing is imputed."""
    return pd.to_datetime(values, utc=True, errors="coerce")


def build_dialogue_events() -> tuple[pd.DataFrame, dict]:
    messages = pd.read_csv(export_csv("messages.csv"))
    messages["sent_at_utc"] = parse_utc(messages["sent_at"])
    messages["saved_at_utc"] = parse_utc(messages["saved_at"])
    messages["displayed_at_utc"] = parse_utc(messages["displayed_at"])

    events = pd.DataFrame(
        {
            "session_id": messages["_session_id"],
            "condition": messages["_condition"].astype(str).str.lower(),
            "source_session_name": messages["_session_name"],
            "source_table": "messages.csv",
            "source_message_id": messages["message_id"],
            "source_event_id": messages["event_id"],
            "source_row_index": range(len(messages)),
            "raw_timestamp": messages["sent_at"],
            "timestamp_utc": messages["sent_at_utc"],
            "actor_type": messages["sender_type"],
            "source_actor_id": messages["sender_id"],
            "human_role": messages["human_role"],
            "target_type": messages["target_type"],
            "target_id": messages["target_id"],
            "event_type": "message",
            "message_content": messages["message_content"],
            "mentions_ta": messages["mentions_ta"],
            "mentions_aia": messages["mentions_aia"],
            "triggered_agent": messages["triggered_agent"],
            "reply_to_message_id": messages["reply_to_message_id"],
            "generation_id": messages["generation_id"],
            "stage": messages["stage"],
            "greeting": messages["greeting"],
            "proactive": messages["proactive"],
            "edited": messages["edited"],
            "deleted": messages["deleted"],
        }
    )
    events = events.sort_values(["session_id", "timestamp_utc", "source_message_id"], kind="mergesort")
    events["sequence_index"] = events.groupby("session_id").cumcount()
    events["timestamp_missing"] = events["timestamp_utc"].isna()
    events["prev_ts"] = events.groupby("session_id")["timestamp_utc"].shift(1)
    events["out_of_order"] = (
        events["timestamp_utc"].notna() & events["prev_ts"].notna() & (events["timestamp_utc"] < events["prev_ts"])
    )
    events["tie_with_previous"] = (
        events["timestamp_utc"].notna() & events["prev_ts"].notna() & (events["timestamp_utc"] == events["prev_ts"])
    )
    content_key = (
        events["session_id"].astype(str)
        + "||"
        + events["actor_type"].astype(str)
        + "||"
        + events["message_content"].fillna("").astype(str)
    )
    events["exact_content_dup_in_session"] = content_key.duplicated(keep=False)

    notes = {
        "n_events": int(len(events)),
        "n_sessions": int(events["session_id"].nunique()),
        "by_condition": events.groupby("condition").size().to_dict(),
        "by_actor_type": events.groupby("actor_type").size().to_dict(),
        "by_condition_actor": events.groupby(["condition", "actor_type"]).size().to_dict(),
        "target_type_all_null": bool(events["target_type"].isna().all()),
        "n_missing_timestamps": int(events["timestamp_missing"].sum()),
        "n_out_of_order": int(events["out_of_order"].sum()),
        "n_timestamp_ties": int(events["tie_with_previous"].sum()),
        "n_greeting": int(events["greeting"].fillna(False).sum()),
        "n_proactive": int(events["proactive"].fillna(False).sum()),
        "n_deleted": int(events["deleted"].fillna(False).sum()),
        "timezone_inference": (
            "Vendor dataDictionary states ISO-8601 UTC with trailing Z. "
            "Experiment config timezone is Asia/Shanghai. "
            "Normalized timestamps are UTC. Raw strings are retained."
        ),
        "ordering_reconstructable": bool(events["timestamp_missing"].sum() == 0),
        "authoritative_source": "messages (discussion is a deprecated alias and was not unioned)",
    }
    events = events.drop(columns=["prev_ts"])
    return events, notes
