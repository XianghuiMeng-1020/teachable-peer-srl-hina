"""Shared helpers for building coder-facing packets from the dialogue-event table."""

from __future__ import annotations

import re

import pandas as pd

from srlhina.paths import META_CSV, export_csv

EXPECTED = {"c2": 574, "c3": 634, "total": 1208}


def display_actor(actor_type: str) -> str:
    if actor_type == "human":
        return "HUMAN"
    if actor_type == "AIA":
        return "AGENT_ASSIST"
    if actor_type == "TA":
        return "AGENT_PEER"
    return "UNKNOWN"


_ID_IN_TEXT = re.compile(
    r"P\d{2,4}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
    re.I,
)


def load_universe() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (human-message universe, all dialogue turns) with message text joined in."""
    meta = pd.read_csv(META_CSV)
    msgs = pd.read_csv(export_csv("messages.csv"))
    human = meta[(meta.condition.isin(["c2", "c3"])) & (meta.actor_type == "human")].copy()
    counts = human.condition.value_counts().to_dict()
    if len(human) != EXPECTED["total"] or counts.get("c2") != EXPECTED["c2"] or counts.get("c3") != EXPECTED["c3"]:
        raise SystemExit(f"STOP: universe {len(human)} {counts} != expected {EXPECTED}.")
    if human.source_message_id.nunique() != len(human) or human.source_message_id.isna().any():
        raise SystemExit("STOP: source_message_id is not a unique complete identifier.")
    for col in ["session_id", "source_actor_id", "timestamp_utc", "sequence_index", "stage"]:
        if human[col].isna().any():
            raise SystemExit(f"STOP: missing {col} in candidate universe.")
    joined = human.merge(
        msgs[["message_id", "message_content"]],
        left_on="source_message_id",
        right_on="message_id",
        how="left",
        validate="one_to_one",
    )
    if joined.message_content.isna().any():
        raise SystemExit("STOP: some human turns have no message text after join.")
    all_dlg = meta.merge(
        msgs[["message_id", "message_content"]],
        left_on="source_message_id",
        right_on="message_id",
        how="left",
    )
    return joined, all_dlg


def speaker_map_for_session(session_rows: pd.DataFrame) -> dict[str, str]:
    humans = session_rows[session_rows.actor_type == "human"].sort_values(["sequence_index", "timestamp_utc"])
    labels: dict[str, str] = {}
    letters = "ABCDEFGH"
    i = 0

    def add(raw: str) -> None:
        nonlocal i
        if raw is None or (isinstance(raw, float) and pd.isna(raw)):
            return
        raw_s = str(raw)
        if not raw_s:
            return
        for k, lab in labels.items():
            if str(k).lower() == raw_s.lower():
                labels[raw_s] = lab
                return
        if i >= len(letters):
            labels[raw_s] = f"HUMAN_{i + 1}"
            i += 1
            return
        labels[raw_s] = f"HUMAN_{letters[i]}"
        i += 1

    for actor in humans.source_actor_id:
        add(actor)
    for text in session_rows.message_content.fillna("").astype(str):
        for hit in _ID_IN_TEXT.findall(text):
            add(hit)
    return labels


def anonymize_text(text: str, id_map: dict[str, str]) -> str:
    if not isinstance(text, str) or not text:
        return "" if text is None or (isinstance(text, float) and pd.isna(text)) else str(text)
    out = text
    for raw, lab in sorted(id_map.items(), key=lambda kv: -len(str(kv[0]))):
        raw_s = str(raw)
        if not raw_s:
            continue
        out = out.replace(f"@{raw_s}", f"@{lab}")
        out = out.replace(raw_s, lab)
    out = re.sub(r"@AI\s*\u540c\u4f34", "@AGENT_PEER", out)
    out = re.sub(r"@AI\s*\u52a9\u624b", "@AGENT_ASSIST", out)
    out = re.sub(r"@\u6211\b", "@AGENT_ASSIST", out)
    return out
