#!/usr/bin/env python3
"""Verify the private manifest can reconstruct session sequences. No network. No labels."""

from __future__ import annotations

import sys

import pandas as pd

from srlhina.paths import MANIFEST_CSV as MAN


def main() -> int:
    if not MAN.exists():
        print("SEQUENCE_READINESS_FAIL missing manifest")
        return 1
    m = pd.read_csv(MAN, dtype=str).fillna("")
    errs: list[str] = []
    if len(m) != 1208:
        errs.append(f"manifest n={len(m)} != 1208")
    if m.coding_id.duplicated().any() or m.source_message_id.duplicated().any():
        errs.append("duplicate coding_id or source_message_id")
    cond = m.condition.str.lower()
    if int((cond == "c2").sum()) != 574 or int((cond == "c3").sum()) != 634:
        errs.append(f"condition counts {cond.value_counts().to_dict()}")

    n_ok_session = 0
    n_ok_speaker = 0
    for sid, g in m.groupby("session_id", sort=False):
        gg = g.copy()
        gg["_seq"] = pd.to_numeric(gg.sequence_index, errors="coerce")
        gg["_h"] = pd.to_numeric(gg.human_turn_index_in_session, errors="coerce")
        gg = gg.sort_values(["_seq", "timestamp_utc"])
        expected = list(range(len(gg)))
        if gg["_h"].tolist() != expected:
            errs.append(f"{sid}: cannot rebuild chronological human-turn sequence")
        else:
            n_ok_session += 1
        for sp, sg in gg.groupby("speaker_id"):
            ss = sg.sort_values(["_seq", "timestamp_utc"])
            exp = list(range(len(ss)))
            got = pd.to_numeric(ss.human_turn_index_in_speaker, errors="coerce").tolist()
            if got != exp:
                errs.append(f"{sid}/{sp}: cannot rebuild speaker-specific sequence")
            else:
                n_ok_speaker += 1

    print("sessions_reconstructable", n_ok_session)
    print("speaker_streams_reconstructable", n_ok_speaker)
    print("NOTE: primary SRL code sequences cannot exist until both packets are coded and adjudicated.")
    print("NOTE: no ONA window, edge normalization, inferential test, or software is selected.")
    if errs:
        print("SEQUENCE_READINESS_FAIL")
        for e in errs:
            print(" -", e)
        return 1
    print("SEQUENCE_READINESS_PASS")
    print("reconstruction_keys=session chronological human-turn index; speaker chronological index")
    print("network_order_source=private manifest, not workbook row order")
    return 0


if __name__ == "__main__":
    sys.exit(main())
