#!/usr/bin/env python3
"""Build the formal full-corpus SRL coding packets. Does not assign SRL labels."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from srlhina.coding.workspace import (
    EXPECTED,
    anonymize_text,
    display_actor,
    load_universe,
    speaker_map_for_session,
)
from srlhina.paths import MANIFEST_CSV, PACKET_DIR, PRIVATE_DIR

PRESENTATION_SEED = 20260912
REQUIRED_N = 1208
PACKET_COLS = [
    "coding_id",
    "context_2_actor",
    "context_2_text",
    "context_1_actor",
    "context_1_text",
    "target_speaker",
    "target_text",
    "stage",
    "primary_srl_code",
    "coder_confidence",
    "coder_note",
]
PRIMARY_LIST = "ORIENT_TASK,PLAN,MONITOR,EVALUATE,ADAPT,TASK_WORK,NO_SRL_EVIDENCE"
CONF_LIST = "HIGH,MEDIUM,LOW"


def add_sequence_helpers(human: pd.DataFrame) -> pd.DataFrame:
    out = human.copy()
    out = out.sort_values(["session_id", "sequence_index", "timestamp_utc"]).reset_index(drop=True)
    out["human_turn_index_in_session"] = out.groupby("session_id").cumcount()
    out["n_human_in_session"] = out.groupby("session_id").source_message_id.transform("count")
    out["human_turn_index_in_speaker"] = out.groupby(["session_id", "source_actor_id"], sort=False).cumcount()
    out["n_human_by_speaker"] = out.groupby(["session_id", "source_actor_id"]).source_message_id.transform("count")
    return out


def sequence_anomalies(human: pd.DataFrame, all_dlg: pd.DataFrame) -> list[str]:
    notes: list[str] = []
    if human.source_message_id.duplicated().any():
        notes.append("duplicate source_message_id in human universe")
    if human[["session_id", "sequence_index"]].duplicated().any():
        notes.append("duplicate (session_id, sequence_index) among human turns")
    if human.session_id.isna().any() or (human.session_id.astype(str).str.strip() == "").any():
        notes.append("missing session_id")
    if human.source_actor_id.isna().any() or (human.source_actor_id.astype(str).str.strip() == "").any():
        notes.append("missing speaker ID")
    if human.timestamp_utc.isna().any():
        notes.append("missing timestamp_utc")
    if human.sequence_index.isna().any():
        notes.append("missing sequence_index")
    if human.stage.isna().any() or (human.stage.astype(str).str.strip() == "").any():
        notes.append("missing stage")
    if human.message_content.isna().any():
        notes.append("missing target human text")

    for sid, g in human.groupby("session_id", sort=False):
        gg = g.sort_values(["sequence_index", "timestamp_utc"])
        seq = gg.sequence_index.astype(int).tolist()
        if seq != sorted(seq):
            notes.append(f"session {sid}: human sequence_index not sortable-monotonic")
        ts = pd.to_datetime(gg.timestamp_utc, utc=True, errors="coerce")
        if ts.isna().any():
            notes.append(f"session {sid}: unparsable timestamp")
        elif not ts.is_monotonic_increasing:
            notes.append(f"session {sid}: human timestamps not monotonic vs chronological sort")
        if gg.human_turn_index_in_session.tolist() != list(range(len(gg))):
            notes.append(f"session {sid}: human_turn_index_in_session not 0..n-1")
        for sp, sg in gg.groupby("source_actor_id"):
            if sg.human_turn_index_in_speaker.tolist() != list(range(len(sg))):
                notes.append(f"session {sid} speaker {sp}: speaker index not 0..n-1")

    prior_map: dict[str, list[int]] = {}
    for sid, g in all_dlg.groupby("session_id", sort=False):
        prior_map[sid] = sorted(int(x) for x in g.sequence_index.tolist())
    prior_counts = []
    for rec in human.itertuples(index=False):
        seqs = prior_map[rec.session_id]
        rec_seq = int(rec.sequence_index)
        prior_counts.append(sum(s < rec_seq for s in seqs))
    human["preceding_dialogue_turns_available"] = prior_counts
    if (human.preceding_dialogue_turns_available < 0).any():
        notes.append("negative preceding-turn counts")
    return notes


def context_from_table(sess: pd.DataFrame, seq: int, id_map: dict[str, str]) -> dict:
    prior = sess[sess.sequence_index < seq]
    c1 = prior.iloc[-1] if len(prior) >= 1 else None
    c2 = prior.iloc[-2] if len(prior) >= 2 else None

    def pack(row, prefix):
        if row is None:
            return {f"{prefix}_actor": "", f"{prefix}_text": ""}
        if row.actor_type == "human":
            actor = id_map.get(row.source_actor_id, "HUMAN")
        else:
            actor = display_actor(row.actor_type)
        return {
            f"{prefix}_actor": actor,
            f"{prefix}_text": anonymize_text(row.message_content, id_map),
        }

    out = {}
    out.update(pack(c2, "context_2"))
    out.update(pack(c1, "context_1"))
    return out


def build_visible_row(row, session_tables, session_maps) -> dict:
    id_map = session_maps[row.session_id]
    ctx = context_from_table(session_tables[row.session_id], int(row.sequence_index), id_map)
    speaker = id_map.get(row.source_actor_id, "HUMAN")
    return {
        "coding_id": row.coding_id,
        "context_2_actor": ctx["context_2_actor"],
        "context_2_text": ctx["context_2_text"],
        "context_1_actor": ctx["context_1_actor"],
        "context_1_text": ctx["context_1_text"],
        "target_speaker": speaker,
        "target_text": anonymize_text(row.message_content, id_map),
        "stage": row.stage if pd.notna(row.stage) else "",
        "primary_srl_code": "",
        "coder_confidence": "",
        "coder_note": "",
    }


def add_dropdowns(xlsx: Path) -> None:
    from openpyxl import load_workbook

    wb = load_workbook(xlsx)
    if wb.sheetnames != ["coding"]:
        raise SystemExit(f"{xlsx.name}: unexpected sheets {wb.sheetnames}")
    ws = wb["coding"]
    header = [c.value for c in ws[1]]
    col_primary = header.index("primary_srl_code") + 1
    col_conf = header.index("coder_confidence") + 1
    ws.data_validations.dataValidation = []
    max_row = ws.max_row
    for col, csv, allow_blank in (
        (col_primary, PRIMARY_LIST, False),
        (col_conf, CONF_LIST, False),
    ):
        letter = get_column_letter(col)
        dv = DataValidation(
            type="list",
            formula1=f'"{csv}"',
            allow_blank=allow_blank,
            showDropDown=False,
            showErrorMessage=True,
            errorTitle="Invalid code",
            error="Choose a value from the list. Do not invent categories.",
        )
        dv.add(f"{letter}2:{letter}{max_row}")
        ws.add_data_validation(dv)
    wb.save(xlsx)
    wb.close()


def write_packet(df: pd.DataFrame, xlsx: Path, csv: Path) -> None:
    vis = df[PACKET_COLS].copy()
    vis.to_csv(csv, index=False)
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        vis.to_excel(writer, index=False, sheet_name="coding")
        ws = writer.book["coding"]
        ws.auto_filter.ref = ws.dimensions
        ws.freeze_panes = "A2"
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = 18
        ws.column_dimensions["C"].width = 48
        ws.column_dimensions["E"].width = 48
        ws.column_dimensions["G"].width = 48
    add_dropdowns(xlsx)


def main() -> None:
    human, all_dlg = load_universe()
    counts = human.condition.value_counts().to_dict()
    if len(human) != REQUIRED_N or counts.get("c2") != EXPECTED["c2"] or counts.get("c3") != EXPECTED["c3"]:
        raise SystemExit(f"STOP: universe {len(human)} {counts} != {EXPECTED}. Do not change the denominator.")

    human = add_sequence_helpers(human)
    anomalies = sequence_anomalies(human, all_dlg)
    if any("duplicate" in a or "missing" in a for a in anomalies):
        raise SystemExit("STOP: fatal universe/sequence error: " + "; ".join(anomalies))

    session_maps = {sid: speaker_map_for_session(g) for sid, g in all_dlg.groupby("session_id")}
    session_tables = {
        sid: g.sort_values(["sequence_index", "timestamp_utc"]).reset_index(drop=True)
        for sid, g in all_dlg.groupby("session_id")
    }

    rng = np.random.default_rng(PRESENTATION_SEED)
    order = rng.permutation(len(human))
    display = human.iloc[order].copy().reset_index(drop=True)
    display["packet_order"] = np.arange(REQUIRED_N)
    display["coding_id"] = [f"SRL{i:04d}" for i in range(1, REQUIRED_N + 1)]
    id_map = display.set_index("source_message_id")[["coding_id", "packet_order"]]
    human = human.merge(id_map, left_on="source_message_id", right_index=True, how="left", validate="one_to_one")
    if human.coding_id.isna().any() or human.coding_id.duplicated().any():
        raise SystemExit("STOP: coding_id mapping failed")

    vis = pd.DataFrame([build_visible_row(r, session_tables, session_maps) for r in display.itertuples(index=False)])
    if list(vis.columns) != PACKET_COLS:
        raise SystemExit(f"STOP: visible columns {list(vis.columns)}")
    if vis.primary_srl_code.astype(str).str.strip().ne("").any():
        raise SystemExit("STOP: PRIMARY was prefilled")
    if len(vis) != REQUIRED_N:
        raise SystemExit(f"STOP: visible n={len(vis)}")

    out_dir = PACKET_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    write_packet(vis, out_dir / "coder_A_full_1208.xlsx", out_dir / "coder_A_full_1208.csv")
    write_packet(vis, out_dir / "coder_B_full_1208.xlsx", out_dir / "coder_B_full_1208.csv")

    man = human.sort_values(["session_id", "sequence_index", "timestamp_utc"]).copy()
    manifest = pd.DataFrame(
        {
            "coding_id": man.coding_id.values,
            "source_message_id": man.source_message_id.values,
            "source_row_index": man.source_row_index.values,
            "source_event_id": man.source_event_id.values,
            "condition": man.condition.values,
            "session_id": man.session_id.values,
            "source_session_name": man.source_session_name.values,
            "speaker_id": man.source_actor_id.values,
            "timestamp_utc": man.timestamp_utc.values,
            "sequence_index": man.sequence_index.values,
            "stage": man.stage.values,
            "human_turn_index_in_session": man.human_turn_index_in_session.values,
            "human_turn_index_in_speaker": man.human_turn_index_in_speaker.values,
            "n_human_in_session": man.n_human_in_session.values,
            "n_human_by_speaker": man.n_human_by_speaker.values,
            "packet_order": man.packet_order.values,
            "preceding_dialogue_turns_available": man.preceding_dialogue_turns_available.values,
        }
    )
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    man_path = MANIFEST_CSV
    manifest.to_csv(man_path, index=False)

    prior = human.preceding_dialogue_turns_available
    design = {
        "presentation_seed": PRESENTATION_SEED,
        "presentation_rule": "one deterministic permutation of all 1208 items; A and B share the same order",
        "coding_id_rule": "SRL0001..SRL1208 assigned in workbook presentation order",
        "manifest_order": "chronological by session_id, sequence_index, timestamp_utc",
        "universe": EXPECTED,
        "n_sessions_c2": int(human.loc[human.condition == "c2", "session_id"].nunique()),
        "n_sessions_c3": int(human.loc[human.condition == "c3", "session_id"].nunique()),
        "preceding_context": {
            "n_with_0_prior_dialogue_turns": int((prior == 0).sum()),
            "n_with_1_prior_dialogue_turn": int((prior == 1).sum()),
            "n_with_2_or_more": int((prior >= 2).sum()),
        },
        "sequence_notes": anomalies,
        "note": "Never give this file or the manifest to coders. Network order is rebuilt from the manifest, not workbook row order.",
    }
    (PRIVATE_DIR / "full_corpus_design_private.json").write_text(
        json.dumps(design, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(design, indent=2, ensure_ascii=False))
    print("WROTE", out_dir / "coder_A_full_1208.xlsx")
    print("WROTE", out_dir / "coder_B_full_1208.xlsx")
    print("WROTE", man_path)


if __name__ == "__main__":
    main()
