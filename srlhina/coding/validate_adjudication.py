#!/usr/bin/env python3
"""Intake checker for the completed 130-item adjudication packet. No condition diffs."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

from srlhina.paths import ADJUDICATION_DIR, ADJUDICATOR_PACKET

PRIMARY7 = (
    "ORIENT_TASK",
    "PLAN",
    "MONITOR",
    "EVALUATE",
    "ADAPT",
    "TASK_WORK",
    "NO_SRL_EVIDENCE",
)
REQUIRED_N = 130
REQUIRED_COLS = (
    "adjudication_id",
    "coding_id",
    "context_2_actor",
    "context_2_text",
    "context_1_actor",
    "context_1_text",
    "target_speaker",
    "target_text",
    "stage",
    "candidate_label_1",
    "candidate_label_2",
    "adjudicated_primary_srl_code",
    "adjudicator_note",
)
FORBIDDEN_COL = re.compile(
    r"condition|lbt|human_move|generative_depth|ai_response|ai_cognitive|"
    r"glat|pre_test|post_test|pre_total|post_total|session_id|participant|"
    r"source_message|speaker_id|coder_[ab]|confidence|reliability|kappa|alpha",
    re.I,
)
FORBIDDEN_CELL = re.compile(
    r"\b(c2|c3|C2|C3)\b"
    r"|lbt_process|human_move_primary|generative_depth"
    r"|ai_response_move|ai_cognitive_demand"
    r"|pre_total|post_total|glat_v1"
    r"|coder\s*[ab]\b",
    re.I,
)


def load_packet(path: Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".xlsx":
        df = pd.read_excel(path, sheet_name="adjudication", dtype=str)
    else:
        df = pd.read_csv(path, dtype=str)
    return df.fillna("")


def _cell(val) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    return str(val).strip()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--packet", default=str(ADJUDICATOR_PACKET))
    args = p.parse_args()
    df = load_packet(Path(args.packet))
    frozen = pd.read_csv(ADJUDICATION_DIR / "frozen_adjudication_ids.csv", dtype=str)
    frozen_ids = list(frozen.adjudication_id)
    errs: list[str] = []
    extra = [c for c in df.columns if c not in REQUIRED_COLS]
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        errs.append(f"missing columns {missing}")
    if extra:
        errs.append(f"unexpected columns {extra}")
    for col in df.columns:
        if FORBIDDEN_COL.search(str(col)):
            errs.append(f"forbidden column name {col}")
    if len(df) != REQUIRED_N:
        errs.append(f"row count {len(df)} != {REQUIRED_N}")
        print("ADJUDICATION_PACKET_VALIDATION_FAIL")
        for e in errs:
            print(" -", e)
        return 2
    ids = [_cell(x) for x in df.adjudication_id]
    if any(x == "" for x in ids):
        errs.append("blank adjudication_id present")
    if len(set(ids)) != len(ids):
        errs.append("duplicate adjudication_id")
    if set(ids) != set(frozen_ids):
        errs.append("adjudication_id set != frozen 130-item set")
    cids = [_cell(x) for x in df.coding_id]
    if set(cids) != set(frozen.coding_id):
        errs.append("coding_id set != frozen disagreement set")
    for i, rec in enumerate(df.to_dict("records"), start=2):
        aid = _cell(rec.get("adjudication_id"))
        lab = _cell(rec.get("adjudicated_primary_srl_code"))
        loc = f"{aid or f'ROW{i}'}"
        if lab == "":
            errs.append(f"{loc}: adjudicated_primary_srl_code is blank")
        elif lab not in PRIMARY7:
            errs.append(f"{loc}: illegal adjudicated_primary_srl_code {lab!r}")
        for col, val in rec.items():
            if col.endswith("_text") or col == "adjudicator_note":
                continue
            if FORBIDDEN_CELL.search(_cell(val)):
                errs.append(f"{loc}:{col}: forbidden token {val!r}")
    if errs:
        print("ADJUDICATION_PACKET_VALIDATION_FAIL")
        for e in errs:
            print(" -", e)
        return 2
    print("ADJUDICATION_PACKET_VALIDATION_PASS")
    print("n=130")
    print("agreements_not_in_packet=True")
    return 0


if __name__ == "__main__":
    sys.exit(main())
