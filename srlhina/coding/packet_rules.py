#!/usr/bin/env python3
"""Fail-closed rules for completed full-corpus packets. No silent coercion."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

PRIMARY7 = (
    "ORIENT_TASK",
    "PLAN",
    "MONITOR",
    "EVALUATE",
    "ADAPT",
    "TASK_WORK",
    "NO_SRL_EVIDENCE",
)
CONFIDENCE = ("HIGH", "MEDIUM", "LOW")
REQUIRED_N = 1208
REQUIRED_COLS = (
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
)
FORBIDDEN_COL = re.compile(
    r"condition|lbt|human_move|generative_depth|ai_response|ai_cognitive|"
    r"glat|pre_test|post_test|pre_total|post_total|session_id|participant|"
    r"source_message|speaker_id|regulation_target|multi_function|secondary_srl|"
    r"pilot_id",
    re.I,
)
FORBIDDEN_CELL = re.compile(
    r"\b(c2|c3|C2|C3)\b"
    r"|lbt_process|human_move_primary|generative_depth"
    r"|ai_response_move|ai_cognitive_demand"
    r"|pre_total|post_total|glat_v1",
    re.I,
)


def load_packet(path: Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".xlsx":
        df = pd.read_excel(path, sheet_name="coding", dtype=str)
    else:
        df = pd.read_csv(path, dtype=str)
    return df.fillna("")


def _cell(val) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    return str(val).strip()


def validate_single_packet(df: pd.DataFrame, name: str) -> list[str]:
    errs: list[str] = []
    extra = [c for c in df.columns if c not in REQUIRED_COLS]
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        errs.append(f"{name}: missing columns {missing}")
        return errs
    if extra:
        errs.append(f"{name}: unexpected columns {extra}")
    for col in df.columns:
        if FORBIDDEN_COL.search(str(col)):
            errs.append(f"{name}: forbidden column name {col}")
    n = len(df)
    if n != REQUIRED_N:
        errs.append(f"{name}: row count {n} != {REQUIRED_N}")
        return errs
    ids = [_cell(x) for x in df.coding_id]
    if any(x == "" for x in ids):
        errs.append(f"{name}: blank coding_id present")
    if len(set(ids)) != len(ids):
        dups = sorted({p for p in ids if ids.count(p) > 1})
        errs.append(f"{name}: duplicate coding_id {dups[:8]}")
    for i, rec in enumerate(df.to_dict("records"), start=2):
        cid = _cell(rec.get("coding_id"))
        primary = _cell(rec.get("primary_srl_code"))
        conf = _cell(rec.get("coder_confidence"))
        loc = f"{name}:{cid or f'ROW{i}'}"
        if primary == "":
            errs.append(f"{loc}: primary_srl_code is blank")
        elif primary not in PRIMARY7:
            errs.append(f"{loc}: illegal primary_srl_code {primary!r}")
        if conf == "":
            errs.append(f"{loc}: coder_confidence is blank")
        elif conf not in CONFIDENCE:
            errs.append(f"{loc}: illegal coder_confidence {conf!r}")
        for col, val in rec.items():
            if col.endswith("_text") or col == "coder_note":
                continue
            if FORBIDDEN_CELL.search(_cell(val)):
                errs.append(f"{loc}:{col}: forbidden token {val!r}")
    return errs


def validate_pair(df_a: pd.DataFrame, df_b: pd.DataFrame) -> list[str]:
    errs = validate_single_packet(df_a, "CODER_A")
    errs += validate_single_packet(df_b, "CODER_B")
    if any("row count" in e for e in errs):
        return errs
    ids_a = [_cell(x) for x in df_a.coding_id]
    ids_b = [_cell(x) for x in df_b.coding_id]
    if set(ids_a) != set(ids_b):
        only_a = sorted(set(ids_a) - set(ids_b))
        only_b = sorted(set(ids_b) - set(ids_a))
        errs.append(f"PAIR: coding_id sets differ only_A={only_a[:8]} only_B={only_b[:8]}")
    return errs
