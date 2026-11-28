#!/usr/bin/env python3
"""Refuse full-corpus coder packets that leak condition, outcomes, or old labels."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from srlhina.coding.packet_rules import (
    FORBIDDEN_CELL,
    FORBIDDEN_COL,
    REQUIRED_COLS,
    REQUIRED_N,
)
from srlhina.paths import PACKET_DIR

PACKETS = [
    PACKET_DIR / "coder_A_full_1208.xlsx",
    PACKET_DIR / "coder_A_full_1208.csv",
    PACKET_DIR / "coder_B_full_1208.xlsx",
    PACKET_DIR / "coder_B_full_1208.csv",
]


def check_csv(path: Path) -> list[str]:
    errs = []
    df = pd.read_csv(path, dtype=str).fillna("")
    if list(df.columns) != list(REQUIRED_COLS):
        errs.append(f"{path.name}: columns {list(df.columns)} != required")
    if len(df) != REQUIRED_N:
        errs.append(f"{path.name}: n={len(df)} != {REQUIRED_N}")
    for col in df.columns:
        if FORBIDDEN_COL.search(str(col)):
            errs.append(f"{path.name}: forbidden column {col}")
    for col in df.columns:
        if col.endswith("_text") or col == "coder_note":
            continue
        for i, val in enumerate(df[col].astype(str), start=2):
            if FORBIDDEN_CELL.search(val):
                errs.append(f"{path.name}:{col}:R{i}: forbidden token {val!r}")
    if df["primary_srl_code"].astype(str).str.strip().ne("").any():
        errs.append(f"{path.name}: primary_srl_code is not blank")
    return errs


def check_xlsx(path: Path) -> list[str]:
    errs = []
    wb = load_workbook(path, read_only=False, data_only=False)
    if wb.sheetnames != ["coding"]:
        errs.append(f"{path.name}: sheets {wb.sheetnames} != ['coding']")
    for name in wb.sheetnames:
        if wb[name].sheet_state != "visible":
            errs.append(f"{path.name}: hidden sheet {name!r}")
    ws = wb["coding"]
    header = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    if header != list(REQUIRED_COLS):
        errs.append(f"{path.name}: xlsx header mismatch {header}")
    n = 0
    for row in ws.iter_rows(min_row=2, values_only=True):
        n += 1
        rec = dict(zip(header, row))
        for key, val in rec.items():
            if val is None or str(key).endswith("_text") or key == "coder_note":
                continue
            if FORBIDDEN_CELL.search(str(val)):
                errs.append(f"{path.name}:{key}: forbidden token {val!r}")
        if rec.get("primary_srl_code") not in (None, ""):
            errs.append(f"{path.name}: prefilled primary_srl_code")
    if n != REQUIRED_N:
        errs.append(f"{path.name}: xlsx n={n} != {REQUIRED_N}")
    wb.close()
    return errs


def main() -> int:
    errs: list[str] = []
    frames = {}
    for path in PACKETS:
        if not path.exists():
            errs.append(f"missing {path}")
            continue
        if path.suffix == ".csv":
            errs.extend(check_csv(path))
            frames[path.name] = pd.read_csv(path, dtype=str).fillna("")
        else:
            errs.extend(check_xlsx(path))
    a = frames.get("coder_A_full_1208.csv")
    b = frames.get("coder_B_full_1208.csv")
    if a is not None and b is not None and not a.equals(b):
        errs.append("A/B csv content differs")
    if errs:
        print("FULL_CORPUS_LEAKAGE_FAIL")
        for e in errs:
            print(" -", e)
        return 1
    print("FULL_CORPUS_LEAKAGE_PASS")
    print("n=1208 identical A/B content")
    print("condition-label masked and outcome-masked coding")
    print("Not condition-blind: AGENT_PEER may remain visible in context text.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
