#!/usr/bin/env python3
"""Build the 130-item third-human adjudication packet. Does not adjudicate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from srlhina.coding.packet_rules import load_packet, validate_pair
from srlhina.paths import (
    ADJUDICATION_DIR,
    CODER_A_PACKET,
    CODER_B_PACKET,
    MANIFEST_CSV,
    PRIVATE_DIR,
    RELIABILITY_DIR,
)

SEED = 20260913
EXPECTED_N = 1208
EXPECTED_DISAGREE = 130
EXPECTED_AGREE = 1078
FROZEN_RELIABILITY = {
    "n_double_coded": 1208,
    "n_agreements": 1078,
    "n_adjudicated_disagreements": 130,
    "pre_adjudication_raw_agreement": 0.892384,
    "pre_adjudication_cohen_kappa": 0.832256,
    "pre_adjudication_krippendorff_alpha_nominal": 0.831581,
}
PRIMARY_LIST = "ORIENT_TASK,PLAN,MONITOR,EVALUATE,ADAPT,TASK_WORK,NO_SRL_EVIDENCE"
VISIBLE_COLS = [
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
]


def frozen_disagree_ids() -> list[str]:
    lines = (RELIABILITY_DIR / "pre_adjudication_reliability.txt").read_text().splitlines()
    ids = []
    for ln in lines:
        if ln.startswith("DISAGREE "):
            ids.append(ln.split()[1])
    if len(ids) != EXPECTED_DISAGREE:
        raise SystemExit(f"STOP: frozen reliability list has {len(ids)} DISAGREE lines")
    return ids


def add_dropdowns(xlsx: Path) -> None:
    from openpyxl import load_workbook

    wb = load_workbook(xlsx)
    if wb.sheetnames != ["adjudication"]:
        raise SystemExit(f"{xlsx.name}: unexpected sheets {wb.sheetnames}")
    ws = wb["adjudication"]
    header = [c.value for c in ws[1]]
    col = header.index("adjudicated_primary_srl_code") + 1
    ws.data_validations.dataValidation = []
    letter = get_column_letter(col)
    dv = DataValidation(
        type="list",
        formula1=f'"{PRIMARY_LIST}"',
        allow_blank=False,
        showDropDown=False,
        showErrorMessage=True,
        errorTitle="Invalid code",
        error="Choose one of the seven frozen PRIMARY codes. Do not invent categories.",
    )
    dv.add(f"{letter}2:{letter}{ws.max_row}")
    ws.add_data_validation(dv)
    wb.save(xlsx)
    wb.close()


def main() -> None:
    df_a = load_packet(CODER_A_PACKET)
    df_b = load_packet(CODER_B_PACKET)
    errs = validate_pair(df_a, df_b)
    if errs:
        raise SystemExit("STOP: completed packets failed intake\n" + "\n".join(errs))

    frozen_ids = frozen_disagree_ids()
    ctx = [
        "coding_id",
        "context_2_actor",
        "context_2_text",
        "context_1_actor",
        "context_1_text",
        "target_speaker",
        "target_text",
        "stage",
    ]
    left = df_a[ctx + ["primary_srl_code"]].rename(columns={"primary_srl_code": "coder_A_primary"})
    right = df_b[["coding_id", "primary_srl_code"]].rename(columns={"primary_srl_code": "coder_B_primary"})
    m = left.merge(right, on="coding_id", how="inner", validate="one_to_one")
    if len(m) != EXPECTED_N:
        raise SystemExit(f"STOP: merged n={len(m)} != {EXPECTED_N}")
    a_lab = m.coder_A_primary.str.strip()
    b_lab = m.coder_B_primary.str.strip()
    disag_mask = a_lab != b_lab
    n_dis = int(disag_mask.sum())
    n_ag = int((~disag_mask).sum())
    if n_dis != EXPECTED_DISAGREE or n_ag != EXPECTED_AGREE:
        raise SystemExit(f"STOP: live A/B {n_ag} agree + {n_dis} disagree != 1078+130")
    live_ids = m.loc[disag_mask, "coding_id"].tolist()
    if set(live_ids) != set(frozen_ids):
        raise SystemExit("STOP: live disagreement IDs != frozen reliability DISAGREE list")
    print(f"ADJUDICATION_DISAGREEMENTS = {n_dis}")
    print(f"AGREEMENTS = {n_ag}")
    print(f"TOTAL = {n_ag + n_dis}")

    disag = m.loc[disag_mask].copy()
    disag = disag.set_index("coding_id").loc[frozen_ids].reset_index()
    rng = np.random.default_rng(SEED)
    swap = rng.integers(0, 2, size=len(disag))
    cand1, cand2, src1, src2 = [], [], [], []
    for rec, sw in zip(disag.itertuples(index=False), swap):
        if int(sw) == 0:
            cand1.append(rec.coder_A_primary)
            cand2.append(rec.coder_B_primary)
            src1.append("A")
            src2.append("B")
        else:
            cand1.append(rec.coder_B_primary)
            cand2.append(rec.coder_A_primary)
            src1.append("B")
            src2.append("A")
    disag["candidate_label_1"] = cand1
    disag["candidate_label_2"] = cand2
    disag["candidate_label_1_source_coder"] = src1
    disag["candidate_label_2_source_coder"] = src2
    disag["adjudication_id"] = [f"ADJ{i:03d}" for i in range(1, EXPECTED_DISAGREE + 1)]
    disag["adjudicated_primary_srl_code"] = ""
    disag["adjudicator_note"] = ""

    vis = disag[VISIBLE_COLS].copy()
    if vis.adjudicated_primary_srl_code.astype(str).str.strip().ne("").any():
        raise SystemExit("STOP: adjudication labels were prefilled")
    out_dir = ADJUDICATION_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "adjudicator_130.csv"
    xlsx_path = out_dir / "adjudicator_130.xlsx"
    vis.to_csv(csv_path, index=False)
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        vis.to_excel(writer, index=False, sheet_name="adjudication")
        ws = writer.book["adjudication"]
        ws.auto_filter.ref = ws.dimensions
        ws.freeze_panes = "A2"
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = 18
        ws.column_dimensions["D"].width = 48
        ws.column_dimensions["F"].width = 48
        ws.column_dimensions["H"].width = 48
    add_dropdowns(xlsx_path)
    vis[["adjudication_id", "coding_id"]].to_csv(out_dir / "frozen_adjudication_ids.csv", index=False)

    priv = pd.read_csv(MANIFEST_CSV, dtype=str)
    man = disag.merge(priv, on="coding_id", how="left", validate="one_to_one")
    if man.source_message_id.isna().any():
        raise SystemExit("STOP: some disagreement coding_id missing from private corpus manifest")
    manifest = pd.DataFrame(
        {
            "adjudication_id": man.adjudication_id,
            "coding_id": man.coding_id,
            "source_message_id": man.source_message_id,
            "condition": man.condition,
            "session_id": man.session_id,
            "sequence_index": man.sequence_index,
            "coder_A_primary": man.coder_A_primary,
            "coder_B_primary": man.coder_B_primary,
            "candidate_label_1": man.candidate_label_1,
            "candidate_label_2": man.candidate_label_2,
            "candidate_label_1_source_coder": man.candidate_label_1_source_coder,
            "candidate_label_2_source_coder": man.candidate_label_2_source_coder,
            "swap_seed": SEED,
        }
    )
    man_path = PRIVATE_DIR / "adjudication_manifest_private.csv"
    manifest.to_csv(man_path, index=False)
    design = {
        "swap_seed": SEED,
        "n_disagreements": EXPECTED_DISAGREE,
        "n_agreements_frozen": EXPECTED_AGREE,
        "n_total": EXPECTED_N,
        "n_candidate1_from_A": int((manifest.candidate_label_1_source_coder == "A").sum()),
        "n_candidate1_from_B": int((manifest.candidate_label_1_source_coder == "B").sum()),
        "frozen_reliability": FROZEN_RELIABILITY,
        "note": "Never give this mapping to the adjudicator.",
    }
    (PRIVATE_DIR / "adjudication_design_private.json").write_text(
        json.dumps(design, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("WROTE", xlsx_path)
    print("WROTE", csv_path)
    print("WROTE", man_path)


if __name__ == "__main__":
    main()
