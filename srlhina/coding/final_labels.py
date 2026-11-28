#!/usr/bin/env python3
"""Integrate agreed A/B labels with third-human adjudication.

Do NOT run until the completed adjudication packet has passed intake.
Does not overwrite original coder packets.
Does not compute condition comparisons or networks.
Does not recompute pre-adjudication reliability from adjudicated labels.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from srlhina.coding.packet_rules import load_packet, validate_pair
from srlhina.coding.validate_adjudication import load_packet as load_adj
from srlhina.paths import (
    ADJUDICATOR_PACKET,
    CODER_A_PACKET,
    CODER_B_PACKET,
    FINAL_LABELS_CSV,
)

FROZEN = {
    "n_double_coded": 1208,
    "n_agreements": 1078,
    "n_adjudicated_disagreements": 130,
    "pre_adjudication_raw_agreement": 0.892384,
    "pre_adjudication_cohen_kappa": 0.832256,
    "pre_adjudication_krippendorff_alpha_nominal": 0.831581,
}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--coder-a", default=str(CODER_A_PACKET))
    p.add_argument("--coder-b", default=str(CODER_B_PACKET))
    p.add_argument("--adjudication", default=str(ADJUDICATOR_PACKET))
    p.add_argument("--out", default=str(FINAL_LABELS_CSV))
    args = p.parse_args()

    df_a = load_packet(Path(args.coder_a))
    df_b = load_packet(Path(args.coder_b))
    errs = validate_pair(df_a, df_b)
    if errs:
        print("FULL_CORPUS_PACKET_VALIDATION_FAIL")
        for e in errs:
            print(" -", e)
        print("NO_FINAL_LABELS")
        return 2

    # Intake of adjudication is required but not imported as a subprocess here
    # so this script still refuses blank adjudicated cells.
    adj = load_adj(Path(args.adjudication))
    if adj["adjudicated_primary_srl_code"].astype(str).str.strip().eq("").any():
        print("ADJUDICATION_INCOMPLETE")
        print("NO_FINAL_LABELS")
        return 2

    a = df_a[["coding_id", "primary_srl_code"]].rename(columns={"primary_srl_code": "coder_A_primary"})
    b = df_b[["coding_id", "primary_srl_code"]].rename(columns={"primary_srl_code": "coder_B_primary"})
    out = a.merge(b, on="coding_id", how="inner", validate="one_to_one")
    if len(out) != FROZEN["n_double_coded"]:
        print(f"STOP: n={len(out)} != 1208")
        return 2
    out["coder_A_primary"] = out.coder_A_primary.str.strip()
    out["coder_B_primary"] = out.coder_B_primary.str.strip()
    out["agreement_flag"] = out.coder_A_primary == out.coder_B_primary
    n_ag = int(out.agreement_flag.sum())
    n_dis = int((~out.agreement_flag).sum())
    if n_ag != FROZEN["n_agreements"] or n_dis != FROZEN["n_adjudicated_disagreements"]:
        print(f"STOP: live agree/disagree {n_ag}/{n_dis} != frozen 1078/130")
        return 2

    adj_map = adj.set_index("coding_id")["adjudicated_primary_srl_code"].str.strip()
    missing = set(out.loc[~out.agreement_flag, "coding_id"]) - set(adj_map.index)
    if missing:
        print("STOP: adjudication missing coding_ids", sorted(missing)[:8])
        return 2
    extra = set(adj_map.index) - set(out.loc[~out.agreement_flag, "coding_id"])
    if extra:
        print("STOP: adjudication contains agreement items", sorted(extra)[:8])
        return 2

    out["adjudicated_primary"] = out.coding_id.map(adj_map)
    out.loc[out.agreement_flag, "adjudicated_primary"] = ""
    out["final_primary_srl_code"] = out.coder_A_primary.where(out.agreement_flag, out["adjudicated_primary"])
    if out.final_primary_srl_code.astype(str).str.strip().eq("").any():
        print("STOP: blank final labels")
        return 2

    out["n_double_coded"] = FROZEN["n_double_coded"]
    out["n_agreements"] = FROZEN["n_agreements"]
    out["n_adjudicated_disagreements"] = FROZEN["n_adjudicated_disagreements"]
    out["pre_adjudication_raw_agreement"] = FROZEN["pre_adjudication_raw_agreement"]
    out["pre_adjudication_cohen_kappa"] = FROZEN["pre_adjudication_cohen_kappa"]
    out["pre_adjudication_krippendorff_alpha_nominal"] = FROZEN["pre_adjudication_krippendorff_alpha_nominal"]

    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)
    print("WROTE", dest)
    print("n=1208")
    print("agreements_copied=1078")
    print("disagreements_from_adjudication=130")
    print("PRE_ADJUDICATION_RELIABILITY_UNCHANGED")
    print("NO_CONDITION_COMPARISON")
    return 0


if __name__ == "__main__":
    sys.exit(main())
