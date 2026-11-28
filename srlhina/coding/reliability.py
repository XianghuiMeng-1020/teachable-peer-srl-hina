#!/usr/bin/env python3
"""Score completed full-corpus A/B packets after fail-closed validation.

Does not assign labels. Does not split by condition. Does not halt the project
on the historical .80/.75/.75 benchmark; continuation is a separate decision.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
from pathlib import Path

import pandas as pd

from srlhina.coding.packet_rules import PRIMARY7, REQUIRED_N, load_packet, validate_pair
from srlhina.coding.reliability_metrics import (
    ALPHA_MIN,
    ALPHA_UNDEFINED_REASON,
    KAPPA_MIN,
    KAPPA_UNDEFINED_REASON,
    RAW_MIN,
    category_cells,
    cohen_kappa,
    finite,
    gate_status,
    is_degenerate_label_distribution,
    krippendorff_alpha_nominal,
)
from srlhina.paths import CODER_A_PACKET, CODER_B_PACKET, RELIABILITY_DIR


def _fmt(x: float) -> str:
    return "NA" if not finite(x) else f"{x:.6f}"


def _score() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--coder-a", default=str(CODER_A_PACKET))
    p.add_argument("--coder-b", default=str(CODER_B_PACKET))
    args = p.parse_args()
    df_a = load_packet(Path(args.coder_a))
    df_b = load_packet(Path(args.coder_b))
    errs = validate_pair(df_a, df_b)
    if errs:
        print("FULL_CORPUS_PACKET_VALIDATION_FAIL")
        for e in errs:
            print(" -", e)
        print("NO_RELIABILITY_OUTPUT")
        return 2

    m = df_a.merge(df_b, on="coding_id", suffixes=("_A", "_B"))
    if len(m) != REQUIRED_N:
        print("FULL_CORPUS_PACKET_VALIDATION_FAIL")
        print(f" - merged n={len(m)} != {REQUIRED_N}")
        print("NO_RELIABILITY_OUTPUT")
        return 2

    pa = m.primary_srl_code_A.str.strip().tolist()
    pb = m.primary_srl_code_B.str.strip().tolist()
    raw = sum(x == y for x, y in zip(pa, pb)) / REQUIRED_N
    kappa = cohen_kappa(pa, pb)
    alpha = krippendorff_alpha_nominal(pa, pb)
    cats = list(PRIMARY7)
    cm = pd.crosstab(pd.Series(pa, name="A"), pd.Series(pb, name="B")).reindex(index=cats, columns=cats, fill_value=0)

    print(f"PRIMARY_RELIABILITY_DENOMINATOR = {REQUIRED_N}")
    print(f"n={REQUIRED_N}")
    print(f"raw_agreement={raw:.6f}")
    print(f"cohen_kappa={_fmt(kappa)}")
    if not finite(kappa):
        print(f"cohen_kappa_undefined_reason={KAPPA_UNDEFINED_REASON}")
    print(f"krippendorff_alpha_nominal={_fmt(alpha)}")
    if not finite(alpha):
        print(f"krippendorff_alpha_undefined_reason={ALPHA_UNDEFINED_REASON}")
    if is_degenerate_label_distribution(pa, pb):
        print("DEGENERATE_LABEL_DISTRIBUTION")
    print("confusion_matrix:")
    print(cm.to_string())
    print("coder_A_counts:", dict(pd.Series(pa).value_counts()))
    print("coder_B_counts:", dict(pd.Series(pb).value_counts()))
    print("coder_A_confidence:", dict(m.coder_confidence_A.str.strip().value_counts()))
    print("coder_B_confidence:", dict(m.coder_confidence_B.str.strip().value_counts()))

    for cat in cats:
        cells = category_cells(pa, pb, cat)
        print(
            f"category[{cat}] "
            f"n_A={int(cells['n_A'])} "
            f"n_B={int(cells['n_B'])} "
            f"n_both={int(cells['n_both'])} "
            f"n_union={int(cells['n_union'])} "
            f"positive_agreement={_fmt(cells['positive_agreement'])}"
        )

    disag = m.loc[
        m.primary_srl_code_A.str.strip() != m.primary_srl_code_B.str.strip(),
        ["coding_id", "primary_srl_code_A", "primary_srl_code_B"],
    ]
    print("n_disagreements=", len(disag))
    for rec in disag.itertuples(index=False):
        print(f"DISAGREE {rec.coding_id} {rec.primary_srl_code_A} vs {rec.primary_srl_code_B}")

    status = gate_status(raw, kappa, alpha)
    print("INTERPRETATION_BENCHMARK_RAW", RAW_MIN, "KAPPA", KAPPA_MIN, "ALPHA", ALPHA_MIN)
    print("BENCHMARK_COMPARISON", status)
    print("CONTINUATION=SEPARATE_DECISION_REQUIRED")
    print("NOTE: LOW confidence remains in the n=1208 denominator.")
    print("NOTE: no condition-split reliability is computed.")
    print("NOTE: undefined kappa/alpha cannot meet the interpretation benchmark.")
    return 0


def main() -> int:
    """Score the pair and persist the report that seeds the adjudication packet."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = _score()
    text = buf.getvalue()
    print(text, end="")
    if rc == 0:
        RELIABILITY_DIR.mkdir(parents=True, exist_ok=True)
        (RELIABILITY_DIR / "pre_adjudication_reliability.txt").write_text(text, encoding="utf-8")
    return rc


if __name__ == "__main__":
    sys.exit(main())
