#!/usr/bin/env python3
"""Intake checker for completed full-corpus A/B packets. No reliability. No condition diffs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from srlhina.coding.packet_rules import REQUIRED_N, load_packet, validate_pair
from srlhina.paths import CODER_A_PACKET, CODER_B_PACKET


def main() -> int:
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
        return 2
    print("FULL_CORPUS_PACKET_VALIDATION_PASS")
    print(f"n_A={REQUIRED_N} n_B={REQUIRED_N}")
    print(f"primary_reliability_denominator_if_scored={REQUIRED_N}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
