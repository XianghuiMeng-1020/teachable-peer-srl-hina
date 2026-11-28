"""Command-line driver: run the full pipeline or any individual step.

    python -m srlhina.pipeline all            # every step, in order
    python -m srlhina.pipeline analysis       # everything after label construction
    python -m srlhina.pipeline <step> [...]   # one or more named steps
    python -m srlhina.pipeline --list

Each step is executed in its own interpreter so that no state leaks between steps.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time

from srlhina.paths import DATA_ROOT, OUTPUT_ROOT, REPO_ROOT

# (name, module, group)
STEPS: list[tuple[str, str, str]] = [
    ("ingest", "srlhina.ingest.build", "data"),
    ("packets", "srlhina.coding.build_packets", "coding"),
    ("packet-leakage", "srlhina.coding.leakage_check", "coding"),
    ("validate-packets", "srlhina.coding.validate_packets", "coding"),
    ("reliability", "srlhina.coding.reliability", "coding"),
    ("adjudication", "srlhina.coding.build_adjudication", "coding"),
    ("validate-adjudication", "srlhina.coding.validate_adjudication", "coding"),
    ("final-labels", "srlhina.coding.final_labels", "coding"),
    ("sequence-check", "srlhina.coding.sequence_check", "coding"),
    ("rq1", "srlhina.rq1", "analysis"),
    ("partner-assignment", "srlhina.network.partner_assignment", "analysis"),
    ("explode-events", "srlhina.network.explode_events", "analysis"),
    ("measurement-categories", "srlhina.network.measurement_categories", "analysis"),
    ("cleaned-events", "srlhina.network.cleaned_events", "analysis"),
    ("primary-test", "srlhina.network.primary_test", "analysis"),
    ("b2-sensitivity", "srlhina.network.b2_sensitivity", "analysis"),
    ("raw-hina", "srlhina.network.raw_hina", "analysis"),
    ("dyadic", "srlhina.network.dyadic", "analysis"),
    ("ai-peer-profile", "srlhina.network.ai_peer_profile", "analysis"),
    ("robustness", "srlhina.robustness", "analysis"),
    ("figure", "srlhina.figure_projection", "analysis"),
    ("verify", "srlhina.verify", "analysis"),
]
BY_NAME = {name: module for name, module, _ in STEPS}


def run_step(name: str) -> None:
    print(f"\n=== [{name}] {BY_NAME[name]} ===", flush=True)
    started = time.time()
    subprocess.run([sys.executable, "-m", BY_NAME[name]], cwd=REPO_ROOT, check=True)
    print(f"--- [{name}] done in {time.time() - started:.1f}s", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("steps", nargs="*", help="'all', 'coding', 'analysis', or step names")
    parser.add_argument("--list", action="store_true", help="list available steps")
    args = parser.parse_args()

    if args.list or not args.steps:
        for name, module, group in STEPS:
            print(f"{name:24s} {group:9s} {module}")
        return 0

    selected: list[str] = []
    for token in args.steps:
        if token == "all":
            selected += [n for n, _, _ in STEPS]
        elif token in ("data", "coding", "analysis"):
            selected += [n for n, _, g in STEPS if g == token]
        elif token in BY_NAME:
            selected.append(token)
        else:
            parser.error(f"unknown step {token!r}")
    ordered = [n for n, _, _ in STEPS if n in set(selected)]

    print(f"data root:   {DATA_ROOT}")
    print(f"output root: {OUTPUT_ROOT}")
    for name in ordered:
        try:
            run_step(name)
        except subprocess.CalledProcessError as exc:
            print(f"\nStep '{name}' failed with exit code {exc.returncode}.", file=sys.stderr)
            return exc.returncode
    print("\nPipeline finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
