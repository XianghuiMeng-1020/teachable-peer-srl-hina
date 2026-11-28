"""Single source of truth for every filesystem location used by the pipeline.

The study data are private and are never stored in this repository. Point the
pipeline at them with the ``SRL_DATA_ROOT`` environment variable (default:
``<repo>/data``). Expected layout::

    <SRL_DATA_ROOT>/
        raw/                  the platform export archive (exactly one *.zip)
        human_coding/         completed coder / adjudicator workbooks
            coder_A_full_1208.xlsx
            coder_B_full_1208.xlsx
            adjudicator_130.xlsx
        interim/              (generated) extracted export
        processed/            (generated) normalised dialogue-event table
        workspace/            (generated) private manifests, packets, labels
        hina/                 (generated) event tables used by the HINA analyses

Aggregate results are written to ``SRL_OUTPUT_ROOT`` (default: ``<repo>/outputs``).
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("SRL_DATA_ROOT", REPO_ROOT / "data")).expanduser().resolve()
OUTPUT_ROOT = Path(os.environ.get("SRL_OUTPUT_ROOT", REPO_ROOT / "outputs")).expanduser().resolve()

RAW_DIR = DATA_ROOT / "raw"
HUMAN_CODING_DIR = DATA_ROOT / "human_coding"
INTERIM_DIR = DATA_ROOT / "interim"
EXTRACT_ROOT = INTERIM_DIR / "extracted"
PROCESSED_DIR = DATA_ROOT / "processed"
WORKSPACE = DATA_ROOT / "workspace"

# Coding workflow
FULL_CORPUS_DIR = WORKSPACE / "full_corpus"
PACKET_DIR = FULL_CORPUS_DIR / "packets"
RELIABILITY_DIR = FULL_CORPUS_DIR / "reliability"
ADJUDICATION_DIR = WORKSPACE / "adjudication"
PRIVATE_DIR = WORKSPACE / "private"

CODER_A_PACKET = HUMAN_CODING_DIR / "coder_A_full_1208.xlsx"
CODER_B_PACKET = HUMAN_CODING_DIR / "coder_B_full_1208.xlsx"
ADJUDICATOR_PACKET = HUMAN_CODING_DIR / "adjudicator_130.xlsx"

META_CSV = PROCESSED_DIR / "dialogue_events_meta.csv"
MANIFEST_CSV = PRIVATE_DIR / "full_corpus_manifest_private.csv"
FINAL_LABELS_CSV = FULL_CORPUS_DIR / "final_srl_labels_1208.csv"

# HINA analyses
HINA_DIR = DATA_ROOT / "hina"
DERIVED = HINA_DIR / "derived"  # partner assignment, multi-target categories, raw incidences
CLEANED = HINA_DIR / "cleaned"  # cleaned event layer
RESULTS = OUTPUT_ROOT / "hina"  # aggregate HINA results
FIGURES = OUTPUT_ROOT / "figures"
RQ1_DIR = OUTPUT_ROOT / "rq1"
ROBUSTNESS_DIR = OUTPUT_ROOT / "robustness"

_EXPORT_FILES = {
    "MESSAGES_CSV": "messages.csv",
    "AIACALLS_CSV": "aiaCalls.csv",
    "SESSIONS_CSV": "sessions.csv",
    "PARTICIPANTS_CSV": "participants.csv",
    "TA_STATE_CSV": "taInitialState.csv",
}


def raw_archive() -> Path:
    """Return the single export archive placed in ``raw/``."""
    archives = sorted(RAW_DIR.glob("*.zip"))
    if len(archives) != 1:
        raise FileNotFoundError(f"Expected exactly one .zip archive in {RAW_DIR}, found {len(archives)}.")
    return archives[0]


def export_csv(name: str) -> Path:
    """Locate a flat analysis table inside the extracted export."""
    hits = sorted(EXTRACT_ROOT.rglob(name))
    if len(hits) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {name} under {EXTRACT_ROOT}, found {len(hits)}. "
            "Run `python -m srlhina.pipeline ingest` first."
        )
    return hits[0]


def __getattr__(attr: str) -> Path:  # PEP 562: resolved lazily, after extraction
    if attr in _EXPORT_FILES:
        return export_csv(_EXPORT_FILES[attr])
    raise AttributeError(attr)
