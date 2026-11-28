"""Extract the export archive and write the normalised dialogue-event table.

Writes ``processed/dialogue_events_meta.csv``: one row per platform event with
condition, actor type, session and sequence metadata, and *no* message text.
"""

from __future__ import annotations

from srlhina.ingest.dialogue import build_dialogue_events
from srlhina.ingest.extract import extract_archive_if_needed
from srlhina.paths import META_CSV, PROCESSED_DIR


def main() -> None:
    info = extract_archive_if_needed()
    print("archive sha256:", info["archive_sha256"], "| reused extraction:", info["reused_existing"])
    events, notes = build_dialogue_events()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    events.drop(columns=["message_content"]).to_csv(META_CSV, index=False)
    print(
        f"events={notes['n_events']} sessions={notes['n_sessions']} missing_timestamps={notes['n_missing_timestamps']}"
    )
    print("WROTE", META_CSV)


if __name__ == "__main__":
    main()
