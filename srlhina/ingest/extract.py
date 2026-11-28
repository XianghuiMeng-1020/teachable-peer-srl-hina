"""Deterministic extraction of the immutable export archive into ``interim/``."""

from __future__ import annotations

import hashlib
import json
import zipfile

from srlhina.paths import EXTRACT_ROOT, raw_archive


def sha256_file(path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def decode_zip_name(info: zipfile.ZipInfo) -> str:
    """Archive member names are UTF-8 bytes stored as cp437."""
    return info.filename.encode("cp437").decode("utf-8")


def extract_archive_if_needed() -> dict:
    archive = raw_archive()
    EXTRACT_ROOT.mkdir(parents=True, exist_ok=True)
    marker = EXTRACT_ROOT / "EXTRACT_MANIFEST.json"
    archive_hash = sha256_file(archive)
    if marker.exists():
        return {"reused_existing": True, "archive_sha256": archive_hash}
    n_files = 0
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            name = decode_zip_name(info)
            dest = EXTRACT_ROOT / name
            if name.endswith("/"):
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(info))
            n_files += 1
    manifest = {"archive_sha256": archive_hash, "n_files_written": n_files}
    marker.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {**manifest, "reused_existing": False}
