"""Guards that keep private study content out of the repository."""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)
FORBIDDEN_SUFFIXES = {".csv", ".xlsx", ".xls", ".zip", ".parquet", ".graphml", ".pdf", ".png", ".docx"}
# assets/ holds the aggregate README figure only


def _tracked_files():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.split()
    if out:
        return [ROOT / p for p in out]
    skip = {".git", ".venv", "data", "outputs", "__pycache__", ".pytest_cache", ".ruff_cache"}
    return [p for p in ROOT.rglob("*") if p.is_file() and not (set(p.relative_to(ROOT).parts) & skip)]


def test_no_data_artifacts_or_identifiers_are_tracked():
    for path in _tracked_files():
        in_assets = path.relative_to(ROOT).parts[0] == "assets"
        assert in_assets or path.suffix.lower() not in FORBIDDEN_SUFFIXES, path
        if path.suffix in {".py", ".md", ".json", ".txt", ".toml", ".yml", ".yaml", ""}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            assert not UUID.search(text), f"identifier-like string in {path}"
            assert not re.search(r"[\u4e00-\u9fff]", text), f"CJK text in {path}"
