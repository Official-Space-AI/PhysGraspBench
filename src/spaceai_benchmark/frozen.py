"""Frozen start-state files.

A cell's start states are one JSONL file, one row per line.
Its manifest entry records the file's SHA-256 and row count, and every reader checks both before use.
"""

import hashlib
import json
from pathlib import Path


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_rows(rows, path) -> dict:
    """Write rows as JSONL and return the manifest entry {file, sha256, rows}."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    return {"file": path.name, "sha256": file_sha256(path), "rows": len(rows)}


class FrozenSetChanged(Exception):
    """A start-state file is not the one the manifest froze."""


def read_rows(path, entry: dict) -> list:
    """Read a start-state file after checking it against its manifest entry."""
    path = Path(path)
    got = file_sha256(path)
    if got != entry["sha256"]:
        raise FrozenSetChanged(f"{path.name}: SHA-256 {got[:12]} is not the frozen {entry['sha256'][:12]}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if len(rows) != entry["rows"]:
        raise FrozenSetChanged(f"{path.name}: {len(rows)} rows, frozen {entry['rows']}")
    return rows


if __name__ == "__main__":
    # The cell files' build command, `python -m spaceai_benchmark.frozen build --task ... --cell ...` (freeze.py).
    from .freeze import main

    main()
