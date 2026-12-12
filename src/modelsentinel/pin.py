"""Lock files: pin a model you have checked, so a later change is caught.

A check is only worth something while the files stay the ones that were
checked. ``sentinel pin`` records the SHA-256 of every file of a model that
did not fail the scan. ``sentinel scan --manifest <lock>`` (or ``audit``)
then reports any file that changed, went missing, or was added.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

from modelsentinel import __version__

SCHEMA = 1


def build_lock(record: dict) -> dict:
    files = sorted(record.get("files") or [], key=lambda item: item["relative"])
    assurance = record.get("assurance") or {}
    return {
        "schema": SCHEMA,
        "name": record.get("name") or record.get("source"),
        "source": record.get("source"),
        "pinned_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "tool": f"modelsentinel {__version__}",
        "checked": {
            "kind": record.get("kind", "scan"),
            "verdict": record.get("verdict"),
            "answer": assurance.get("answer"),
            "level": assurance.get("level"),
            "scan_id": record.get("id"),
        },
        # complete: these are all the files. One that is not listed is a finding.
        "complete": True,
        "files": [{"path": item["relative"], "sha256": item["sha256"], "size": item["size"]} for item in files],
    }


def default_path(record: dict) -> Path:
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", str(record.get("name") or "model")).strip("-.") or "model"
    return Path(f"{name}.sentinel.lock.yaml")


def write_lock(record: dict, path: Path | None = None) -> Path:
    import yaml

    lock = build_lock(record)
    if not lock["files"]:
        raise ValueError("there are no files to pin (the source has no readable model files)")
    path = path or default_path(record)
    header = (
        "# ModelSentinel lock file. Check the model against it with:\n"
        f"#   sentinel scan {record.get('source')} --manifest {path} --ci\n"
        "# A changed, missing or added file is reported as hash_mismatch.\n"
    )
    path.write_text(header + yaml.safe_dump(lock, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path
