"""Dataset export helpers (JSON / CSV) for study records."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Mapping


def save_records(records: Iterable[Mapping[str, Any]], path: str | Path) -> Path:
    """Save a list of flat records to JSON or CSV based on file suffix."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [dict(r) for r in records]
    if path.suffix.lower() == ".csv":
        if not rows:
            path.write_text("", encoding="utf-8")
            return path
        fieldnames: list[str] = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
    elif path.suffix.lower() in {".json", ".jsonl"}:
        path.write_text(
            json.dumps(rows, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )
    else:
        path.write_text(
            json.dumps(rows, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )
    return path


def load_records(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8", newline="") as fh:
            return [dict(row) for row in csv.DictReader(fh)]
    return list(json.loads(path.read_text(encoding="utf-8")))


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)
