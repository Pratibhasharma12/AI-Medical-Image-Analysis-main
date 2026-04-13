from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def ensure_directories() -> None:
    required_dirs = [
        Path("models"),
        Path("outputs"),
        Path("outputs/plots"),
        Path("outputs/reports"),
        Path("data/raw"),
        Path("data/processed"),
    ]
    for directory in required_dirs:
        directory.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
