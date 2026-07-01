"""Shared utility helpers."""

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml


def ensure_columns(columns: Iterable[str], required: Iterable[str]) -> None:
    """Raise ValueError if any required column is absent."""
    available = set(columns)
    missing = sorted(set(required) - available)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file as a dictionary."""
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at {path}")
    return data
