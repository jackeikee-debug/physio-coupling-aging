"""Biomarker mapping and harmonization helpers."""

from pathlib import Path

from physio_coupling.utils import load_yaml


def load_system_mapping(path: str | Path = "config/system_mapping.yml") -> dict:
    """Load the biomarker-to-system mapping configuration."""
    return load_yaml(path)


def list_systems(mapping: dict) -> list[str]:
    """Return physiological system names from a mapping dictionary."""
    return list(mapping["systems"].keys())
