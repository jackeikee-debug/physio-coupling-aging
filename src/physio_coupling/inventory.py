"""Data availability and cohort inventory helpers."""

from collections.abc import Iterable
from pathlib import Path

import pandas as pd


SUPPORTED_DATA_SUFFIXES = {".csv", ".parquet"}


def discover_data_files(search_dirs: Iterable[str | Path]) -> list[Path]:
    """Return supported local data files from the provided directories."""
    files: list[Path] = []
    for directory in search_dirs:
        root = Path(directory)
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in SUPPORTED_DATA_SUFFIXES:
                files.append(path)
    return sorted(files)


def read_tabular_data(path: str | Path) -> pd.DataFrame:
    """Read a supported tabular data file."""
    data_path = Path(path)
    if data_path.suffix.lower() == ".csv":
        return pd.read_csv(data_path)
    if data_path.suffix.lower() == ".parquet":
        return pd.read_parquet(data_path)
    raise ValueError(f"Unsupported data file type: {data_path.suffix}")


def build_data_availability(files: list[Path], search_dirs: Iterable[str | Path]) -> pd.DataFrame:
    """Summarize which local data files are available for inventory."""
    if files:
        rows = [
            {
                "path": str(path),
                "file_name": path.name,
                "suffix": path.suffix.lower(),
                "status": "found",
            }
            for path in files
        ]
        return pd.DataFrame(rows)

    searched = ";".join(str(Path(directory)) for directory in search_dirs)
    return pd.DataFrame(
        [
            {
                "path": searched,
                "file_name": pd.NA,
                "suffix": pd.NA,
                "status": "no_supported_data_files_found",
            }
        ]
    )


def build_cohort_inventory(
    df: pd.DataFrame,
    cohort_name: str,
    age_column: str = "age",
    event_column: str | None = "mortality_event",
    followup_column: str | None = "followup_time",
) -> pd.DataFrame:
    """Summarize sample size, age distribution, and mortality fields for one cohort."""
    age = df[age_column] if age_column in df.columns else pd.Series(dtype=float)
    event = df[event_column] if event_column and event_column in df.columns else None
    followup = df[followup_column] if followup_column and followup_column in df.columns else None

    return pd.DataFrame(
        [
            {
                "cohort": cohort_name,
                "n_participants": int(len(df)),
                "age_column": age_column if age_column in df.columns else pd.NA,
                "age_min": age.min() if not age.empty else pd.NA,
                "age_median": age.median() if not age.empty else pd.NA,
                "age_mean": age.mean() if not age.empty else pd.NA,
                "age_max": age.max() if not age.empty else pd.NA,
                "event_column": event_column if event is not None else pd.NA,
                "n_events": int(event.sum()) if event is not None else pd.NA,
                "event_fraction": event.mean() if event is not None else pd.NA,
                "followup_column": followup_column if followup is not None else pd.NA,
                "followup_median": followup.median() if followup is not None else pd.NA,
            }
        ]
    )


def build_biomarker_missingness(
    df: pd.DataFrame,
    biomarker_systems: dict[str, str],
) -> pd.DataFrame:
    """Summarize biomarker availability and missingness by physiological system."""
    rows = []
    for biomarker, system in biomarker_systems.items():
        available = biomarker in df.columns
        if available:
            missing_n = int(df[biomarker].isna().sum())
            missing_fraction = float(df[biomarker].isna().mean())
        else:
            missing_n = pd.NA
            missing_fraction = pd.NA

        rows.append(
            {
                "system": system,
                "biomarker": biomarker,
                "available": available,
                "missing_n": missing_n,
                "missing_fraction": missing_fraction,
            }
        )
    return pd.DataFrame(rows)


def biomarker_systems_from_mapping(mapping: dict) -> dict[str, str]:
    """Flatten config/system_mapping.yml into biomarker-to-system labels."""
    systems: dict[str, str] = {}
    for system_name, system_config in mapping["systems"].items():
        for biomarker_name in system_config["biomarkers"]:
            systems[biomarker_name] = system_name
    return systems
