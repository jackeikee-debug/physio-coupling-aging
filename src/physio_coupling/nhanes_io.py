"""NHANES file readers and merge helpers."""

from pathlib import Path
import re

import pandas as pd

from physio_coupling.utils import ensure_columns


def read_xpt(path: str | Path) -> pd.DataFrame:
    """Read a SAS transport XPT file."""
    import pyreadstat

    dataframe, _metadata = pyreadstat.read_xport(str(path))
    return dataframe


def parse_sas_input_columns(sas_text: str) -> list[tuple[str, int, int]]:
    """Parse SAS INPUT fixed-width column specs into pandas colspecs.

    NHANES III SAS programs define the fixed-width layout in an INPUT block
    using one-based inclusive positions, for example ``SEQN 1-5``. Returned
    colspecs use Python's zero-based, half-open convention.
    """
    columns: list[tuple[str, int, int]] = []
    in_input_block = False

    for raw_line in sas_text.splitlines():
        line = raw_line.strip().rstrip(";")
        if not line:
            continue
        if re.match(r"^INPUT\b", line, flags=re.IGNORECASE):
            in_input_block = True
            line = re.sub(r"^INPUT\b", "", line, flags=re.IGNORECASE).strip()
            if not line:
                continue
        elif not in_input_block:
            continue

        if raw_line.strip().startswith(";"):
            break

        pointer_match = re.match(
            r"@(?P<start>\d+)\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s+\$?\s*(?P<width>\d+)\.?",
            line,
        )
        if pointer_match:
            start = int(pointer_match.group("start"))
            width = int(pointer_match.group("width"))
            name = _standardize_column_name(pointer_match.group("name"))
            columns.append((name, start - 1, start - 1 + width))
            continue

        range_match = re.match(
            r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s+\$?\s*(?P<start>\d+)(?:\s*-\s*(?P<end>\d+))?",
            line,
        )
        if range_match:
            start = int(range_match.group("start"))
            end = int(range_match.group("end") or start)
            name = _standardize_column_name(range_match.group("name"))
            columns.append((name, start - 1, end))

    if not columns:
        raise ValueError("No SAS INPUT fixed-width columns were found")
    return columns


def read_sas_fixed_width(
    data_path: str | Path,
    sas_path: str | Path,
    use_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Read a fixed-width data file using column positions from a SAS program."""
    columns = parse_sas_input_columns(Path(sas_path).read_text(encoding="utf-8", errors="replace"))
    if use_columns is not None:
        requested = {_standardize_column_name(column) for column in use_columns}
        columns = [column for column in columns if column[0] in requested]
        if not columns:
            raise ValueError("None of the requested columns were found in the SAS INPUT block")
    names = [column[0] for column in columns]
    colspecs = [(column[1], column[2]) for column in columns]
    dataframe = pd.read_fwf(data_path, colspecs=colspecs, names=names, dtype=str)
    for column in dataframe.columns:
        dataframe[column] = _convert_numeric_like(dataframe[column])
    return dataframe


def merge_by_seqn(dataframes: list[pd.DataFrame]) -> pd.DataFrame:
    """Merge NHANES tables on participant sequence number."""
    if not dataframes:
        raise ValueError("At least one dataframe is required")

    standardized = [standardize_column_names(dataframe) for dataframe in dataframes]
    for dataframe in standardized:
        ensure_columns(dataframe.columns, ["seqn"])

    seen_columns: set[str] = set()
    for dataframe in standardized:
        non_key_columns = set(dataframe.columns) - {"seqn"}
        duplicates = seen_columns & non_key_columns
        if duplicates:
            joined = ", ".join(sorted(duplicates))
            raise ValueError(f"Found duplicate non-key columns before merge: {joined}")
        seen_columns.update(non_key_columns)

    merged = standardized[0]
    for dataframe in standardized[1:]:
        merged = merged.merge(dataframe, on="seqn", how="outer")
    return merged


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with lowercase snake_case column names."""
    renamed = {column: _standardize_column_name(str(column)) for column in df.columns}
    return df.rename(columns=renamed)


def load_mortality_file(path: str | Path) -> pd.DataFrame:
    """Load a public-use linked mortality file."""
    mortality = pd.read_fwf(
        path,
        colspecs=[(0, 5), (14, 15), (15, 16), (16, 19), (19, 20), (20, 21), (42, 45), (45, 48)],
        names=[
            "seqn",
            "eligstat",
            "mortstat",
            "ucod_leading",
            "diabetes",
            "hypertension",
            "permth_int",
            "permth_exm",
        ],
        na_values=[".", "..", "...", ""],
    )
    for column in mortality.columns:
        mortality[column] = pd.to_numeric(mortality[column], errors="coerce")
    return mortality


def _standardize_column_name(column: str) -> str:
    stripped = column.strip().lower()
    normalized = re.sub(r"[^0-9a-zA-Z]+", "_", stripped)
    return normalized.strip("_")


def _convert_numeric_like(series: pd.Series) -> pd.Series:
    cleaned = series.astype("string").str.strip()
    cleaned = cleaned.mask(cleaned.isin(["", ".", "..", "..."]))
    converted = pd.to_numeric(cleaned, errors="coerce")
    nonmissing = cleaned.notna()
    if nonmissing.any() and converted[nonmissing].notna().all():
        return converted
    return cleaned
