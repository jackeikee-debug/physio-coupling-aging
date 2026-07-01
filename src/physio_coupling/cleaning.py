"""Data cleaning and cohort restriction helpers."""

import numpy as np
import pandas as pd

from physio_coupling.utils import ensure_columns


def filter_adults(df: pd.DataFrame, age_column: str = "age", minimum_age: int = 20) -> pd.DataFrame:
    """Keep adult participants at or above the configured minimum age."""
    ensure_columns(df.columns, [age_column])
    return df.loc[df[age_column] >= minimum_age].copy()


def missingness_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize missingness by column."""
    return pd.DataFrame(
        {
            "column": df.columns,
            "missing_n": df.isna().sum().to_numpy(),
            "missing_fraction": df.isna().mean().to_numpy(),
        }
    )


def log_transform_biomarkers(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Create log-transformed biomarker columns, setting nonpositive values to NA."""
    ensure_columns(df.columns, columns)
    transformed = df.copy()
    for column in columns:
        positive_values = transformed[column].where(transformed[column] > 0)
        transformed[f"log_{column}"] = np.log(positive_values)
    return transformed


def winsorize_biomarkers(
    df: pd.DataFrame,
    columns: list[str],
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99,
) -> pd.DataFrame:
    """Create winsorized biomarker columns clipped to empirical quantiles."""
    ensure_columns(df.columns, columns)
    if not 0 <= lower_quantile <= upper_quantile <= 1:
        raise ValueError("Quantiles must satisfy 0 <= lower_quantile <= upper_quantile <= 1")

    winsorized = df.copy()
    for column in columns:
        lower = winsorized[column].quantile(lower_quantile)
        upper = winsorized[column].quantile(upper_quantile)
        winsorized[f"winsor_{column}"] = winsorized[column].clip(lower=lower, upper=upper)
    return winsorized


def harmonize_units(df: pd.DataFrame, conversion_map: dict[str, dict[str, float | str]]) -> pd.DataFrame:
    """Apply multiplicative unit conversions into target columns."""
    ensure_columns(df.columns, conversion_map.keys())
    harmonized = df.copy()
    for source_column, conversion in conversion_map.items():
        target_column = conversion["target_column"]
        factor = conversion.get("factor", 1.0)
        offset = conversion.get("offset", 0.0)
        harmonized[str(target_column)] = harmonized[source_column] * float(factor) + float(offset)
    return harmonized


def create_disease_exclusion_flags(
    df: pd.DataFrame,
    disease_columns: list[str],
    output_column: str = "major_chronic_disease",
) -> pd.DataFrame:
    """Create a combined baseline disease exclusion flag from binary indicators."""
    ensure_columns(df.columns, disease_columns)
    flagged = df.copy()
    disease_matrix = flagged[disease_columns].fillna(0).astype(bool)
    flagged[output_column] = disease_matrix.any(axis=1)
    return flagged
