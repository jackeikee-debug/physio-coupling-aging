"""System-level physiological dysregulation score methods."""

import warnings

import numpy as np
import pandas as pd

from physio_coupling.utils import ensure_columns


AGE_STRATUM_ORDER = ["20-39", "40-54", "55-69", "70+"]


def build_reference_mask(
    df: pd.DataFrame,
    age_column: str = "age",
    age_min: int = 20,
    age_max: int = 39,
    exclusion_columns: list[str] | None = None,
) -> pd.Series:
    """Build a young-reference mask with optional health exclusions."""
    ensure_columns(df.columns, [age_column])
    mask = df[age_column].between(age_min, age_max, inclusive="both")
    for column in exclusion_columns or []:
        if column not in df.columns:
            continue
        values = pd.to_numeric(df[column], errors="coerce")
        mask &= ~(values.fillna(0) > 0)
    return mask.astype(bool)


def zscore_aggregate_score(
    df: pd.DataFrame,
    columns: list[str],
    reference_mask: pd.Series | None = None,
) -> pd.Series:
    """Calculate mean absolute z-score distance from a reference group."""
    ensure_columns(df.columns, columns)
    if reference_mask is None:
        reference_mask = pd.Series(True, index=df.index)
    reference_mask = reference_mask.reindex(df.index).fillna(False).astype(bool)
    if not reference_mask.any():
        raise ValueError("Reference group is empty")

    values = df[columns].astype(float)
    reference = values.loc[reference_mask]
    means = reference.mean(axis=0)
    stds = reference.std(axis=0, ddof=1).replace(0, np.nan)
    zscores = (values - means) / stds
    return zscores.abs().mean(axis=1, skipna=True)


def compute_system_scores(
    df: pd.DataFrame,
    system_columns: dict[str, list[str]],
    reference_mask: pd.Series | None = None,
    method: str = "zscore_aggregate",
) -> pd.DataFrame:
    """Append dysregulation columns for available systems."""
    scored = df.copy()
    for system_name, columns in system_columns.items():
        available_columns = [column for column in columns if column in scored.columns]
        if not available_columns:
            continue
        scored[f"{system_name}_dysregulation"] = _score_by_method(
            scored,
            available_columns,
            reference_mask=reference_mask,
            method=method,
        )
    return scored


def compute_system_score_methods(
    df: pd.DataFrame,
    system_columns: dict[str, list[str]],
    reference_mask: pd.Series | None = None,
    methods: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Compute system dysregulation outputs for multiple score methods."""
    if methods is None:
        methods = [
            "zscore_aggregate",
            "mahalanobis",
            "robust_mahalanobis",
            "pca_first_component",
        ]
    return {
        method: compute_system_scores(
            df,
            system_columns,
            reference_mask=reference_mask,
            method=method,
        )
        for method in methods
    }


def exclude_system_biomarkers(
    system_columns: dict[str, list[str]],
    exclusions_by_system: dict[str, list[str]],
) -> dict[str, list[str]]:
    """Return system biomarker columns after removing requested system-specific biomarkers."""
    filtered: dict[str, list[str]] = {}
    for system_name, columns in system_columns.items():
        exclusions = set(exclusions_by_system.get(system_name, []))
        filtered[system_name] = [column for column in columns if column not in exclusions]
    return filtered


def assign_age_strata(age: pd.Series) -> pd.Categorical:
    """Assign ages to the project's primary adult age strata."""
    return pd.cut(
        age,
        bins=[20, 40, 55, 70, np.inf],
        labels=AGE_STRATUM_ORDER,
        right=False,
        include_lowest=True,
    )


def summarize_scores_by_age_stratum(
    df: pd.DataFrame,
    score_columns: list[str],
    age_stratum_column: str = "age_stratum",
) -> pd.DataFrame:
    """Summarize system score means and standard errors by age stratum."""
    ensure_columns(df.columns, [age_stratum_column, *score_columns])
    rows = []
    for score_column in score_columns:
        grouped = df.groupby(age_stratum_column, observed=False)[score_column]
        summary = grouped.agg(["count", "mean", "std"]).reset_index()
        summary["sem"] = summary["std"] / np.sqrt(summary["count"])
        summary.insert(1, "score", score_column)
        summary = summary.rename(columns={"count": "n"})
        rows.append(summary[[age_stratum_column, "score", "n", "mean", "std", "sem"]])
    return pd.concat(rows, ignore_index=True)


def mahalanobis_score(
    df: pd.DataFrame,
    columns: list[str],
    reference_mask: pd.Series | None = None,
    regularization: float = 1e-6,
) -> pd.Series:
    """Calculate Mahalanobis distance from the reference-group mean."""
    values, reference, reference_mask = _prepare_multivariate_inputs(df, columns, reference_mask)
    center = reference.mean(axis=0).to_numpy()
    covariance = reference.cov().to_numpy()
    covariance = _regularize_covariance(covariance, regularization)
    precision = np.linalg.pinv(covariance)
    return _quadratic_distance(values, center, precision)


def robust_mahalanobis_score(
    df: pd.DataFrame,
    columns: list[str],
    reference_mask: pd.Series | None = None,
    regularization: float = 1e-6,
) -> pd.Series:
    """Calculate robust-covariance Mahalanobis distance from the reference group."""
    values, reference, reference_mask = _prepare_multivariate_inputs(df, columns, reference_mask)
    try:
        from sklearn.covariance import MinCovDet

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            estimator = MinCovDet(random_state=7).fit(reference.to_numpy())
        if caught:
            center, covariance = _median_center_empirical_covariance(reference)
        else:
            center = estimator.location_
            covariance = estimator.covariance_
    except Exception:
        center, covariance = _median_center_empirical_covariance(reference)
    covariance = _regularize_covariance(covariance, regularization)
    precision = np.linalg.pinv(covariance)
    return _quadratic_distance(values, center, precision)


def pca_system_score(
    df: pd.DataFrame,
    columns: list[str],
    reference_mask: pd.Series | None = None,
) -> pd.Series:
    """Calculate absolute first-component score after reference standardization."""
    ensure_columns(df.columns, columns)
    if reference_mask is None:
        reference_mask = pd.Series(True, index=df.index)
    reference_mask = reference_mask.reindex(df.index).fillna(False).astype(bool)
    if not reference_mask.any():
        raise ValueError("Reference group is empty")

    values = df[columns].astype(float)
    reference = values.loc[reference_mask]
    means = reference.mean(axis=0)
    stds = reference.std(axis=0, ddof=1).replace(0, np.nan)
    scaled = (values - means) / stds
    reference_scaled = scaled.loc[reference_mask].dropna()
    if len(reference_scaled) < 2:
        raise ValueError("Not enough complete reference rows for PCA scoring")
    _, _, vt = np.linalg.svd(reference_scaled.to_numpy(), full_matrices=False)
    loadings = vt[0]
    if np.nansum(loadings) < 0:
        loadings = -loadings
    projected = scaled.dropna().to_numpy() @ loadings
    result = pd.Series(np.nan, index=df.index, dtype=float)
    result.loc[scaled.dropna().index] = np.abs(projected)
    return result


def _score_by_method(
    df: pd.DataFrame,
    columns: list[str],
    reference_mask: pd.Series | None,
    method: str,
) -> pd.Series:
    if method == "zscore_aggregate":
        return zscore_aggregate_score(df, columns, reference_mask=reference_mask)
    if method == "mahalanobis":
        return mahalanobis_score(df, columns, reference_mask=reference_mask)
    if method == "robust_mahalanobis":
        return robust_mahalanobis_score(df, columns, reference_mask=reference_mask)
    if method == "pca_first_component":
        return pca_system_score(df, columns, reference_mask=reference_mask)
    raise ValueError(f"Unsupported system score method: {method}")


def _prepare_multivariate_inputs(
    df: pd.DataFrame,
    columns: list[str],
    reference_mask: pd.Series | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    ensure_columns(df.columns, columns)
    if reference_mask is None:
        reference_mask = pd.Series(True, index=df.index)
    reference_mask = reference_mask.reindex(df.index).fillna(False).astype(bool)
    if not reference_mask.any():
        raise ValueError("Reference group is empty")
    values = df[columns].astype(float)
    reference = values.loc[reference_mask].dropna()
    if len(reference) < 2:
        raise ValueError("Not enough complete reference rows for multivariate scoring")
    return values, reference, reference_mask


def _regularize_covariance(covariance: np.ndarray, regularization: float) -> np.ndarray:
    if covariance.ndim == 0:
        covariance = np.array([[float(covariance)]])
    if covariance.shape == ():
        covariance = covariance.reshape(1, 1)
    return covariance + np.eye(covariance.shape[0]) * regularization


def _median_center_empirical_covariance(reference: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return reference.median(axis=0).to_numpy(), reference.cov().to_numpy()


def _quadratic_distance(values: pd.DataFrame, center: np.ndarray, precision: np.ndarray) -> pd.Series:
    complete = values.dropna()
    result = pd.Series(np.nan, index=values.index, dtype=float)
    if complete.empty:
        return result
    delta = complete.to_numpy() - center
    squared = np.einsum("ij,jk,ik->i", delta, precision, delta)
    result.loc[complete.index] = np.sqrt(np.maximum(squared, 0))
    return result
