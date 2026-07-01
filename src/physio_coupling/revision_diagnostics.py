"""Revision diagnostics for ARI age-proxy checks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from physio_coupling.utils import ensure_columns


def compute_pairwise_correlations(
    df: pd.DataFrame,
    score_columns: list[str],
    comparator_columns: list[str],
    cohort: str = "pooled",
) -> pd.DataFrame:
    """Compute Pearson and Spearman correlations using pairwise complete rows."""
    ensure_columns(df.columns, [*score_columns, *comparator_columns])
    rows = []
    from scipy.stats import pearsonr, spearmanr

    for score in score_columns:
        for comparator in comparator_columns:
            pair = df[[score, comparator]].apply(pd.to_numeric, errors="coerce").dropna()
            for method in ["pearson", "spearman"]:
                if len(pair) < 3 or pair[score].nunique() < 2 or pair[comparator].nunique() < 2:
                    correlation = np.nan
                    p_value = np.nan
                elif method == "pearson":
                    correlation, p_value = pearsonr(pair[score], pair[comparator])
                else:
                    correlation, p_value = spearmanr(pair[score], pair[comparator])
                rows.append(
                    {
                        "cohort": cohort,
                        "score": score,
                        "comparator": comparator,
                        "method": method,
                        "n": int(len(pair)),
                        "correlation": _clean_correlation(correlation),
                        "p": float(p_value) if pd.notna(p_value) else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def residualize_scores_on_age(
    df: pd.DataFrame,
    score_columns: list[str],
    age_column: str = "age",
    basis: str = "auto",
    degree: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Residualize score columns on a flexible age basis."""
    ensure_columns(df.columns, [age_column, *score_columns])
    basis_matrix, basis_description = make_age_basis(
        pd.to_numeric(df[age_column], errors="coerce"),
        basis=basis,
        degree=degree,
    )
    residuals = pd.DataFrame(index=df.index)
    rows = []
    for score in score_columns:
        y = pd.to_numeric(df[score], errors="coerce")
        model_df = pd.concat([y.rename(score), basis_matrix], axis=1).dropna()
        if len(model_df) <= basis_matrix.shape[1] + 1:
            residual = pd.Series(np.nan, index=df.index, dtype=float)
            r_squared = np.nan
            n = len(model_df)
        else:
            y_values = model_df[score].to_numpy(dtype=float)
            x_values = _with_intercept(model_df[basis_matrix.columns].to_numpy(dtype=float))
            coefficients, *_ = np.linalg.lstsq(x_values, y_values, rcond=None)
            fitted = x_values @ coefficients
            resid_values = y_values - fitted
            residual = pd.Series(np.nan, index=df.index, dtype=float)
            residual.loc[model_df.index] = resid_values
            ss_total = float(np.sum((y_values - y_values.mean()) ** 2))
            ss_residual = float(np.sum(resid_values**2))
            r_squared = 1 - ss_residual / ss_total if ss_total > 0 else np.nan
            n = len(model_df)
        residuals[f"{score}_age_residual"] = residual
        rows.append(
            {
                "score": score,
                "age_column": age_column,
                "basis": basis_description,
                "n": int(n),
                "r_squared_age_model": float(r_squared) if pd.notna(r_squared) else np.nan,
                "residual_mean": float(residual.mean(skipna=True)),
                "residual_sd": float(residual.std(skipna=True, ddof=1)),
            }
        )
    return residuals, pd.DataFrame(rows)


def make_age_basis(
    age: pd.Series,
    basis: str = "auto",
    degree: int = 3,
) -> tuple[pd.DataFrame, str]:
    """Create a centered flexible age basis for residualization."""
    if basis not in {"auto", "restricted_cubic_spline", "polynomial"}:
        raise ValueError(f"Unsupported age basis: {basis}")
    if basis in {"auto", "restricted_cubic_spline"}:
        try:
            return _restricted_cubic_spline_basis(age)
        except Exception:
            if basis == "restricted_cubic_spline":
                raise
    return _polynomial_age_basis(age, degree=degree), "polynomial"


def system_dysregulation_columns(columns: pd.Index | list[str]) -> list[str]:
    """Return physiological system dysregulation columns, excluding global summaries."""
    return sorted(
        column
        for column in columns
        if column.endswith("_dysregulation") and column != "global_dysregulation"
    )


def _restricted_cubic_spline_basis(age: pd.Series, df: int = 4) -> tuple[pd.DataFrame, str]:
    from patsy import dmatrix

    design = dmatrix(
        f"cr(age, df={df}) - 1",
        {"age": age},
        return_type="dataframe",
        NA_action="raise",
    )
    design = design.rename(columns={column: f"age_rcs_{index + 1}" for index, column in enumerate(design.columns)})
    design.index = age.index
    return design, "restricted_cubic_spline"


def _polynomial_age_basis(age: pd.Series, degree: int) -> pd.DataFrame:
    if degree < 1:
        raise ValueError("degree must be at least 1")
    centered = age - age.mean(skipna=True)
    data = {f"age_poly_{power}": centered**power for power in range(1, degree + 1)}
    return pd.DataFrame(data, index=age.index)


def _with_intercept(values: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(values.shape[0]), values])


def _clean_correlation(value: float) -> float:
    if pd.isna(value):
        return np.nan
    if np.isclose(value, 1.0):
        return 1.0
    if np.isclose(value, -1.0):
        return -1.0
    return float(value)
