"""Meta-analysis helpers for Cox model sensitivity summaries."""

from __future__ import annotations

import math

import pandas as pd


ARI_COVARIATES = ("ari_z", "classifier_ari_z")


def summarize_cox_sensitivity_meta_analysis(
    coefficient_table: pd.DataFrame,
    covariates: tuple[str, ...] = ARI_COVARIATES,
) -> pd.DataFrame:
    """Pool per-cohort Cox sensitivity coefficients by ARI specification."""
    if coefficient_table.empty:
        return pd.DataFrame()

    required_columns = [
        "cohort",
        "system_score_method",
        "covariance_method",
        "penalizer",
        "model",
        "covariate",
        "coef",
        "ci_lower",
        "ci_upper",
    ]
    missing = [column for column in required_columns if column not in coefficient_table.columns]
    if missing:
        raise ValueError(f"Missing required Cox coefficient columns: {missing}")

    ari_rows = coefficient_table.loc[coefficient_table["covariate"].isin(covariates)].copy()
    ari_rows = ari_rows.dropna(subset=["coef", "ci_lower", "ci_upper"])
    if ari_rows.empty:
        return pd.DataFrame()

    ari_rows["variance"] = ari_rows.apply(_variance_from_hazard_ratio_ci, axis=1)
    ari_rows = ari_rows.loc[ari_rows["variance"] > 0].copy()

    group_columns = [
        "system_score_method",
        "covariance_method",
        "penalizer",
        "model",
        "covariate",
    ]
    rows = []
    for keys, group in ari_rows.groupby(group_columns, sort=True, dropna=False):
        rows.append(_pool_group(keys, group, group_columns))
    return pd.DataFrame(rows)


def _variance_from_hazard_ratio_ci(row: pd.Series) -> float:
    lower = float(row["ci_lower"])
    upper = float(row["ci_upper"])
    if lower <= 0 or upper <= 0 or upper <= lower:
        return float("nan")
    se = (math.log(upper) - math.log(lower)) / (2 * 1.96)
    return se * se


def _pool_group(keys: tuple, group: pd.DataFrame, group_columns: list[str]) -> dict:
    effects = group["coef"].astype(float)
    variances = group["variance"].astype(float)
    fixed = _inverse_variance_pool(effects, variances)
    random_variances, tau2, q = _random_effects_variances(effects, variances)
    random = _inverse_variance_pool(effects, random_variances)
    degrees = max(len(group) - 1, 0)
    i2 = 0.0 if q <= degrees or q <= 0 else (q - degrees) / q

    row = dict(zip(group_columns, keys, strict=True))
    row.update(
        {
            "n_cohorts": int(group["cohort"].nunique()),
            "cohorts": ";".join(sorted(group["cohort"].astype(str).unique())),
            "fixed_coef": fixed["coef"],
            "fixed_se": fixed["se"],
            "fixed_hazard_ratio": math.exp(fixed["coef"]),
            "fixed_ci_lower": math.exp(fixed["coef"] - 1.96 * fixed["se"]),
            "fixed_ci_upper": math.exp(fixed["coef"] + 1.96 * fixed["se"]),
            "fixed_p": _two_sided_normal_p(fixed["coef"], fixed["se"]),
            "random_coef": random["coef"],
            "random_se": random["se"],
            "random_hazard_ratio": math.exp(random["coef"]),
            "random_ci_lower": math.exp(random["coef"] - 1.96 * random["se"]),
            "random_ci_upper": math.exp(random["coef"] + 1.96 * random["se"]),
            "random_p": _two_sided_normal_p(random["coef"], random["se"]),
            "q": float(q),
            "tau2": float(tau2),
            "i2": float(i2),
        }
    )
    return row


def _inverse_variance_pool(effects: pd.Series, variances: pd.Series) -> dict[str, float]:
    weights = 1 / variances
    weight_sum = float(weights.sum())
    coef = float((weights * effects).sum() / weight_sum)
    se = math.sqrt(1 / weight_sum)
    return {"coef": coef, "se": se}


def _random_effects_variances(
    effects: pd.Series,
    variances: pd.Series,
) -> tuple[pd.Series, float, float]:
    if len(effects) < 2:
        return variances.copy(), 0.0, 0.0

    weights = 1 / variances
    fixed_coef = float((weights * effects).sum() / weights.sum())
    q = float((weights * (effects - fixed_coef) ** 2).sum())
    c = float(weights.sum() - (weights**2).sum() / weights.sum())
    tau2 = 0.0 if c <= 0 else max(0.0, (q - (len(effects) - 1)) / c)
    return variances + tau2, tau2, q


def _two_sided_normal_p(coef: float, se: float) -> float:
    if se <= 0:
        return float("nan")
    z = abs(coef / se)
    return math.erfc(z / math.sqrt(2))
