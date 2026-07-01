"""Survival modeling helpers."""

import re
from pathlib import Path

import pandas as pd

from physio_coupling.revision_diagnostics import make_age_basis
from physio_coupling.utils import ensure_columns


def make_quantile_groups(values: pd.Series, q: int = 4, prefix: str = "Q") -> pd.Categorical:
    """Assign nonmissing values to ordered quantile groups."""
    ranked = values.rank(method="first")
    groups = pd.qcut(ranked, q=q, labels=[f"{prefix}{index}" for index in range(1, q + 1)])
    return groups


def add_cycle_dummies(
    df: pd.DataFrame,
    cycle_column: str = "survey_cycle",
    prefix: str = "cycle",
) -> tuple[pd.DataFrame, list[str]]:
    """Add survey-cycle fixed-effect dummy variables, dropping the first cycle."""
    ensure_columns(df.columns, [cycle_column])
    result = df.copy()
    dummies = pd.get_dummies(result[cycle_column], prefix=prefix, dtype=int)
    if dummies.empty:
        return result, []

    dummies = dummies.rename(columns={column: re.sub(r"[^0-9A-Za-z_]+", "_", column) for column in dummies.columns})
    dummies = dummies.reindex(sorted(dummies.columns), axis=1)
    dummy_columns = list(dummies.columns[1:])
    result = pd.concat([result, dummies[dummy_columns]], axis=1)
    return result, dummy_columns


def prepare_step4_covariates(
    df: pd.DataFrame,
    cycle_columns: list[str] | None = None,
    include_bmi: bool = False,
    require_smoking: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Create the Step 4 demographic, smoking, and optional BMI Cox covariates."""
    cycle_columns = [] if cycle_columns is None else cycle_columns
    required = ["age", "sex", "race_ethnicity", "education"]
    if require_smoking:
        required.append("current_smoker")
    if include_bmi:
        required.append("bmi")
    ensure_columns(df.columns, required)

    result = df.copy()
    result["sex_female"] = (result["sex"] == 2).astype(float)
    categorical_covariates = []
    for column in ["race_ethnicity", "education"]:
        dummies = pd.get_dummies(result[column], prefix=column, dtype=int)
        dummies = dummies.rename(columns={name: re.sub(r"[^0-9A-Za-z_]+", "_", name) for name in dummies.columns})
        dummies = dummies.reindex(sorted(dummies.columns), axis=1)
        dummy_columns = list(dummies.columns[1:])
        result = pd.concat([result, dummies[dummy_columns]], axis=1)
        categorical_covariates.extend(dummy_columns)

    covariates = ["age", "sex_female", *categorical_covariates]
    if "current_smoker" in result.columns:
        result["current_smoker"] = result["current_smoker"].astype(float)
        covariates.append("current_smoker")
    if include_bmi:
        covariates.append("bmi")
    covariates.extend(cycle_columns)
    return result, covariates


def add_flexible_age_covariates(
    df: pd.DataFrame,
    age_column: str = "age",
    basis: str = "auto",
    degree: int = 3,
    prefix: str = "flex_age",
) -> tuple[pd.DataFrame, list[str], str]:
    """Add flexible age covariates for revision Cox models."""
    ensure_columns(df.columns, [age_column])
    age_basis, basis_name = make_age_basis(
        pd.to_numeric(df[age_column], errors="coerce"),
        basis=basis,
        degree=degree,
    )
    result = df.copy()
    age_columns = [f"{prefix}_{index + 1}" for index in range(age_basis.shape[1])]
    age_basis = age_basis.copy()
    age_basis.columns = age_columns
    result = pd.concat([result, age_basis], axis=1)
    return result, age_columns, basis_name


def build_revision_flexible_age_model_specs(
    base_covariates: list[str],
    flexible_age_columns: list[str],
    ari_columns: list[str] | None = None,
    age_column: str = "age",
) -> dict[str, list[str]]:
    """Build revision Cox specs comparing linear, flexible, and residualized ARI models."""
    ari_columns = ["ari_z", "classifier_ari_z"] if ari_columns is None else ari_columns
    non_age_covariates = [covariate for covariate in base_covariates if covariate != age_column]
    specs = {}
    for ari_column in ari_columns:
        adjustment_columns = ["allostatic_load_fraction", "global_dysregulation"]
        specs[f"linear_age_allostatic_global_{ari_column}"] = [
            *base_covariates,
            *adjustment_columns,
            ari_column,
        ]
        specs[f"flexible_age_allostatic_global_{ari_column}"] = [
            *flexible_age_columns,
            *non_age_covariates,
            *adjustment_columns,
            ari_column,
        ]
        specs[f"flexible_age_allostatic_global_{ari_column}_age_residual"] = [
            *flexible_age_columns,
            *non_age_covariates,
            *adjustment_columns,
            f"{ari_column}_age_residual",
        ]
    return specs


def build_survival_model_specs(
    score_columns: list[str],
    cycle_columns: list[str] | None = None,
    prefix: str = "pooled_age_sex_cycle",
    include_system_score_model: bool = True,
    base_covariates: list[str] | None = None,
) -> dict[str, list[str]]:
    """Build the core Cox model ladder, including allostatic load comparators."""
    cycle_columns = [] if cycle_columns is None else cycle_columns
    base_covariates = ["age", "sex_female"] if base_covariates is None else base_covariates
    base = [*base_covariates, *cycle_columns]
    with_global = [*base_covariates, "global_dysregulation", *cycle_columns]
    specs = {
        f"{prefix}_age_only": ["age"],
        prefix: base,
        f"{prefix}_global": with_global,
        f"{prefix}_allostatic": [
            *base_covariates,
            "allostatic_load_fraction",
            *cycle_columns,
        ],
        f"{prefix}_allostatic_global": [
            *base_covariates,
            "allostatic_load_fraction",
            "global_dysregulation",
            *cycle_columns,
        ],
        f"{prefix}_ari": [*base_covariates, "ari_z", *cycle_columns],
        f"{prefix}_global_ari": [
            *base_covariates,
            "global_dysregulation",
            "ari_z",
            *cycle_columns,
        ],
        f"{prefix}_allostatic_ari": [
            *base_covariates,
            "allostatic_load_fraction",
            "ari_z",
            *cycle_columns,
        ],
        f"{prefix}_allostatic_global_ari": [
            *base_covariates,
            "allostatic_load_fraction",
            "global_dysregulation",
            "ari_z",
            *cycle_columns,
        ],
        f"{prefix}_classifier_ari": [
            *base_covariates,
            "classifier_ari_z",
            *cycle_columns,
        ],
        f"{prefix}_global_classifier_ari": [
            *base_covariates,
            "global_dysregulation",
            "classifier_ari_z",
            *cycle_columns,
        ],
        f"{prefix}_allostatic_classifier_ari": [
            *base_covariates,
            "allostatic_load_fraction",
            "classifier_ari_z",
            *cycle_columns,
        ],
        f"{prefix}_allostatic_global_classifier_ari": [
            *base_covariates,
            "allostatic_load_fraction",
            "global_dysregulation",
            "classifier_ari_z",
            *cycle_columns,
        ],
    }
    if include_system_score_model:
        specs[f"{prefix}_systems_ari"] = [
            *base_covariates,
            *score_columns,
            "ari_z",
            *cycle_columns,
        ]
    return specs


def parse_ari_sensitivity_name(file_name: str) -> dict[str, str]:
    """Parse ARI sensitivity file names into cohort and method metadata."""
    stem = file_name.removesuffix(".csv")
    if not stem.endswith("_ari"):
        raise ValueError(f"Cannot parse ARI sensitivity file name: {file_name}")
    stem = stem.removesuffix("_ari")
    parts = stem.split("_")
    if len(parts) >= 5 and parts[0] == "continuous":
        cohort = "_".join(parts[:3])
        method_parts = parts[3:]
    elif len(parts) >= 3 and parts[0] == "nhanes3":
        cohort = "nhanes3"
        method_parts = parts[1:]
    else:
        raise ValueError(f"Cannot parse ARI sensitivity file name: {file_name}")
    if method_parts[-2:] == ["graphical", "lasso"]:
        covariance_method = "graphical_lasso"
        system_score_method = "_".join(method_parts[:-2])
    elif method_parts[-1] == "empirical":
        covariance_method = "empirical"
        system_score_method = "_".join(method_parts[:-1])
    else:
        raise ValueError(f"Cannot parse covariance method from: {file_name}")
    return {
        "cohort": cohort,
        "system_score_method": system_score_method,
        "covariance_method": covariance_method,
    }


def group_ari_sensitivity_paths(paths) -> dict[tuple[str, str], list[Path]]:
    """Group ARI sensitivity files by system-score and covariance methods."""
    grouped: dict[tuple[str, str], list[Path]] = {}
    for path_like in paths:
        path = Path(path_like)
        metadata = parse_ari_sensitivity_name(path.name)
        key = (metadata["system_score_method"], metadata["covariance_method"])
        grouped.setdefault(key, []).append(path)
    return {key: sorted(value) for key, value in sorted(grouped.items())}


def build_pooled_ari_sensitivity_model_specs(cycle_columns: list[str] | None = None) -> dict[str, list[str]]:
    """Build pooled Cox models used for ARI sensitivity specifications."""
    cycle_columns = [] if cycle_columns is None else cycle_columns
    return {
        "pooled_age_sex_cycle_allostatic_global_ari": [
            "age",
            "sex_female",
            "allostatic_load_fraction",
            "global_dysregulation",
            "ari_z",
            *cycle_columns,
        ],
        "pooled_age_sex_cycle_allostatic_global_classifier_ari": [
            "age",
            "sex_female",
            "allostatic_load_fraction",
            "global_dysregulation",
            "classifier_ari_z",
            *cycle_columns,
        ],
    }


def fit_cox_model(
    df: pd.DataFrame,
    duration_col: str,
    event_col: str,
    covariates: list[str],
    penalizer: float = 0.01,
    weights_col: str | None = None,
):
    """Placeholder for a Cox proportional hazards model."""
    from lifelines import CoxPHFitter

    model_columns = [duration_col, event_col, *([] if weights_col is None else [weights_col]), *covariates]
    ensure_columns(df.columns, model_columns)
    analysis_df = df[model_columns].dropna().copy()
    if weights_col is not None:
        analysis_df = analysis_df.loc[analysis_df[weights_col] > 0].copy()
    if analysis_df.empty:
        raise ValueError("No complete rows available for Cox model")
    retained_covariates = [
        covariate for covariate in covariates if analysis_df[covariate].nunique(dropna=False) > 1
    ]
    retained_covariates = [
        covariate
        for covariate in retained_covariates
        if not _has_event_separation(analysis_df, covariate, event_col)
    ]
    if not retained_covariates:
        raise ValueError("No nonconstant covariates available for Cox model")
    analysis_df = analysis_df[
        [duration_col, event_col, *([] if weights_col is None else [weights_col]), *retained_covariates]
    ].copy()

    model = CoxPHFitter(penalizer=penalizer)
    fit_kwargs = {"duration_col": duration_col, "event_col": event_col}
    if weights_col is not None:
        fit_kwargs["weights_col"] = weights_col
        fit_kwargs["robust"] = True
    model.fit(analysis_df, **fit_kwargs)
    return model, analysis_df


def _has_event_separation(df: pd.DataFrame, covariate: str, event_col: str) -> bool:
    values = df[covariate]
    if values.nunique(dropna=False) > 2:
        return False
    grouped_variance = values.groupby(df[event_col].astype(bool)).var()
    if len(grouped_variance) < 2:
        return True
    return bool((grouped_variance.fillna(0) <= 1e-12).any())


def extract_cox_summary(model, model_name: str) -> pd.DataFrame:
    """Extract hazard ratios and confidence intervals from a fitted Cox model."""
    summary = model.summary.reset_index().rename(columns={"covariate": "covariate"})
    output = pd.DataFrame(
        {
            "model": model_name,
            "covariate": summary["covariate"],
            "coef": summary["coef"],
            "hazard_ratio": summary["exp(coef)"],
            "ci_lower": summary["exp(coef) lower 95%"],
            "ci_upper": summary["exp(coef) upper 95%"],
            "p": summary["p"],
        }
    )
    return output


def proportional_hazards_diagnostic(model) -> pd.DataFrame:
    """Placeholder for proportional hazards diagnostics."""
    raise NotImplementedError("Implement proportional hazards diagnostics.")


def compute_c_index(model, df: pd.DataFrame, duration_col: str, event_col: str) -> float:
    """Placeholder for model concordance index."""
    return float(model.concordance_index_)


def model_comparison_table(
    models: dict[str, tuple[object, pd.DataFrame]],
    duration_col: str,
    event_col: str,
) -> pd.DataFrame:
    """Placeholder for survival model comparison table."""
    rows = []
    for model_name, (model, analysis_df) in models.items():
        rows.append(
            {
                "model": model_name,
                "n": int(len(analysis_df)),
                "n_events": int(analysis_df[event_col].sum()),
                "n_parameters": int(len(model.params_)),
                "c_index": compute_c_index(model, analysis_df, duration_col, event_col),
                "log_likelihood": float(model.log_likelihood_),
                "partial_aic": float(model.AIC_partial_),
            }
        )
    return pd.DataFrame(rows)


def likelihood_ratio_tests(
    comparison_table: pd.DataFrame,
    pairs: list[tuple[str, str, str]],
) -> pd.DataFrame:
    """Compute likelihood-ratio tests for named nested model pairs."""
    ensure_columns(comparison_table.columns, ["model", "n", "n_parameters", "log_likelihood"])
    indexed = comparison_table.set_index("model", drop=False)
    rows = []
    from scipy.stats import chi2

    for reduced_model, full_model, comparison_name in pairs:
        if reduced_model not in indexed.index or full_model not in indexed.index:
            continue
        reduced = indexed.loc[reduced_model]
        full = indexed.loc[full_model]
        df = int(full["n_parameters"] - reduced["n_parameters"])
        lr_statistic = float(2 * (full["log_likelihood"] - reduced["log_likelihood"]))
        p_value = float(chi2.sf(max(lr_statistic, 0), df)) if df > 0 else float("nan")
        rows.append(
            {
                "comparison": comparison_name,
                "reduced_model": reduced_model,
                "full_model": full_model,
                "n_reduced": int(reduced["n"]),
                "n_full": int(full["n"]),
                "same_n": bool(reduced["n"] == full["n"]),
                "df": df,
                "lr_statistic": lr_statistic,
                "p": p_value,
            }
        )
    return pd.DataFrame(rows)


def survival_calibration_table(
    model,
    analysis_df: pd.DataFrame,
    duration_col: str,
    event_col: str,
    time_horizon: float,
    n_groups: int = 10,
) -> pd.DataFrame:
    """Summarize predicted versus observed event risk at a fixed time horizon."""
    from lifelines import KaplanMeierFitter

    predictions = model.predict_survival_function(analysis_df, times=[time_horizon]).T.iloc[:, 0]
    calibration = analysis_df[[duration_col, event_col]].copy()
    calibration["predicted_risk"] = 1 - predictions.to_numpy()
    calibration["risk_group"] = make_quantile_groups(
        calibration["predicted_risk"],
        q=n_groups,
        prefix="G",
    )

    rows = []
    for risk_group, group_df in calibration.groupby("risk_group", observed=False):
        fitter = KaplanMeierFitter()
        fitter.fit(group_df[duration_col], event_observed=group_df[event_col])
        observed_survival = float(fitter.survival_function_at_times(time_horizon).iloc[0])
        rows.append(
            {
                "risk_group": str(risk_group),
                "n": int(len(group_df)),
                "n_events": int(group_df[event_col].sum()),
                "time_horizon": float(time_horizon),
                "mean_predicted_risk": float(group_df["predicted_risk"].mean()),
                "observed_risk": 1 - observed_survival,
            }
        )
    return pd.DataFrame(rows)


def exploratory_idi_nri(
    df: pd.DataFrame,
    duration_col: str,
    event_col: str,
    reduced_risk_col: str,
    full_risk_col: str,
    time_horizon: float,
) -> pd.DataFrame:
    """Compute exploratory fixed-horizon IDI and category-free NRI."""
    ensure_columns(df.columns, [duration_col, event_col, reduced_risk_col, full_risk_col])
    analysis = df[[duration_col, event_col, reduced_risk_col, full_risk_col]].dropna().copy()
    event_mask = (analysis[event_col] == 1) & (analysis[duration_col] <= time_horizon)
    nonevent_mask = analysis[duration_col] >= time_horizon
    censored_before_horizon = (~event_mask) & (~nonevent_mask)
    usable = analysis.loc[event_mask | nonevent_mask].copy()
    usable["event_by_horizon"] = event_mask.loc[usable.index].astype(int)
    usable["risk_delta"] = usable[full_risk_col] - usable[reduced_risk_col]

    events = usable.loc[usable["event_by_horizon"] == 1, "risk_delta"]
    nonevents = usable.loc[usable["event_by_horizon"] == 0, "risk_delta"]
    event_discrimination = float(events.mean()) if len(events) else float("nan")
    nonevent_discrimination = float(nonevents.mean()) if len(nonevents) else float("nan")
    event_up = float((events > 0).mean()) if len(events) else float("nan")
    event_down = float((events < 0).mean()) if len(events) else float("nan")
    nonevent_down = float((nonevents < 0).mean()) if len(nonevents) else float("nan")
    nonevent_up = float((nonevents > 0).mean()) if len(nonevents) else float("nan")

    return pd.DataFrame(
        [
            {
                "time_horizon": float(time_horizon),
                "n_usable": int(len(usable)),
                "n_events": int((usable["event_by_horizon"] == 1).sum()),
                "n_nonevents": int((usable["event_by_horizon"] == 0).sum()),
                "n_censored_before_horizon": int(censored_before_horizon.sum()),
                "event_mean_risk_delta": event_discrimination,
                "nonevent_mean_risk_delta": nonevent_discrimination,
                "idi": event_discrimination - nonevent_discrimination,
                "event_nri_component": event_up - event_down,
                "nonevent_nri_component": nonevent_down - nonevent_up,
                "category_free_nri": (event_up - event_down) + (nonevent_down - nonevent_up),
            }
        ]
    )
