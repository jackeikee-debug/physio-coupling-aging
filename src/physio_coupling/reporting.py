"""Manuscript table formatting helpers."""

import math

import pandas as pd


PRIMARY_COHORT_SUFFIX = "_adults_20plus"
AGE_STRATA_ORDER = ["20-39", "40-54", "55-69", "70+"]
TURNOVER_TO_AGE_STRATUM = {
    "20-39_to_40-54": "40-54",
    "40-54_to_55-69": "55-69",
    "55-69_to_70+": "70+",
}


def format_p_value(value: float) -> str:
    """Format p values for manuscript tables."""
    if pd.isna(value):
        return "NA"
    if value < 0.001:
        return f"{value:.2e}"
    return f"{value:.3f}"


def format_hr_ci_p(row: pd.Series) -> str:
    """Format hazard ratio, confidence interval, and p value."""
    return (
        f"{row['hazard_ratio']:.3f} "
        f"({row['ci_lower']:.3f}-{row['ci_upper']:.3f}), "
        f"p={format_p_value(float(row['p']))}"
    )


def _label_ari_variant(value: str) -> str:
    return {
        "classifier": "Classifier ARI",
        "covariance": "Covariance ARI",
    }.get(value, value)


def _label_allostatic_variant(value: str) -> str:
    return {
        "empirical": "Empirical AL",
        "clinical": "Clinical AL",
    }.get(value, value)


def build_survey_ari_tables(
    grid_summary: pd.DataFrame,
    diagnostics: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build pooled and cohort-specific manuscript tables for survey ARI estimates."""
    ari_terms = {"classifier_ari_z", "ari_z"}
    ari_rows = grid_summary[grid_summary["covariate"].isin(ari_terms)].copy()
    merge_cols = ["scope", "cohort", "allostatic_variant", "ari_variant"]
    diag_cols = [*merge_cols, "n", "events", "status"]
    ari_rows = ari_rows.merge(diagnostics[diag_cols], on=merge_cols, how="left")
    ari_rows["ari_label"] = ari_rows["ari_variant"].map(_label_ari_variant)
    ari_rows["allostatic_label"] = ari_rows["allostatic_variant"].map(_label_allostatic_variant)
    ari_rows["hr_95ci_p"] = ari_rows.apply(format_hr_ci_p, axis=1)

    output_cols = [
        "scope",
        "cohort",
        "adjustment_set",
        "allostatic_label",
        "ari_label",
        "n",
        "events",
        "hazard_ratio",
        "ci_lower",
        "ci_upper",
        "p",
        "hr_95ci_p",
        "status",
    ]
    scope_order = {"pooled": 0, "cohort_specific": 1}
    allostatic_order = {"empirical": 0, "clinical": 1}
    ari_order = {"classifier": 0, "covariance": 1}
    ari_rows["_scope_order"] = ari_rows["scope"].map(scope_order)
    ari_rows["_allostatic_order"] = ari_rows["allostatic_variant"].map(allostatic_order)
    ari_rows["_ari_order"] = ari_rows["ari_variant"].map(ari_order)
    sort_cols = ["_scope_order", "cohort", "_allostatic_order", "_ari_order"]
    ari_rows = ari_rows.sort_values(sort_cols).drop(
        columns=["_scope_order", "_allostatic_order", "_ari_order"]
    )
    ari_rows = ari_rows.reset_index(drop=True)
    pooled = ari_rows[ari_rows["scope"] == "pooled"][output_cols].reset_index(drop=True)
    cohort = ari_rows[ari_rows["scope"] == "cohort_specific"][output_cols].reset_index(drop=True)
    return pooled, cohort


def build_cohort_characteristics_table(inventory: pd.DataFrame) -> pd.DataFrame:
    """Build Table 1 from primary adult cohort inventory rows."""
    excluded_tokens = [
        "_ari_",
        "_system_scores_",
        "_mahalanobis_",
        "_graphical_lasso_",
        "_pca_first_component_",
        "_robust_mahalanobis_",
        "_zscore_aggregate_",
        "survey_design_pooled_survival",
    ]
    mask = inventory["cohort"].str.endswith(PRIMARY_COHORT_SUFFIX)
    for token in excluded_tokens:
        mask &= ~inventory["cohort"].str.contains(token, regex=False)

    table = inventory.loc[mask].copy()
    table["cohort"] = table["cohort"].str.removesuffix(PRIMARY_COHORT_SUFFIX)
    if "event_fraction" not in table.columns:
        table["event_fraction"] = table["n_events"] / table["n_participants"]
    table = table[
        [
            "cohort",
            "n_participants",
            "age_median",
            "age_mean",
            "n_events",
            "event_fraction",
            "followup_median",
        ]
    ].copy()
    table["age_mean"] = table["age_mean"].round(1)
    table["event_fraction"] = table["event_fraction"].round(3)
    return table.sort_values("cohort").reset_index(drop=True)


def _mode_or_missing(values: pd.Series) -> str | float:
    nonmissing = values.dropna()
    if nonmissing.empty:
        return math.nan
    return str(nonmissing.mode().sort_values().iloc[0])


def build_network_rewiring_table(metrics: pd.DataFrame, turnover: pd.DataFrame) -> pd.DataFrame:
    """Build age-stratified network rewiring summary table."""
    metric_summary = (
        metrics.groupby("age_stratum", observed=False)
        .agg(
            n_cohorts=("cohort", "nunique"),
            mean_density=("density", "mean"),
            mean_global_strength=("global_strength", "mean"),
            mean_modularity=("modularity", "mean"),
            modal_dominant_hub=("dominant_hub", _mode_or_missing),
        )
        .reset_index()
    )
    turnover_map = (
        turnover.assign(age_stratum=turnover["comparison"].map(TURNOVER_TO_AGE_STRATUM))
        .dropna(subset=["age_stratum"])
        .groupby("age_stratum", observed=False)["edge_turnover"]
        .mean()
        .rename("mean_edge_turnover_from_previous")
        .reset_index()
    )
    strata = pd.DataFrame({"age_stratum": AGE_STRATA_ORDER})
    table = strata.merge(metric_summary, on="age_stratum", how="left").merge(
        turnover_map, on="age_stratum", how="left"
    )
    table["age_stratum"] = pd.Categorical(
        table["age_stratum"], categories=AGE_STRATA_ORDER, ordered=True
    )
    table = table.sort_values("age_stratum").reset_index(drop=True)
    for column in [
        "mean_density",
        "mean_global_strength",
        "mean_modularity",
        "mean_edge_turnover_from_previous",
    ]:
        table[column] = table[column].round(3)
    return table


def build_bmi_excluded_sensitivity_table(
    coefficients: pd.DataFrame,
    lrt: pd.DataFrame,
) -> pd.DataFrame:
    """Build manuscript table for BMI-excluded cardiovascular-score sensitivity."""
    return _build_ari_lrt_sensitivity_table(coefficients, lrt)


def build_expanded_lab_allostatic_sensitivity_table(
    coefficients: pd.DataFrame,
    lrt: pd.DataFrame,
) -> pd.DataFrame:
    """Build manuscript table for expanded laboratory allostatic-load sensitivity."""
    return _build_ari_lrt_sensitivity_table(coefficients, lrt)


def build_cohort_heterogeneity_table(cohort_survey: pd.DataFrame) -> pd.DataFrame:
    """Build cohort-specific classifier ARI heterogeneity table."""
    rows = cohort_survey[
        cohort_survey["ari_label"].eq("Classifier ARI")
        & cohort_survey["scope"].eq("cohort_specific")
    ].copy()
    rows["direction"] = rows["hazard_ratio"].map(lambda value: "positive" if value > 1 else "inverse")
    rows["significant"] = rows["p"] < 0.05
    rows["support_category"] = rows.apply(
        lambda row: "positive_significant"
        if row["hazard_ratio"] > 1 and row["significant"]
        else "attenuated_or_null",
        axis=1,
    )
    rows["hr_95ci_p"] = rows.apply(format_hr_ci_p, axis=1)
    allostatic_order = {"Empirical AL": 0, "Clinical AL": 1}
    rows["_allostatic_order"] = rows["allostatic_label"].map(allostatic_order).fillna(99)
    rows = rows.sort_values(["cohort", "_allostatic_order"]).drop(columns=["_allostatic_order"]).reset_index(drop=True)
    return rows[
        [
            "cohort",
            "allostatic_label",
            "ari_label",
            "n",
            "events",
            "hazard_ratio",
            "ci_lower",
            "ci_upper",
            "p",
            "direction",
            "significant",
            "support_category",
            "hr_95ci_p",
        ]
    ]


def build_evidence_matrix(
    pooled_penalized: pd.DataFrame,
    pooled_survey: pd.DataFrame,
    bmi_excluded: pd.DataFrame,
    expanded_lab: pd.DataFrame,
    flexible_age: pd.DataFrame | None = None,
    survey_flexible_age: pd.DataFrame | None = None,
    loco: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build a compact primary-versus-sensitivity evidence matrix."""
    rows = []
    rows.append(
        _evidence_row(
            "Survey-design Cox: Empirical AL",
            _labeled_ari_row(pooled_survey, "Empirical AL", "Classifier ARI"),
            _labeled_ari_row(pooled_survey, "Empirical AL", "Covariance ARI"),
        )
    )
    rows.append(
        _evidence_row(
            "Survey-design Cox: Clinical AL",
            _labeled_ari_row(pooled_survey, "Clinical AL", "Classifier ARI"),
            _labeled_ari_row(pooled_survey, "Clinical AL", "Covariance ARI"),
        )
    )
    if survey_flexible_age is not None and not survey_flexible_age.empty:
        rows.extend(
            [
                _evidence_row(
                    "Survey-design flexible age: Empirical AL",
                    _model_covariate_row(
                        survey_flexible_age,
                        "survey_empirical_flexible_age_classifier_ari",
                        "classifier_ari_z",
                    ),
                    None,
                    overall_read="empirical allostatic-load signal disappears after flexible age modeling",
                ),
                _evidence_row(
                    "Survey-design flexible age: Clinical AL",
                    _model_covariate_row(
                        survey_flexible_age,
                        "survey_clinical_flexible_age_classifier_ari",
                        "classifier_ari_z",
                    ),
                    None,
                    classifier_interpretation="Small positive clinical-cutpoint signal",
                    overall_read="small clinical-cutpoint signal remains after flexible age modeling",
                ),
                _evidence_row(
                    "Survey-design age-residualized ARI: Empirical AL",
                    _model_covariate_row(
                        survey_flexible_age,
                        "survey_empirical_flexible_age_residualized_classifier_ari",
                        "classifier_ari_z_age_residual",
                    ),
                    None,
                    overall_read="empirical allostatic-load signal remains null after age residualization",
                ),
                _evidence_row(
                    "Survey-design age-residualized ARI: Clinical AL",
                    _model_covariate_row(
                        survey_flexible_age,
                        "survey_clinical_flexible_age_residualized_classifier_ari",
                        "classifier_ari_z_age_residual",
                    ),
                    None,
                    classifier_interpretation="Small positive clinical-cutpoint signal",
                    overall_read="small clinical-cutpoint signal remains after age residualization",
                ),
            ]
        )
    if flexible_age is not None and not flexible_age.empty:
        rows.append(
            _evidence_row(
                "Penalized flexible-age pooled Cox",
                _model_covariate_row(
                    flexible_age,
                    "flexible_age_allostatic_global_classifier_ari_z",
                    "classifier_ari_z",
                ),
                None,
                classifier_interpretation="Positive but age-sensitive",
                overall_read="classifier ARI remains positive but attenuates after flexible age adjustment",
            )
        )
        rows.append(
            _evidence_row(
                "Penalized age-residualized classifier ARI",
                _coefficient_row(flexible_age, "classifier_ari_z_age_residual"),
                None,
                classifier_interpretation="Attenuated or null",
                overall_read="argues against age-independent classifier ARI prediction",
            )
        )
    if loco is not None and not loco.empty:
        rows.append(
            _evidence_row(
                "Leave-one-cohort-out classifier ARI",
                _model_covariate_row(loco, "pooled_loco_classifier_ari", "loco_classifier_ari_z"),
                None,
                classifier_interpretation="Positive in held-out cohort prediction",
                overall_read="supports persistence under held-out cohort prediction but not age independence",
            )
        )
    rows.append(
        _evidence_row(
            "BMI-excluded cardiovascular score",
            _labeled_ari_row(bmi_excluded, None, "Classifier ARI"),
            _labeled_ari_row(bmi_excluded, None, "Covariance ARI"),
        )
    )
    rows.append(
        _evidence_row(
            "Expanded laboratory AL",
            _labeled_ari_row(expanded_lab, None, "Classifier ARI"),
            _labeled_ari_row(expanded_lab, None, "Covariance ARI"),
        )
    )
    rows.append(
        _evidence_row(
            "Pooled penalized Cox",
            _coefficient_row(pooled_penalized, "classifier_ari_z"),
            _coefficient_row(pooled_penalized, "ari_z"),
            classifier_interpretation="Positive in exploratory non-survey model",
            overall_read="exploratory non-survey model; strongest positive classifier ARI estimate",
        )
    )
    return pd.DataFrame(rows)


def _build_ari_lrt_sensitivity_table(
    coefficients: pd.DataFrame,
    lrt: pd.DataFrame,
) -> pd.DataFrame:
    """Build a compact ARI sensitivity table from Cox coefficients and LRT rows."""
    ari_terms = {"ari_z", "classifier_ari_z"}
    ari_rows = coefficients[coefficients["covariate"].isin(ari_terms)].copy()
    ari_rows["ari_label"] = ari_rows["covariate"].map(
        {
            "ari_z": "Covariance ARI",
            "classifier_ari_z": "Classifier ARI",
        }
    )
    lrt_lookup = lrt.set_index("full_model")["p"].to_dict() if not lrt.empty else {}
    ari_rows["lrt_p"] = ari_rows["model"].map(lrt_lookup)
    ari_rows["hr_95ci_p"] = ari_rows.apply(format_hr_ci_p, axis=1)
    order = {"Covariance ARI": 0, "Classifier ARI": 1}
    ari_rows["_order"] = ari_rows["ari_label"].map(order)
    ari_rows = ari_rows.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)
    return ari_rows[
        [
            "model",
            "ari_label",
            "hazard_ratio",
            "ci_lower",
            "ci_upper",
            "p",
            "lrt_p",
            "hr_95ci_p",
        ]
    ]


def _coefficient_row(df: pd.DataFrame, covariate: str) -> pd.Series | None:
    rows = df[df["covariate"].eq(covariate)]
    if rows.empty:
        return None
    return rows.iloc[-1]


def _model_covariate_row(df: pd.DataFrame, model: str, covariate: str) -> pd.Series | None:
    rows = df[df["model"].eq(model) & df["covariate"].eq(covariate)]
    if rows.empty:
        return _coefficient_row(df, covariate)
    return rows.iloc[0]


def _labeled_ari_row(
    df: pd.DataFrame,
    allostatic_label: str | None,
    ari_label: str,
) -> pd.Series | None:
    rows = df[df["ari_label"].eq(ari_label)]
    if allostatic_label is not None and "allostatic_label" in rows.columns:
        rows = rows[rows["allostatic_label"].eq(allostatic_label)]
    if rows.empty:
        return None
    return rows.iloc[0]


def _evidence_row(
    model_family: str,
    classifier_row: pd.Series | None,
    covariance_row: pd.Series | None,
    classifier_interpretation: str | None = None,
    covariance_interpretation: str | None = None,
    overall_read: str | None = None,
) -> dict[str, str]:
    classifier_interpretation = classifier_interpretation or _interpret_effect(classifier_row)
    covariance_interpretation = covariance_interpretation or _interpret_effect(covariance_row)
    return {
        "model_family": model_family,
        "classifier_ari": _effect_or_missing(classifier_row),
        "classifier_interpretation": classifier_interpretation,
        "covariance_ari": _effect_or_missing(covariance_row),
        "covariance_interpretation": covariance_interpretation,
        "overall_read": overall_read or _overall_read(classifier_interpretation, covariance_interpretation),
    }


def _effect_or_missing(row: pd.Series | None) -> str:
    if row is None:
        return "NA"
    return format_hr_ci_p(row)


def _interpret_effect(row: pd.Series | None) -> str:
    if row is None or pd.isna(row["hazard_ratio"]) or pd.isna(row["p"]):
        return "Not available"
    if row["hazard_ratio"] > 1 and row["p"] < 0.05:
        return "Positive support"
    if row["p"] < 0.05:
        return "Inverse signal"
    return "Attenuated or null"


def _overall_read(classifier_interpretation: str, covariance_interpretation: str) -> str:
    classifier_positive = classifier_interpretation.lower().startswith("positive")
    covariance_positive = covariance_interpretation.lower().startswith("positive")
    if classifier_positive and not covariance_positive:
        return "supports classifier ARI; covariance ARI inconsistent"
    if classifier_positive:
        return "supports both ARI variants"
    return "does not support age-independent classifier ARI inference"


def build_system_biomarker_coverage_table(missingness: pd.DataFrame) -> pd.DataFrame:
    """Summarize mapped and available biomarkers by system and cohort."""
    required = {"cohort", "system", "biomarker", "available", "missing_fraction"}
    missing = required.difference(missingness.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"biomarker missingness table is missing required columns: {missing_text}")

    primary_cohorts = {
        "continuous_1999_2000_adults_20plus",
        "continuous_2001_2002_adults_20plus",
        "continuous_2003_2004_adults_20plus",
        "continuous_2005_2006_adults_20plus",
        "nhanes3_adults_20plus",
    }
    rows = missingness[missingness["cohort"].isin(primary_cohorts)].copy()
    rows["cohort"] = rows["cohort"].str.removesuffix("_adults_20plus")
    rows["available"] = rows["available"].astype(str).str.lower().eq("true")
    rows["missing_fraction"] = pd.to_numeric(rows["missing_fraction"], errors="coerce")
    grouped = (
        rows.groupby(["cohort", "system"], observed=False)
        .agg(
            mapped_biomarkers=("biomarker", "nunique"),
            available_biomarkers=("available", "sum"),
            mean_missing_fraction_available=("missing_fraction", "mean"),
        )
        .reset_index()
    )
    grouped["available_fraction_of_mapped"] = (
        grouped["available_biomarkers"] / grouped["mapped_biomarkers"]
    )
    for column in ["mean_missing_fraction_available", "available_fraction_of_mapped"]:
        grouped[column] = grouped[column].round(3)
    return grouped.sort_values(["cohort", "system"]).reset_index(drop=True)
