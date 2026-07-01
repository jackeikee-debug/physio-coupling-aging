import pandas as pd

from physio_coupling.reporting import (
    build_bmi_excluded_sensitivity_table,
    build_cohort_characteristics_table,
    build_cohort_heterogeneity_table,
    build_evidence_matrix,
    build_expanded_lab_allostatic_sensitivity_table,
    build_network_rewiring_table,
    build_system_biomarker_coverage_table,
    build_survey_ari_tables,
    format_hr_ci_p,
    format_p_value,
)


def test_format_p_value_uses_fixed_or_scientific_notation() -> None:
    assert format_p_value(0.2484952) == "0.248"
    assert format_p_value(2.177408e-14) == "2.18e-14"


def test_format_hr_ci_p_compacts_effect_estimates() -> None:
    row = pd.Series(
        {
            "hazard_ratio": 1.126001,
            "ci_lower": 1.092235,
            "ci_upper": 1.160810,
            "p": 2.177408e-14,
        }
    )

    assert format_hr_ci_p(row) == "1.126 (1.092-1.161), p=2.18e-14"


def test_build_survey_ari_tables_splits_pooled_and_cohort_specific_rows() -> None:
    grid = pd.DataFrame(
        {
            "scope": ["pooled", "pooled", "cohort_specific"],
            "cohort": ["pooled", "pooled", "nhanes3"],
            "adjustment_set": [
                "full_demographics",
                "full_demographics",
                "collapsed_demographics",
            ],
            "allostatic_variant": ["empirical", "clinical", "clinical"],
            "ari_variant": ["classifier", "covariance", "classifier"],
            "covariate": ["classifier_ari_z", "ari_z", "classifier_ari_z"],
            "hazard_ratio": [1.1, 1.02, 1.2],
            "ci_lower": [1.01, 0.98, 1.1],
            "ci_upper": [1.2, 1.05, 1.3],
            "p": [0.01, 0.3, 0.001],
        }
    )
    diagnostics = pd.DataFrame(
        {
            "scope": ["pooled", "pooled", "cohort_specific"],
            "cohort": ["pooled", "pooled", "nhanes3"],
            "allostatic_variant": ["empirical", "clinical", "clinical"],
            "ari_variant": ["classifier", "covariance", "classifier"],
            "n": [1000, 1000, 500],
            "events": [100, 100, 80],
            "status": ["ok", "ok", "ok"],
        }
    )

    pooled, cohort = build_survey_ari_tables(grid, diagnostics)

    assert pooled["scope"].eq("pooled").all()
    assert cohort["scope"].eq("cohort_specific").all()
    assert pooled["hr_95ci_p"].tolist() == [
        "1.100 (1.010-1.200), p=0.010",
        "1.020 (0.980-1.050), p=0.300",
    ]
    assert cohort.loc[0, "n"] == 500
    assert cohort.loc[0, "events"] == 80


def test_build_cohort_characteristics_table_keeps_only_primary_cohorts() -> None:
    inventory = pd.DataFrame(
        {
            "cohort": [
                "continuous_1999_2000_adults_20plus",
                "continuous_1999_2000_ari_adults_20plus",
                "nhanes3_adults_20plus",
                "survey_design_pooled_survival_adults_20plus",
            ],
            "n_participants": [4880, 4112, 18825, 39136],
            "age_median": [49, 50, 46, 47],
            "age_mean": [50.54, 51.2, 49.49, 49.7],
            "n_events": [1662, 1300, 8592, 14291],
            "followup_median": [234, 200, 315, 210],
        }
    )

    table = build_cohort_characteristics_table(inventory)

    assert table["cohort"].tolist() == ["continuous_1999_2000", "nhanes3"]
    assert table["n_participants"].tolist() == [4880, 18825]


def test_build_network_rewiring_table_summarizes_age_strata_and_turnover() -> None:
    metrics = pd.DataFrame(
        {
            "age_stratum": ["20-39", "20-39", "70+", "70+"],
            "density": [0.5, 0.7, 0.4, 0.6],
            "global_strength": [0.8, 1.0, 1.1, 1.3],
            "modularity": [0.1, 0.2, 0.3, 0.4],
            "dominant_hub": ["kidney", "kidney", "hematological", "hematological"],
            "cohort": ["a", "b", "a", "b"],
        }
    )
    turnover = pd.DataFrame(
        {
            "comparison": ["20-39_to_40-54", "20-39_to_40-54"],
            "edge_turnover": [0.4, 0.6],
            "cohort": ["a", "b"],
        }
    )

    table = build_network_rewiring_table(metrics, turnover)

    assert table.loc[table["age_stratum"] == "20-39", "mean_density"].iloc[0] == 0.6
    assert table.loc[table["age_stratum"] == "70+", "modal_dominant_hub"].iloc[0] == "hematological"
    assert table.loc[table["age_stratum"] == "20-39", "mean_edge_turnover_from_previous"].isna().iloc[0]
    assert table.loc[table["age_stratum"] == "40-54", "mean_edge_turnover_from_previous"].iloc[0] == 0.5


def test_build_bmi_excluded_sensitivity_table_keeps_ari_rows_and_lrt_p_values() -> None:
    coefficients = pd.DataFrame(
        {
            "model": [
                "bmi_excluded_cardio_allostatic_global_ari",
                "bmi_excluded_cardio_allostatic_global_classifier_ari",
            ],
            "covariate": ["ari_z", "classifier_ari_z"],
            "hazard_ratio": [1.04, 1.23],
            "ci_lower": [1.02, 1.20],
            "ci_upper": [1.06, 1.25],
            "p": [0.001, 1e-20],
        }
    )
    lrt = pd.DataFrame(
        {
            "full_model": [
                "bmi_excluded_cardio_allostatic_global_ari",
                "bmi_excluded_cardio_allostatic_global_classifier_ari",
            ],
            "p": [0.002, 2e-10],
        }
    )

    table = build_bmi_excluded_sensitivity_table(coefficients, lrt)

    assert table["ari_label"].tolist() == ["Covariance ARI", "Classifier ARI"]
    assert table["lrt_p"].tolist() == [0.002, 2e-10]
    assert table["hr_95ci_p"].iloc[1] == "1.230 (1.200-1.250), p=1.00e-20"


def test_build_expanded_lab_allostatic_sensitivity_table_keeps_ari_rows_and_lrt_p_values() -> None:
    coefficients = pd.DataFrame(
        {
            "model": [
                "expanded_lab_allostatic_global_ari",
                "expanded_lab_allostatic_global_classifier_ari",
            ],
            "covariate": ["ari_z", "classifier_ari_z"],
            "hazard_ratio": [1.01, 1.18],
            "ci_lower": [0.99, 1.14],
            "ci_upper": [1.03, 1.22],
            "p": [0.2, 1e-8],
        }
    )
    lrt = pd.DataFrame(
        {
            "full_model": [
                "expanded_lab_allostatic_global_ari",
                "expanded_lab_allostatic_global_classifier_ari",
            ],
            "p": [0.3, 4e-7],
        }
    )

    table = build_expanded_lab_allostatic_sensitivity_table(coefficients, lrt)

    assert table["ari_label"].tolist() == ["Covariance ARI", "Classifier ARI"]
    assert table["lrt_p"].tolist() == [0.3, 4e-7]
    assert table["hr_95ci_p"].iloc[1] == "1.180 (1.140-1.220), p=1.00e-08"


def test_build_cohort_heterogeneity_table_labels_classifier_support() -> None:
    cohort_survey = pd.DataFrame(
        {
            "scope": ["cohort_specific", "cohort_specific", "cohort_specific"],
            "cohort": ["a", "a", "b"],
            "allostatic_label": ["Empirical AL", "Clinical AL", "Empirical AL"],
            "ari_label": ["Classifier ARI", "Classifier ARI", "Covariance ARI"],
            "hazard_ratio": [1.10, 0.98, 1.05],
            "ci_lower": [1.01, 0.90, 1.00],
            "ci_upper": [1.20, 1.06, 1.10],
            "p": [0.01, 0.50, 0.04],
            "n": [100, 100, 120],
            "events": [20, 20, 30],
        }
    )

    table = build_cohort_heterogeneity_table(cohort_survey)

    assert table["ari_label"].eq("Classifier ARI").all()
    assert table["support_category"].tolist() == ["positive_significant", "attenuated_or_null"]
    assert table["direction"].tolist() == ["positive", "inverse"]


def test_build_system_biomarker_coverage_table_summarizes_primary_cohorts() -> None:
    missingness = pd.DataFrame(
        {
            "cohort": [
                "a_adults_20plus",
                "a_adults_20plus",
                "a_ari_adults_20plus",
                "a_system_scores_adults_20plus",
                "continuous_1999_2000_adults_20plus",
            ],
            "system": ["metabolic", "metabolic", "metabolic", "metabolic", "liver"],
            "biomarker": ["glucose", "hba1c", "glucose", "glucose", "albumin"],
            "available": [True, False, True, True, True],
            "missing_fraction": [0.10, None, 0.05, 0.20, 0.30],
        }
    )

    table = build_system_biomarker_coverage_table(missingness)

    assert table["cohort"].tolist() == ["continuous_1999_2000"]
    assert table["mapped_biomarkers"].tolist() == [1]
    assert table["available_biomarkers"].tolist() == [1]
    assert table["available_fraction_of_mapped"].tolist() == [1.0]
    assert table["mean_missing_fraction_available"].tolist() == [0.3]


def test_build_evidence_matrix_summarizes_model_families() -> None:
    pooled_penalized = pd.DataFrame(
        {
            "model": [
                "pooled_age_sex_cycle_allostatic_global_ari",
                "pooled_age_sex_cycle_allostatic_global_classifier_ari",
            ],
            "covariate": ["ari_z", "classifier_ari_z"],
            "hazard_ratio": [0.99, 1.20],
            "ci_lower": [0.98, 1.18],
            "ci_upper": [1.01, 1.22],
            "p": [0.20, 1e-10],
        }
    )
    pooled_survey = pd.DataFrame(
        {
            "allostatic_label": ["Empirical AL", "Empirical AL", "Clinical AL", "Clinical AL"],
            "ari_label": ["Classifier ARI", "Covariance ARI", "Classifier ARI", "Covariance ARI"],
            "hazard_ratio": [1.03, 1.00, 1.06, 1.00],
            "ci_lower": [0.99, 0.98, 1.02, 0.98],
            "ci_upper": [1.07, 1.02, 1.09, 1.02],
            "p": [0.13, 0.85, 0.002, 0.83],
        }
    )
    bmi = pd.DataFrame(
        {
            "ari_label": ["Covariance ARI", "Classifier ARI"],
            "hazard_ratio": [0.99, 1.19],
            "ci_lower": [0.98, 1.17],
            "ci_upper": [1.00, 1.21],
            "p": [0.09, 1e-8],
        }
    )
    expanded = pd.DataFrame(
        {
            "ari_label": ["Covariance ARI", "Classifier ARI"],
            "hazard_ratio": [0.99, 1.21],
            "ci_lower": [0.98, 1.19],
            "ci_upper": [1.00, 1.23],
            "p": [0.009, 1e-12],
        }
    )
    flexible = pd.DataFrame(
        {
            "model": [
                "linear_age_classifier_ari",
                "spline_age_classifier_ari",
                "age_residualized_classifier_ari",
            ],
            "covariate": [
                "classifier_ari_z",
                "classifier_ari_z",
                "classifier_ari_z_age_residual",
            ],
            "hazard_ratio": [1.20, 1.13, 1.01],
            "ci_lower": [1.18, 1.11, 0.99],
            "ci_upper": [1.22, 1.15, 1.03],
            "p": [1e-10, 1e-5, 0.31],
        }
    )
    loco = pd.DataFrame(
        {
            "model": ["pooled_loco_classifier_ari"],
            "covariate": ["loco_classifier_ari_z"],
            "hazard_ratio": [1.19],
            "ci_lower": [1.17],
            "ci_upper": [1.21],
            "p": [1e-9],
        }
    )
    survey_flexible = pd.DataFrame(
        {
            "model": [
                "survey_empirical_flexible_age_classifier_ari",
                "survey_clinical_flexible_age_classifier_ari",
                "survey_empirical_flexible_age_residualized_classifier_ari",
                "survey_clinical_flexible_age_residualized_classifier_ari",
            ],
            "covariate": [
                "classifier_ari_z",
                "classifier_ari_z",
                "classifier_ari_z_age_residual",
                "classifier_ari_z_age_residual",
            ],
            "hazard_ratio": [1.01, 1.04, 1.01, 1.03],
            "ci_lower": [0.97, 1.00, 0.98, 1.00],
            "ci_upper": [1.05, 1.08, 1.04, 1.06],
            "p": [0.64, 0.028, 0.64, 0.028],
        }
    )

    matrix = build_evidence_matrix(
        pooled_penalized=pooled_penalized,
        pooled_survey=pooled_survey,
        bmi_excluded=bmi,
        expanded_lab=expanded,
        flexible_age=flexible,
        survey_flexible_age=survey_flexible,
        loco=loco,
    )

    assert matrix["model_family"].tolist() == [
        "Survey-design Cox: Empirical AL",
        "Survey-design Cox: Clinical AL",
        "Survey-design flexible age: Empirical AL",
        "Survey-design flexible age: Clinical AL",
        "Survey-design age-residualized ARI: Empirical AL",
        "Survey-design age-residualized ARI: Clinical AL",
        "Penalized flexible-age pooled Cox",
        "Penalized age-residualized classifier ARI",
        "Leave-one-cohort-out classifier ARI",
        "BMI-excluded cardiovascular score",
        "Expanded laboratory AL",
        "Pooled penalized Cox",
    ]
    assert matrix.loc[0, "classifier_interpretation"] == "Attenuated or null"
    assert matrix.loc[1, "classifier_interpretation"] == "Positive support"
    assert matrix.loc[2, "classifier_interpretation"] == "Attenuated or null"
    assert matrix.loc[3, "classifier_interpretation"] == "Small positive clinical-cutpoint signal"
    assert matrix.loc[4, "classifier_interpretation"] == "Attenuated or null"
    assert matrix.loc[5, "classifier_interpretation"] == "Small positive clinical-cutpoint signal"
    assert matrix.loc[6, "classifier_interpretation"] == "Positive but age-sensitive"
    assert matrix.loc[7, "classifier_interpretation"] == "Attenuated or null"
    assert matrix.loc[8, "classifier_interpretation"] == "Positive in held-out cohort prediction"
    assert matrix.loc[11, "classifier_interpretation"] == "Positive in exploratory non-survey model"
