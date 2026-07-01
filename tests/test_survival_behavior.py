import numpy as np
import pandas as pd

from physio_coupling.survival import (
    add_cycle_dummies,
    build_pooled_ari_sensitivity_model_specs,
    build_survival_model_specs,
    exploratory_idi_nri,
    likelihood_ratio_tests,
    prepare_step4_covariates,
    survival_calibration_table,
    compute_c_index,
    extract_cox_summary,
    fit_cox_model,
    group_ari_sensitivity_paths,
    make_quantile_groups,
    model_comparison_table,
    parse_ari_sensitivity_name,
)


def _toy_survival_data() -> pd.DataFrame:
    rng = np.random.default_rng(123)
    x = np.linspace(-2, 2, 80)
    duration = 20 - 4 * x + rng.normal(0, 0.5, size=len(x))
    duration = np.clip(duration, 1, None)
    event = np.ones(len(x), dtype=int)
    return pd.DataFrame({"time": duration, "event": event, "x": x, "age": 50 + x})


def test_fit_cox_model_returns_model_and_analysis_dataframe():
    df = _toy_survival_data()

    model, analysis_df = fit_cox_model(df, "time", "event", ["x"])

    assert "x" in model.params_.index
    assert list(analysis_df.columns) == ["time", "event", "x"]
    assert len(analysis_df) == len(df)


def test_fit_cox_model_drops_constant_covariates_after_complete_case_filtering():
    df = _toy_survival_data()
    df["constant"] = 1

    model, analysis_df = fit_cox_model(df, "time", "event", ["x", "constant"])

    assert "x" in model.params_.index
    assert "constant" not in model.params_.index
    assert list(analysis_df.columns) == ["time", "event", "x"]


def test_fit_cox_model_drops_binary_covariates_with_event_separation():
    df = _toy_survival_data()
    df.loc[:39, "event"] = 0
    df["separator"] = df["event"]

    model, analysis_df = fit_cox_model(df, "time", "event", ["x", "separator"])

    assert "x" in model.params_.index
    assert "separator" not in model.params_.index
    assert list(analysis_df.columns) == ["time", "event", "x"]


def test_fit_cox_model_accepts_case_weights():
    df = _toy_survival_data()
    df["weight"] = np.linspace(0.5, 2.0, len(df))

    model, analysis_df = fit_cox_model(df, "time", "event", ["x"], weights_col="weight")

    assert "x" in model.params_.index
    assert "weight" in analysis_df.columns
    assert list(analysis_df.columns) == ["time", "event", "weight", "x"]


def test_fit_cox_model_excludes_nonpositive_case_weights():
    df = _toy_survival_data()
    df["weight"] = np.linspace(0.5, 2.0, len(df))
    df.loc[[0, 1], "weight"] = [0.0, -1.0]

    model, analysis_df = fit_cox_model(df, "time", "event", ["x"], weights_col="weight")

    assert "x" in model.params_.index
    assert len(analysis_df) == len(df) - 2
    assert (analysis_df["weight"] > 0).all()


def test_extract_cox_summary_contains_hr_columns():
    df = _toy_survival_data()
    model, _ = fit_cox_model(df, "time", "event", ["x"])

    summary = extract_cox_summary(model, model_name="toy")

    assert summary.loc[0, "model"] == "toy"
    assert summary.loc[0, "covariate"] == "x"
    assert summary.loc[0, "hazard_ratio"] > 1
    assert {"ci_lower", "ci_upper", "p"}.issubset(summary.columns)


def test_compute_c_index_returns_value_between_zero_and_one():
    df = _toy_survival_data()
    model, analysis_df = fit_cox_model(df, "time", "event", ["x"])

    c_index = compute_c_index(model, analysis_df, "time", "event")

    assert 0 <= c_index <= 1


def test_model_comparison_table_reports_model_level_statistics():
    df = _toy_survival_data()
    model, analysis_df = fit_cox_model(df, "time", "event", ["x"])

    comparison = model_comparison_table({"toy": (model, analysis_df)}, "time", "event")

    assert comparison.loc[0, "model"] == "toy"
    assert comparison.loc[0, "n"] == len(df)
    assert "c_index" in comparison.columns


def test_make_quantile_groups_labels_ordered_groups():
    values = pd.Series([1, 2, 3, 4, 5, 6])

    result = make_quantile_groups(values, q=3, prefix="T")

    assert result.astype(str).tolist() == ["T1", "T1", "T2", "T2", "T3", "T3"]


def test_add_cycle_dummies_drops_reference_cycle_and_returns_dummy_columns():
    df = pd.DataFrame({"survey_cycle": ["1999-2000", "2001-2002", "2003-2004"]})

    result, dummy_columns = add_cycle_dummies(df, "survey_cycle")

    assert dummy_columns == ["cycle_2001_2002", "cycle_2003_2004"]
    assert "cycle_1999_2000" not in result.columns
    assert result["cycle_2001_2002"].tolist() == [0, 1, 0]
    assert result["cycle_2003_2004"].tolist() == [0, 0, 1]


def test_build_survival_model_specs_includes_allostatic_load_ladder():
    specs = build_survival_model_specs(
        score_columns=["metabolic_dysregulation", "liver_dysregulation"],
        cycle_columns=["cycle_2001_2002"],
    )

    assert specs["pooled_age_sex_cycle_allostatic"] == [
        "age",
        "sex_female",
        "allostatic_load_fraction",
        "cycle_2001_2002",
    ]
    assert specs["pooled_age_sex_cycle_allostatic_classifier_ari"] == [
        "age",
        "sex_female",
        "allostatic_load_fraction",
        "classifier_ari_z",
        "cycle_2001_2002",
    ]
    assert specs["pooled_age_sex_cycle_allostatic_global"] == [
        "age",
        "sex_female",
        "allostatic_load_fraction",
        "global_dysregulation",
        "cycle_2001_2002",
    ]
    assert specs["pooled_age_sex_cycle_allostatic_global_classifier_ari"] == [
        "age",
        "sex_female",
        "allostatic_load_fraction",
        "global_dysregulation",
        "classifier_ari_z",
        "cycle_2001_2002",
    ]


def test_build_survival_model_specs_can_exclude_system_score_model():
    specs = build_survival_model_specs(
        score_columns=["metabolic_dysregulation", "liver_dysregulation"],
        include_system_score_model=False,
    )

    assert "pooled_age_sex_cycle_systems_ari" not in specs


def test_parse_ari_sensitivity_name_extracts_metadata():
    result = parse_ari_sensitivity_name(
        "continuous_1999_2000_robust_mahalanobis_graphical_lasso_ari.csv"
    )

    assert result == {
        "cohort": "continuous_1999_2000",
        "system_score_method": "robust_mahalanobis",
        "covariance_method": "graphical_lasso",
    }


def test_parse_ari_sensitivity_name_extracts_empirical_metadata():
    result = parse_ari_sensitivity_name("continuous_1999_2000_mahalanobis_empirical_ari.csv")

    assert result == {
        "cohort": "continuous_1999_2000",
        "system_score_method": "mahalanobis",
        "covariance_method": "empirical",
    }


def test_parse_ari_sensitivity_name_extracts_nhanes3_metadata():
    result = parse_ari_sensitivity_name("nhanes3_robust_mahalanobis_graphical_lasso_ari.csv")

    assert result == {
        "cohort": "nhanes3",
        "system_score_method": "robust_mahalanobis",
        "covariance_method": "graphical_lasso",
    }


def test_group_ari_sensitivity_paths_groups_cycles_by_scoring_and_covariance_method():
    paths = [
        "continuous_1999_2000_zscore_aggregate_empirical_ari.csv",
        "continuous_2001_2002_zscore_aggregate_empirical_ari.csv",
        "continuous_1999_2000_robust_mahalanobis_graphical_lasso_ari.csv",
    ]

    result = group_ari_sensitivity_paths(paths)

    assert sorted(result) == [
        ("robust_mahalanobis", "graphical_lasso"),
        ("zscore_aggregate", "empirical"),
    ]
    assert [path.name for path in result[("zscore_aggregate", "empirical")]] == [
        "continuous_1999_2000_zscore_aggregate_empirical_ari.csv",
        "continuous_2001_2002_zscore_aggregate_empirical_ari.csv",
    ]


def test_build_pooled_ari_sensitivity_model_specs_adds_cycle_fixed_effects():
    specs = build_pooled_ari_sensitivity_model_specs(["cycle_2001_2002"])

    assert specs["pooled_age_sex_cycle_allostatic_global_ari"] == [
        "age",
        "sex_female",
        "allostatic_load_fraction",
        "global_dysregulation",
        "ari_z",
        "cycle_2001_2002",
    ]
    assert specs["pooled_age_sex_cycle_allostatic_global_classifier_ari"] == [
        "age",
        "sex_female",
        "allostatic_load_fraction",
        "global_dysregulation",
        "classifier_ari_z",
        "cycle_2001_2002",
    ]


def test_prepare_step4_covariates_adds_demographic_and_smoking_dummies_without_bmi():
    df = pd.DataFrame(
        {
            "age": [40, 50, 60, 70],
            "sex": [1, 2, 1, 2],
            "race_ethnicity": [1, 2, 3, 3],
            "education": [2, 3, 4, 4],
            "current_smoker": [0, 1, 0, 1],
            "bmi": [24.0, 31.0, 28.0, 26.0],
        }
    )

    result, covariates = prepare_step4_covariates(df, cycle_columns=["cycle_2001_2002"])

    assert covariates == [
        "age",
        "sex_female",
        "race_ethnicity_2",
        "race_ethnicity_3",
        "education_3",
        "education_4",
        "current_smoker",
        "cycle_2001_2002",
    ]
    assert "bmi" not in covariates
    assert result["sex_female"].tolist() == [0.0, 1.0, 0.0, 1.0]
    assert result["race_ethnicity_3"].tolist() == [0, 0, 1, 1]


def test_build_survival_model_specs_uses_step4_base_covariates():
    specs = build_survival_model_specs(
        score_columns=["metabolic_dysregulation"],
        cycle_columns=["cycle_2001_2002"],
        base_covariates=[
            "age",
            "sex_female",
            "race_ethnicity_2",
            "education_3",
            "current_smoker",
        ],
    )

    assert specs["pooled_age_sex_cycle"] == [
        "age",
        "sex_female",
        "race_ethnicity_2",
        "education_3",
        "current_smoker",
        "cycle_2001_2002",
    ]
    assert specs["pooled_age_sex_cycle_allostatic_global_classifier_ari"] == [
        "age",
        "sex_female",
        "race_ethnicity_2",
        "education_3",
        "current_smoker",
        "allostatic_load_fraction",
        "global_dysregulation",
        "classifier_ari_z",
        "cycle_2001_2002",
    ]


def test_likelihood_ratio_tests_reports_nested_model_comparisons():
    comparison = pd.DataFrame(
        {
            "model": ["age", "age_ari"],
            "n": [100, 100],
            "n_parameters": [1, 2],
            "log_likelihood": [-120.0, -115.0],
        }
    )

    result = likelihood_ratio_tests(comparison, [("age", "age_ari", "ari_increment")])

    assert result.loc[0, "comparison"] == "ari_increment"
    assert result.loc[0, "lr_statistic"] == 10.0
    assert result.loc[0, "df"] == 1
    assert result.loc[0, "same_n"]
    assert result.loc[0, "p"] < 0.01


def test_survival_calibration_table_groups_predicted_and_observed_risk():
    df = _toy_survival_data()
    model, analysis_df = fit_cox_model(df, "time", "event", ["x"])

    result = survival_calibration_table(model, analysis_df, "time", "event", time_horizon=10, n_groups=4)

    assert len(result) == 4
    assert {"risk_group", "n", "mean_predicted_risk", "observed_risk"}.issubset(result.columns)
    assert result["mean_predicted_risk"].between(0, 1).all()
    assert result["observed_risk"].between(0, 1).all()


def test_exploratory_idi_nri_compares_reduced_and_full_risk_scores():
    df = pd.DataFrame(
        {
            "time": [60, 80, 140, 150, 40],
            "event": [1, 1, 0, 0, 0],
            "reduced_risk": [0.30, 0.20, 0.25, 0.15, 0.10],
            "full_risk": [0.50, 0.35, 0.20, 0.10, 0.30],
        }
    )

    result = exploratory_idi_nri(
        df,
        duration_col="time",
        event_col="event",
        reduced_risk_col="reduced_risk",
        full_risk_col="full_risk",
        time_horizon=120,
    )

    assert result.loc[0, "n_events"] == 2
    assert result.loc[0, "n_nonevents"] == 2
    assert result.loc[0, "n_censored_before_horizon"] == 1
    assert result.loc[0, "idi"] > 0
    assert result.loc[0, "category_free_nri"] > 0
