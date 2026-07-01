import pandas as pd
import pytest
import warnings

from physio_coupling.system_scores import (
    assign_age_strata,
    build_reference_mask,
    compute_system_score_methods,
    compute_system_scores,
    exclude_system_biomarkers,
    mahalanobis_score,
    pca_system_score,
    robust_mahalanobis_score,
    summarize_scores_by_age_stratum,
    zscore_aggregate_score,
)


def test_zscore_aggregate_score_uses_reference_group_mean_and_sample_sd():
    df = pd.DataFrame(
        {
            "age": [20, 30, 60],
            "glucose": [10.0, 12.0, 14.0],
            "albumin": [5.0, 7.0, 9.0],
        }
    )
    reference_mask = df["age"].between(20, 39)

    result = zscore_aggregate_score(df, ["glucose", "albumin"], reference_mask=reference_mask)

    assert result.tolist() == pytest.approx([0.70710678, 0.70710678, 2.12132034])


def test_zscore_aggregate_score_ignores_missing_components_per_row():
    df = pd.DataFrame({"age": [20, 30, 60], "a": [1.0, 3.0, 5.0], "b": [2.0, 4.0, None]})

    result = zscore_aggregate_score(df, ["a", "b"], reference_mask=df["age"].between(20, 39))

    assert result.iloc[2] == pytest.approx(2.12132034)


def test_compute_system_scores_creates_one_column_per_system():
    df = pd.DataFrame(
        {
            "age": [20, 30, 60],
            "glucose": [10.0, 12.0, 14.0],
            "albumin": [5.0, 7.0, 9.0],
            "missing_marker": [1.0, 2.0, 3.0],
        }
    )
    systems = {"metabolic": ["glucose"], "liver": ["albumin"], "kidney": ["not_in_df"]}

    result = compute_system_scores(df, systems, reference_mask=df["age"].between(20, 39))

    assert "metabolic_dysregulation" in result.columns
    assert "liver_dysregulation" in result.columns
    assert "kidney_dysregulation" not in result.columns


def test_compute_system_score_methods_returns_requested_method_outputs():
    df = pd.DataFrame(
        {
            "age": [20, 25, 30, 35, 60],
            "glucose": [80.0, 85.0, 90.0, 95.0, 140.0],
            "triglycerides": [70.0, 75.0, 80.0, 85.0, 180.0],
            "albumin": [4.8, 4.7, 4.6, 4.5, 3.6],
        }
    )
    systems = {"metabolic": ["glucose", "triglycerides"], "liver": ["albumin"]}

    result = compute_system_score_methods(
        df,
        systems,
        reference_mask=df["age"].between(20, 39),
        methods=["zscore_aggregate", "mahalanobis"],
    )

    assert set(result) == {"zscore_aggregate", "mahalanobis"}
    assert "metabolic_dysregulation" in result["zscore_aggregate"]
    assert "metabolic_dysregulation" in result["mahalanobis"]
    assert result["mahalanobis"]["metabolic_dysregulation"].iloc[-1] > 0


def test_exclude_system_biomarkers_removes_only_requested_system_columns():
    system_columns = {
        "cardiovascular": ["systolic_blood_pressure", "bmi", "waist_circumference"],
        "metabolic": ["glucose", "bmi"],
    }

    filtered = exclude_system_biomarkers(system_columns, {"cardiovascular": ["bmi"]})

    assert filtered["cardiovascular"] == ["systolic_blood_pressure", "waist_circumference"]
    assert filtered["metabolic"] == ["glucose", "bmi"]
    assert system_columns["cardiovascular"] == [
        "systolic_blood_pressure",
        "bmi",
        "waist_circumference",
    ]


def test_build_reference_mask_uses_age_and_optional_healthy_exclusions():
    df = pd.DataFrame(
        {
            "age": [25, 35, 45, 30],
            "current_smoker": [0, 1, 0, 0],
            "diabetes_flag": [0, 0, 0, 1],
        }
    )

    mask = build_reference_mask(
        df,
        age_column="age",
        age_min=20,
        age_max=39,
        exclusion_columns=["current_smoker", "diabetes_flag"],
    )

    assert mask.tolist() == [True, False, False, False]


def test_mahalanobis_score_is_zero_at_reference_mean_and_larger_farther_away():
    df = pd.DataFrame(
        {
            "a": [0.0, 2.0, 1.0, 5.0],
            "b": [0.0, 2.0, 1.0, 5.0],
        }
    )
    reference_mask = pd.Series([True, True, False, False])

    result = mahalanobis_score(df, ["a", "b"], reference_mask=reference_mask, regularization=1e-6)

    assert result.iloc[2] == pytest.approx(0.0, abs=1e-6)
    assert result.iloc[3] > result.iloc[2]


def test_pca_system_score_returns_reference_centered_component_magnitude():
    df = pd.DataFrame(
        {
            "a": [0.0, 2.0, 1.0, 5.0],
            "b": [0.0, 2.0, 1.0, 5.0],
        }
    )
    reference_mask = pd.Series([True, True, False, False])

    result = pca_system_score(df, ["a", "b"], reference_mask=reference_mask)

    assert result.iloc[2] == pytest.approx(0.0, abs=1e-6)
    assert result.iloc[3] > result.iloc[2]


def test_robust_mahalanobis_score_returns_nonnegative_values():
    df = pd.DataFrame(
        {
            "a": [0.0, 1.0, 2.0, 3.0, 20.0],
            "b": [0.0, 1.2, 1.8, 3.4, 18.0],
        }
    )

    result = robust_mahalanobis_score(df, ["a", "b"], reference_mask=pd.Series([True] * 5))

    assert (result.dropna() >= 0).all()
    assert result.iloc[-1] > result.iloc[0]


def test_robust_mahalanobis_score_handles_collinear_reference_without_warning():
    df = pd.DataFrame(
        {
            "a": [0.0, 1.0, 2.0, 3.0, 10.0],
            "b": [0.0, 1.0, 2.0, 3.0, 10.0],
        }
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = robust_mahalanobis_score(df, ["a", "b"], reference_mask=pd.Series([True] * 5))

    assert caught == []
    assert result.iloc[-1] > result.iloc[0]


def test_assign_age_strata_uses_project_bins():
    ages = pd.Series([20, 39, 40, 54, 55, 69, 70, 85])

    result = assign_age_strata(ages)

    assert result.astype(str).tolist() == [
        "20-39",
        "20-39",
        "40-54",
        "40-54",
        "55-69",
        "55-69",
        "70+",
        "70+",
    ]


def test_summarize_scores_by_age_stratum_reports_n_mean_and_sem():
    df = pd.DataFrame(
        {
            "age_stratum": ["20-39", "20-39", "40-54"],
            "metabolic_dysregulation": [1.0, 3.0, 5.0],
        }
    )

    result = summarize_scores_by_age_stratum(df, ["metabolic_dysregulation"])

    young = result.loc[result["age_stratum"] == "20-39"].iloc[0]
    assert young["n"] == 2
    assert young["mean"] == 2.0
    assert young["sem"] == pytest.approx(1.0)
