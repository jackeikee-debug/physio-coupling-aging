import numpy as np
import pandas as pd
import pytest

from physio_coupling.rewiring import (
    compute_ari_table,
    classifier_probability_ari,
    covariance_likelihood_ari,
    estimate_group_covariance,
    standardize_ari,
)


def test_covariance_likelihood_ari_is_higher_for_old_like_correlation_pattern():
    system_scores = pd.DataFrame(
        {
            "metabolic": [1.0, 1.0],
            "kidney": [1.0, -1.0],
        }
    )
    young_covariance = pd.DataFrame([[1.0, -0.8], [-0.8, 1.0]], columns=["metabolic", "kidney"])
    old_covariance = pd.DataFrame([[1.0, 0.8], [0.8, 1.0]], columns=["metabolic", "kidney"])

    result = covariance_likelihood_ari(system_scores, young_covariance, old_covariance)

    assert result.iloc[0] > result.iloc[1]
    assert result.iloc[0] > 0
    assert result.iloc[1] < 0


def test_covariance_likelihood_ari_returns_na_for_incomplete_rows():
    system_scores = pd.DataFrame({"a": [1.0, np.nan], "b": [1.0, 2.0]})
    covariance = pd.DataFrame([[1.0, 0.2], [0.2, 1.0]], columns=["a", "b"])

    result = covariance_likelihood_ari(system_scores, covariance, covariance)

    assert result.iloc[0] == pytest.approx(0.0)
    assert pd.isna(result.iloc[1])


def test_estimate_group_covariance_preserves_column_order_and_regularizes_diagonal():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [2.0, 4.0, 6.0]})

    result = estimate_group_covariance(df, ["a", "b"], regularization=0.1)

    assert list(result.index) == ["a", "b"]
    assert list(result.columns) == ["a", "b"]
    assert result.loc["a", "a"] > df["a"].var()


def test_standardize_ari_has_zero_mean_and_unit_sample_sd():
    values = pd.Series([1.0, 2.0, 3.0])

    result = standardize_ari(values)

    assert result.mean() == pytest.approx(0.0)
    assert result.std(ddof=1) == pytest.approx(1.0)


def test_classifier_probability_ari_returns_old_group_probability():
    system_scores = pd.DataFrame(
        {
            "a": [-2, -1, -1.5, 1.5, 2, 2.5],
            "b": [-2, -1, -1.5, 1.5, 2, 2.5],
        }
    )
    labels = pd.Series(["20-39", "20-39", "20-39", "70+", "70+", "70+"])

    result = classifier_probability_ari(system_scores, labels, old_label="70+")

    assert result.iloc[-1] > result.iloc[0]
    assert result.between(0, 1).all()


def test_compute_ari_table_adds_metadata_and_standardized_ari_columns():
    df = pd.DataFrame(
        {
            "age_stratum": ["20-39", "20-39", "20-39", "20-39", "70+", "70+", "70+", "70+"],
            "a_dysregulation": [-2.0, -1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "b_dysregulation": [2.0, 1.0, -1.0, -2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )

    result = compute_ari_table(
        df,
        ["a_dysregulation", "b_dysregulation"],
        system_score_method="zscore_aggregate",
        covariance_method="empirical",
    )

    assert result["system_score_method"].unique().tolist() == ["zscore_aggregate"]
    assert result["covariance_method"].unique().tolist() == ["empirical"]
    assert {"ari_raw", "ari_z", "classifier_ari_probability", "classifier_ari_z"}.issubset(result.columns)
    assert result["classifier_ari_z"].notna().all()


def test_estimate_group_covariance_supports_graphical_lasso_method():
    df = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0, 5.0],
            "b": [1.0, 2.1, 2.9, 4.1, 5.2],
        }
    )

    result = estimate_group_covariance(df, ["a", "b"], method="graphical_lasso", alpha=0.1)

    assert list(result.index) == ["a", "b"]
    assert list(result.columns) == ["a", "b"]
    assert result.loc["a", "a"] > 0


def test_graphical_lasso_covariance_handles_large_scale_differences():
    x = np.linspace(-2.0, 2.0, 200)
    df = pd.DataFrame(
        {
            "small": np.sin(x) + 1.0,
            "large": x * 100_000.0 + 100_000.0,
            "huge": x * 500_000.0 + np.cos(x) * 10.0 + 500_000.0,
        }
    )

    result = estimate_group_covariance(
        df,
        ["small", "large", "huge"],
        method="graphical_lasso",
        alpha=0.05,
    )

    assert result.loc["huge", "huge"] > result.loc["large", "large"]
    assert result.loc["large", "large"] > result.loc["small", "small"]
