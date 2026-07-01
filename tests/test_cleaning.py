import numpy as np
import pandas as pd
import pytest

from physio_coupling.cleaning import (
    create_disease_exclusion_flags,
    filter_adults,
    harmonize_units,
    log_transform_biomarkers,
    missingness_summary,
    winsorize_biomarkers,
)


def test_filter_adults_keeps_minimum_age_and_does_not_mutate_input():
    df = pd.DataFrame({"age": [19, 20, 39], "value": [1, 2, 3]})

    result = filter_adults(df)

    assert result["age"].tolist() == [20, 39]
    assert df["age"].tolist() == [19, 20, 39]


def test_missingness_summary_reports_counts_and_fractions():
    df = pd.DataFrame({"age": [20, None, 40], "glucose": [90, 100, None]})

    result = missingness_summary(df).set_index("column")

    assert result.loc["age", "missing_n"] == 1
    assert result.loc["glucose", "missing_fraction"] == pytest.approx(1 / 3)


def test_log_transform_biomarkers_creates_prefixed_columns_and_handles_nonpositive():
    df = pd.DataFrame({"crp": [1.0, np.e, 0.0, -1.0], "age": [20, 30, 40, 50]})

    result = log_transform_biomarkers(df, ["crp"])

    assert "log_crp" in result.columns
    assert result["log_crp"].iloc[0] == pytest.approx(0.0)
    assert result["log_crp"].iloc[1] == pytest.approx(1.0)
    assert result["log_crp"].iloc[2:].isna().all()
    assert "log_crp" not in df.columns


def test_winsorize_biomarkers_clips_to_quantiles_with_suffix():
    df = pd.DataFrame({"glucose": [1, 2, 3, 4, 100]})

    result = winsorize_biomarkers(df, ["glucose"], lower_quantile=0.2, upper_quantile=0.8)

    assert result["winsor_glucose"].min() == pytest.approx(1.8)
    assert result["winsor_glucose"].max() == pytest.approx(23.2)
    assert result["glucose"].max() == 100


def test_harmonize_units_applies_conversion_map_to_new_columns():
    df = pd.DataFrame({"creatinine_mg_dl": [1.0, 2.0]})
    conversion_map = {
        "creatinine_mg_dl": {
            "target_column": "creatinine_umol_l",
            "factor": 88.4,
        }
    }

    result = harmonize_units(df, conversion_map)

    assert result["creatinine_umol_l"].tolist() == pytest.approx([88.4, 176.8])
    assert "creatinine_umol_l" not in df.columns


def test_create_disease_exclusion_flags_combines_available_flags():
    df = pd.DataFrame(
        {
            "diabetes": [0, 1, 0, np.nan],
            "cancer": [0, 0, 1, 0],
            "age": [30, 40, 50, 60],
        }
    )

    result = create_disease_exclusion_flags(df, disease_columns=["diabetes", "cancer"])

    assert result["major_chronic_disease"].tolist() == [False, True, True, False]


def test_create_disease_exclusion_flags_rejects_missing_columns():
    with pytest.raises(ValueError, match="kidney"):
        create_disease_exclusion_flags(pd.DataFrame({"diabetes": [0]}), ["diabetes", "kidney"])
