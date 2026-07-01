from pathlib import Path

import pandas as pd

from physio_coupling.inventory import (
    build_biomarker_missingness,
    build_cohort_inventory,
    discover_data_files,
)


def test_build_cohort_inventory_summarizes_age_and_mortality():
    df = pd.DataFrame(
        {
            "seqn": [1, 2, 3],
            "age": [20, 40, 70],
            "mortality_event": [0, 1, 1],
            "followup_time": [100, 200, 300],
        }
    )

    result = build_cohort_inventory(
        df,
        cohort_name="nhanes3",
        age_column="age",
        event_column="mortality_event",
        followup_column="followup_time",
    )

    assert result.loc[0, "cohort"] == "nhanes3"
    assert result.loc[0, "n_participants"] == 3
    assert result.loc[0, "age_mean"] == 130 / 3
    assert result.loc[0, "n_events"] == 2
    assert result.loc[0, "followup_median"] == 200


def test_build_cohort_inventory_allows_missing_outcome_columns():
    df = pd.DataFrame({"seqn": [1, 2], "age": [20, 30]})

    result = build_cohort_inventory(df, cohort_name="raw_demo", age_column="age")

    assert result.loc[0, "n_participants"] == 2
    assert pd.isna(result.loc[0, "n_events"])
    assert pd.isna(result.loc[0, "followup_median"])


def test_build_biomarker_missingness_summarizes_available_columns_by_system():
    df = pd.DataFrame(
        {
            "seqn": [1, 2, 3],
            "glucose": [90, None, 100],
            "albumin": [4.0, 3.8, None],
        }
    )
    biomarker_systems = {"glucose": "metabolic", "albumin": "liver", "missing_marker": "kidney"}

    result = build_biomarker_missingness(df, biomarker_systems).set_index("biomarker")

    assert result.loc["glucose", "system"] == "metabolic"
    assert result.loc["glucose", "missing_n"] == 1
    assert result.loc["albumin", "available"] == True
    assert result.loc["missing_marker", "available"] == False


def test_discover_data_files_returns_supported_files(tmp_path: Path):
    (tmp_path / "a.csv").write_text("seqn,age\n1,20\n", encoding="utf-8")
    (tmp_path / "b.parquet").write_text("placeholder", encoding="utf-8")
    (tmp_path / "ignore.txt").write_text("ignore", encoding="utf-8")

    result = discover_data_files([tmp_path])

    assert [path.name for path in result] == ["a.csv", "b.parquet"]
