import pandas as pd

from physio_coupling.survey_design import (
    build_survey_cox_model_grid,
    build_sample_reconciliation_table,
    load_survey_design_config,
    summarize_survey_design_variables,
)


def test_load_survey_design_config_reads_dataset_specs(tmp_path):
    config_path = tmp_path / "survey_design.yml"
    config_path.write_text(
        """
        datasets:
          example:
            weight: weight
            strata: strata
            psu: psu
        """,
        encoding="utf-8",
    )

    config = load_survey_design_config(config_path)

    assert config["datasets"]["example"] == {
        "weight": "weight",
        "strata": "strata",
        "psu": "psu",
    }


def test_summarize_survey_design_variables_counts_complete_positive_design_rows():
    df = pd.DataFrame(
        {
            "weight": [1.0, 2.0, 0.0, 3.0, None],
            "strata": [10, 10, 11, None, 12],
            "psu": [1, 2, 1, 2, 1],
            "mortality_event": [0, 1, 0, 1, 0],
            "followup_time": [100, 90, 80, 70, 60],
        }
    )

    summary = summarize_survey_design_variables(
        df,
        cohort="example",
        weight_col="weight",
        strata_col="strata",
        psu_col="psu",
    )

    assert summary == {
        "cohort": "example",
        "n_rows": 5,
        "weight_col": "weight",
        "strata_col": "strata",
        "psu_col": "psu",
        "has_weight": True,
        "has_strata": True,
        "has_psu": True,
        "n_weight_nonmissing": 4,
        "n_weight_positive": 3,
        "n_strata_nonmissing": 4,
        "n_psu_nonmissing": 5,
        "n_complete_design": 2,
        "n_strata": 1,
        "n_psu": 2,
        "is_full_design_feasible": True,
    }


def test_summarize_survey_design_variables_handles_missing_design_columns():
    df = pd.DataFrame({"weight": [1.0, 2.0]})

    summary = summarize_survey_design_variables(
        df,
        cohort="example",
        weight_col="weight",
        strata_col="strata",
        psu_col="psu",
    )

    assert summary["has_weight"] is True
    assert summary["has_strata"] is False
    assert summary["has_psu"] is False
    assert summary["n_complete_design"] == 0
    assert summary["is_full_design_feasible"] is False


def test_build_survey_cox_model_grid_includes_pooled_and_cohort_specific_models():
    grid = build_survey_cox_model_grid(["nhanes3", "continuous_1999_2000"])

    assert len(grid) == 12
    assert {spec["scope"] for spec in grid} == {"pooled", "cohort_specific"}
    assert sum(spec["scope"] == "pooled" for spec in grid) == 4
    assert sum(spec["scope"] == "cohort_specific" for spec in grid) == 8
    assert {spec["ari_term"] for spec in grid} == {"classifier_ari_z", "ari_z"}
    assert {spec["allostatic_term"] for spec in grid} == {
        "allostatic_load_fraction",
        "clinical_allostatic_load_fraction",
    }
    pooled = [spec for spec in grid if spec["scope"] == "pooled"]
    assert all(spec["include_cohort_fixed_effect"] for spec in pooled)
    assert {spec["adjustment_set"] for spec in pooled} == {"full_demographics"}
    cohort_specific = [spec for spec in grid if spec["scope"] == "cohort_specific"]
    assert not any(spec["include_cohort_fixed_effect"] for spec in cohort_specific)
    assert {spec["adjustment_set"] for spec in cohort_specific} == {
        "collapsed_demographics"
    }
    assert {spec["cohort"] for spec in cohort_specific} == {
        "nhanes3",
        "continuous_1999_2000",
    }


def test_build_survey_cox_model_grid_has_stable_model_ids():
    grid = build_survey_cox_model_grid(["nhanes3"])
    model_ids = [spec["model_id"] for spec in grid]

    assert model_ids == [
        "survey_pooled_empirical_allostatic_classifier_ari",
        "survey_pooled_empirical_allostatic_covariance_ari",
        "survey_pooled_clinical_allostatic_classifier_ari",
        "survey_pooled_clinical_allostatic_covariance_ari",
        "survey_nhanes3_empirical_allostatic_classifier_ari",
        "survey_nhanes3_empirical_allostatic_covariance_ari",
        "survey_nhanes3_clinical_allostatic_classifier_ari",
        "survey_nhanes3_clinical_allostatic_covariance_ari",
    ]


def test_build_sample_reconciliation_table_tracks_stage_counts_and_drops():
    df = pd.DataFrame(
        {
            "followup_time": [10.0, 20.0, 30.0, None],
            "mortality_event": [1.0, 0.0, 1.0, 0.0],
            "survey_weight": [1.0, 2.0, 0.0, 3.0],
            "survey_strata": [10, 10, 11, 12],
            "survey_psu": [1, 2, 1, None],
            "age": [40.0, 50.0, 60.0, 70.0],
            "sex": [1, 2, 1, 2],
            "ari": [0.1, None, 0.3, 0.4],
            "global_dysregulation": [1.0, 2.0, 3.0, 4.0],
        }
    )

    result = build_sample_reconciliation_table(
        df,
        cohort="example",
        design_columns={
            "weight": "survey_weight",
            "strata": "survey_strata",
            "psu": "survey_psu",
        },
        core_columns=["followup_time", "mortality_event", "age", "sex"],
        model_column_sets={
            "ari_model": [
                "followup_time",
                "mortality_event",
                "age",
                "sex",
                "global_dysregulation",
                "ari",
            ]
        },
    )

    assert result["stage"].tolist() == [
        "input_rows",
        "mortality_followup_available",
        "positive_survey_weight",
        "complete_survey_design",
        "core_covariates_complete",
        "ari_model_complete",
    ]
    assert result["n"].tolist() == [4, 3, 2, 2, 2, 1]
    assert result["n_events"].tolist() == [2, 2, 1, 1, 1, 1]
    assert result["dropped_from_previous"].tolist() == [0, 1, 1, 0, 0, 1]
