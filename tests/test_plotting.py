from pathlib import Path

import pandas as pd

from physio_coupling.plotting import (
    plot_survey_ari_forest,
    prepare_survey_ari_forest_data,
    prepare_study_flow_rows,
)


def test_prepare_survey_ari_forest_data_filters_and_labels_ari_rows() -> None:
    summary = pd.DataFrame(
        {
            "model": [
                "survey_empirical_allostatic_global_classifier_ari",
                "survey_empirical_allostatic_global_classifier_ari",
                "survey_clinical_allostatic_global_ari",
            ],
            "covariate": [
                "global_dysregulation",
                "classifier_ari_z",
                "ari_z",
            ],
            "hazard_ratio": [1.4, 1.1, 1.02],
            "ci_lower": [1.2, 1.01, 0.98],
            "ci_upper": [1.6, 1.2, 1.05],
            "p": [0.001, 0.02, 0.3],
        }
    )

    prepared = prepare_survey_ari_forest_data(summary)

    assert prepared["covariate"].tolist() == ["classifier_ari_z", "ari_z"]
    assert prepared["ari_variant"].tolist() == ["Classifier ARI", "Covariance ARI"]
    assert prepared["allostatic_variant"].tolist() == ["Empirical AL", "Clinical AL"]
    assert prepared["label"].tolist() == [
        "Empirical AL - Classifier ARI",
        "Clinical AL - Covariance ARI",
    ]


def test_plot_survey_ari_forest_saves_png(tmp_path: Path) -> None:
    prepared = pd.DataFrame(
        {
            "label": ["Empirical AL - Classifier ARI", "Clinical AL - Covariance ARI"],
            "hazard_ratio": [1.12, 1.01],
            "ci_lower": [1.05, 0.98],
            "ci_upper": [1.20, 1.04],
            "p": [0.001, 0.2],
        }
    )

    output = plot_survey_ari_forest(prepared, tmp_path / "forest.png")

    assert output.exists()
    assert output.stat().st_size > 0


def test_prepare_study_flow_rows_uses_reconciled_sequential_counts() -> None:
    reconciliation = pd.DataFrame(
        {
            "stage": [
                "input_adult_rows",
                "mortality_followup_available",
                "final_global_survey_complete_case",
            ],
            "n": [39136, 35529, 32927],
            "events": [14291, 12176, 11127],
        }
    )

    flow = prepare_study_flow_rows(reconciliation)

    assert flow["label"].tolist() == [
        "Adult cohort table",
        "Mortality linkage",
        "Complete survey Cox",
    ]
    assert flow["count"].tolist() == [39136, 35529, 32927]
    assert flow["events"].tolist() == [14291, 12176, 11127]
    assert flow["count"].is_monotonic_decreasing
