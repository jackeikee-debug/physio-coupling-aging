import numpy as np
import pandas as pd

from physio_coupling.revision_diagnostics import (
    compute_pairwise_correlations,
    residualize_scores_on_age,
    system_dysregulation_columns,
)


def test_compute_pairwise_correlations_uses_pairwise_complete_rows():
    df = pd.DataFrame(
        {
            "cohort": ["a", "a", "a", "a"],
            "ari_z": [1.0, 2.0, 3.0, np.nan],
            "age": [20.0, 30.0, 40.0, 50.0],
            "global_dysregulation": [3.0, 2.0, 1.0, 0.0],
        }
    )

    result = compute_pairwise_correlations(
        df,
        score_columns=["ari_z"],
        comparator_columns=["age", "global_dysregulation"],
        cohort="example",
    )

    pearson_age = result.loc[
        (result["score"] == "ari_z")
        & (result["comparator"] == "age")
        & (result["method"] == "pearson")
    ].iloc[0]
    spearman_global = result.loc[
        (result["score"] == "ari_z")
        & (result["comparator"] == "global_dysregulation")
        & (result["method"] == "spearman")
    ].iloc[0]
    assert pearson_age["n"] == 3
    assert pearson_age["correlation"] == 1.0
    assert spearman_global["n"] == 3
    assert spearman_global["correlation"] == -1.0


def test_residualize_scores_on_age_removes_polynomial_age_signal():
    age = np.linspace(20.0, 80.0, 40)
    df = pd.DataFrame(
        {
            "age": age,
            "ari_z": 0.03 * age + 0.002 * age**2 + np.sin(age / 7.0),
            "classifier_ari_z": -1.5 + 0.04 * age + np.cos(age / 9.0),
        }
    )

    residuals, summary = residualize_scores_on_age(
        df,
        score_columns=["ari_z", "classifier_ari_z"],
        age_column="age",
        basis="polynomial",
        degree=2,
    )

    assert list(residuals.columns) == ["ari_z_age_residual", "classifier_ari_z_age_residual"]
    assert set(summary["score"]) == {"ari_z", "classifier_ari_z"}
    assert summary["basis"].eq("polynomial").all()
    assert summary["n"].eq(40).all()
    for residual_column in residuals.columns:
        assert abs(np.corrcoef(residuals[residual_column], age)[0, 1]) < 1e-10
        assert abs(np.nanmean(residuals[residual_column])) < 1e-10


def test_system_dysregulation_columns_excludes_global_summary():
    columns = [
        "age",
        "metabolic_dysregulation",
        "global_dysregulation",
        "liver_dysregulation",
        "classifier_ari_z",
    ]

    assert system_dysregulation_columns(columns) == [
        "liver_dysregulation",
        "metabolic_dysregulation",
    ]
