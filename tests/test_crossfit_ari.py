import numpy as np
import pandas as pd

from physio_coupling.rewiring import leave_one_group_out_classifier_ari


def test_leave_one_group_out_classifier_ari_excludes_held_out_group_from_training():
    system_scores = pd.DataFrame(
        {
            "metabolic": [-3, -2, 2, 3, -2.5, -1.5, 1.5, 2.5, -2.2, -1.2, 1.2, 2.2],
            "immune": [-3, -2, 2, 3, -2.5, -1.5, 1.5, 2.5, -2.2, -1.2, 1.2, 2.2],
        }
    )
    labels = pd.Series(
        [
            "20-39",
            "20-39",
            "70+",
            "70+",
            "20-39",
            "20-39",
            "70+",
            "70+",
            "20-39",
            "20-39",
            "70+",
            "70+",
        ]
    )
    groups = pd.Series(["a"] * 4 + ["b"] * 4 + ["c"] * 4)

    probabilities, diagnostics = leave_one_group_out_classifier_ari(
        system_scores,
        labels,
        groups,
        old_label="70+",
    )

    assert probabilities.notna().all()
    assert probabilities.between(0, 1).all()
    assert set(diagnostics["held_out_group"]) == {"a", "b", "c"}
    for _, row in diagnostics.iterrows():
        training_groups = set(str(row["training_groups"]).split("; "))
        assert row["held_out_group"] not in training_groups
        assert row["n_predicted"] == 4
        assert row["n_train"] == 8
        assert row["old_label_present"]


def test_leave_one_group_out_classifier_ari_keeps_incomplete_rows_missing():
    system_scores = pd.DataFrame(
        {
            "metabolic": [-3, -2, 2, 3, np.nan, -1.5, 1.5, 2.5, -2.2, -1.2, 1.2, 2.2],
            "immune": [-3, -2, 2, 3, -2.5, -1.5, 1.5, 2.5, -2.2, -1.2, 1.2, 2.2],
        }
    )
    labels = pd.Series(["20-39", "20-39", "70+", "70+"] * 3)
    groups = pd.Series(["a"] * 4 + ["b"] * 4 + ["c"] * 4)

    probabilities, diagnostics = leave_one_group_out_classifier_ari(
        system_scores,
        labels,
        groups,
        old_label="70+",
    )

    assert pd.isna(probabilities.iloc[4])
    assert probabilities.drop(index=4).notna().all()
    assert diagnostics.loc[diagnostics["held_out_group"] == "b", "n_predicted"].iloc[0] == 3
