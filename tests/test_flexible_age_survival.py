import numpy as np
import pandas as pd

from physio_coupling.survival import (
    add_flexible_age_covariates,
    build_revision_flexible_age_model_specs,
)


def test_add_flexible_age_covariates_creates_stable_columns_with_missing_age():
    df = pd.DataFrame(
        {
            "age": [20.0, 35.0, np.nan, 55.0, 70.0],
            "ari_z": [0.1, 0.2, 0.3, 0.4, 0.5],
        }
    )

    result, age_columns, basis = add_flexible_age_covariates(
        df,
        age_column="age",
        basis="polynomial",
        degree=3,
    )

    assert basis == "polynomial"
    assert age_columns == ["flex_age_1", "flex_age_2", "flex_age_3"]
    assert set(age_columns).issubset(result.columns)
    assert result.loc[2, age_columns].isna().all()
    assert result.loc[[0, 1, 3, 4], age_columns].notna().all().all()
    assert result[age_columns].notna().any(axis=0).all()


def test_build_revision_flexible_age_model_specs_replaces_linear_age():
    specs = build_revision_flexible_age_model_specs(
        base_covariates=["age", "sex_female", "current_smoker", "cycle_2001_2002"],
        flexible_age_columns=["flex_age_1", "flex_age_2"],
        ari_columns=["ari_z", "classifier_ari_z"],
    )

    assert specs["linear_age_allostatic_global_ari_z"] == [
        "age",
        "sex_female",
        "current_smoker",
        "cycle_2001_2002",
        "allostatic_load_fraction",
        "global_dysregulation",
        "ari_z",
    ]
    assert specs["flexible_age_allostatic_global_ari_z"] == [
        "flex_age_1",
        "flex_age_2",
        "sex_female",
        "current_smoker",
        "cycle_2001_2002",
        "allostatic_load_fraction",
        "global_dysregulation",
        "ari_z",
    ]
    assert specs["flexible_age_allostatic_global_ari_z_age_residual"] == [
        "flex_age_1",
        "flex_age_2",
        "sex_female",
        "current_smoker",
        "cycle_2001_2002",
        "allostatic_load_fraction",
        "global_dysregulation",
        "ari_z_age_residual",
    ]
