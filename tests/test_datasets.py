import numpy as np
import pandas as pd

from physio_coupling.datasets import (
    NHANES3_REQUIRED_COLUMNS,
    add_continuous_1999_2000_canonical_columns,
    add_nhanes3_canonical_columns,
)


def test_add_continuous_1999_2000_canonical_columns_derives_core_fields():
    df = pd.DataFrame(
        {
            "seqn": [1, 2],
            "ridageyr": [20, 70],
            "riagendr": [1, 2],
            "mortstat": [0, 1],
            "permth_exm": [240, 120],
            "lbxscr": [1.0, 1.2],
            "lbxsgl": [90, 100],
            "bpxsy1": [120, np.nan],
            "bpxsy2": [130, 150],
            "bpxdi1": [70, 80],
            "bpxdi2": [80, 90],
        }
    )

    result = add_continuous_1999_2000_canonical_columns(df)

    assert result["age"].tolist() == [20, 70]
    assert result["mortality_event"].tolist() == [0, 1]
    assert result["followup_time"].tolist() == [240, 120]
    assert result["creatinine"].tolist() == [1.0, 1.2]
    assert result["glucose"].tolist() == [90, 100]
    assert result["systolic_blood_pressure"].tolist() == [125, 150]
    assert result["diastolic_blood_pressure"].tolist() == [75, 85]
    assert result["pulse_pressure"].tolist() == [50, 65]


def test_add_continuous_canonical_columns_derives_current_smoker_flag():
    df = pd.DataFrame(
        {
            "seqn": [1, 2, 3, 4],
            "smq020": [1, 1, 2, 1],
            "smq040": [1, 3, np.nan, 2],
            "wtmec2yr": [100.0, 200.0, 300.0, 400.0],
        }
    )

    result = add_continuous_1999_2000_canonical_columns(df)

    assert result["smoked_100_cigarettes"].tolist() == [1, 1, 2, 1]
    assert result["smoking_now"].dropna().tolist() == [1, 3, 2]
    assert pd.isna(result.loc[2, "smoking_now"])
    assert result["current_smoker"].tolist() == [1.0, 0.0, 0.0, 1.0]
    assert result["mec_exam_weight"].tolist() == [100.0, 200.0, 300.0, 400.0]


def test_add_continuous_canonical_columns_derives_baseline_disease_flags():
    df = pd.DataFrame(
        {
            "seqn": [1, 2, 3],
            "diq010": [1, 2, 2],
            "bpq020": [2, 1, 2],
            "mcq160e": [2, 2, 1],
            "mcq160f": [2, 2, 2],
            "mcq220": [2, 2, 2],
            "kiq020": [2, 2, 1],
        }
    )

    result = add_continuous_1999_2000_canonical_columns(df)

    assert result["diabetes_flag"].tolist() == [1.0, 0.0, 0.0]
    assert result["hypertension_flag"].tolist() == [0.0, 1.0, 0.0]
    assert result["cardiovascular_disease_flag"].tolist() == [0.0, 0.0, 1.0]
    assert result["cancer_flag"].tolist() == [0.0, 0.0, 0.0]
    assert result["kidney_disease_flag"].tolist() == [0.0, 0.0, 1.0]
    assert result["major_chronic_disease"].tolist() == [1.0, 1.0, 1.0]


def test_add_nhanes3_canonical_columns_derives_core_fields():
    df = pd.DataFrame(
        {
            "seqn": [1, 2],
            "hsageir": [38, 71],
            "hssex": [1, 2],
            "dmaracer": [1, 2],
            "hfa8r": [12, 16],
            "har1": [1, 2],
            "har3": [1, np.nan],
            "wtpfex6": [1000.0, 2000.0],
            "mortstat": [0, 1],
            "permth_exm": [240, 120],
            "pepmnk1r": [120, 150],
            "pepmnk5r": [70, 85],
            "bmpbmi": [24.5, 31.2],
            "bmpwaist": [80.0, 105.0],
            "g1p": [90, 110],
            "tgp": [150, 250],
            "tcp": [180, 220],
            "hdp": [50, 42],
            "had1": [2, 1],
            "hae2": [2, 1],
            "haf10": [2, 1],
            "hac1n": [2, 2],
            "hac1o": [2, 2],
        }
    )

    result = add_nhanes3_canonical_columns(df)

    assert result["age"].tolist() == [38, 71]
    assert result["sex"].tolist() == [1, 2]
    assert result["race_ethnicity"].tolist() == [1, 2]
    assert result["education"].tolist() == [12, 16]
    assert result["current_smoker"].tolist() == [1.0, 0.0]
    assert result["mec_exam_weight"].tolist() == [1000.0, 2000.0]
    assert result["mortality_event"].tolist() == [0, 1]
    assert result["followup_time"].tolist() == [240, 120]
    assert result["systolic_blood_pressure"].tolist() == [120, 150]
    assert result["diastolic_blood_pressure"].tolist() == [70, 85]
    assert result["pulse_pressure"].tolist() == [50, 65]
    assert result["bmi"].tolist() == [24.5, 31.2]
    assert result["waist_circumference"].tolist() == [80.0, 105.0]
    assert result["glucose"].tolist() == [90, 110]
    assert result["triglycerides"].tolist() == [150, 250]
    assert result["total_cholesterol"].tolist() == [180, 220]
    assert result["hdl_cholesterol"].tolist() == [50, 42]
    assert result["diabetes_flag"].tolist() == [0.0, 1.0]
    assert result["hypertension_flag"].tolist() == [0.0, 1.0]
    assert result["cardiovascular_disease_flag"].tolist() == [0.0, 1.0]
    assert result["major_chronic_disease"].tolist() == [0.0, 1.0]


def test_add_nhanes3_canonical_columns_uses_serum_uric_acid_not_urinary_creatinine():
    df = pd.DataFrame(
        {
            "seqn": [1, 2],
            "uap": [5.2, 7.1],
            "urp": [120.0, 240.0],
        }
    )

    result = add_nhanes3_canonical_columns(df)

    assert result["uric_acid"].tolist() == [5.2, 7.1]


def test_nhanes3_required_columns_include_serum_uric_acid_source():
    assert "uap" in NHANES3_REQUIRED_COLUMNS


def test_add_nhanes3_canonical_columns_replaces_public_use_sentinel_codes():
    df = pd.DataFrame(
        {
            "seqn": [1, 2, 3],
            "amp": [4.2, 888.0, 3.8],
            "uap": [5.2, 8888.0, 7.1],
            "wcp": [7.0, 88888.0, 12.0],
            "tcp": [180.0, 888.0, 910.0],
        }
    )

    result = add_nhanes3_canonical_columns(df)

    assert result["albumin"].tolist()[0::2] == [4.2, 3.8]
    assert pd.isna(result.loc[1, "albumin"])
    assert pd.isna(result.loc[1, "uric_acid"])
    assert pd.isna(result.loc[1, "white_blood_cell_count"])
    assert pd.isna(result.loc[1, "total_cholesterol"])
    assert result.loc[2, "total_cholesterol"] == 910.0
