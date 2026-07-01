"""Dataset builders for reproducible analysis inputs."""

from pathlib import Path

import numpy as np
import pandas as pd

from physio_coupling.nhanes_io import (
    load_mortality_file,
    merge_by_seqn,
    read_sas_fixed_width,
    read_xpt,
    standardize_column_names,
)


CONTINUOUS_1999_2000_XPT_FILES = [
    "DEMO.XPT",
    "BPX.XPT",
    "BMX.XPT",
    "LAB18.XPT",
    "LAB13.XPT",
    "LAB25.XPT",
]

NHANES3_FIXED_WIDTH_FILES = [
    ("adult.dat", "adult.sas"),
    ("lab.dat", "lab.sas"),
    ("exam.dat", "exam.sas"),
]


CANONICAL_COLUMN_ALIASES = {
    "age": ["ridageyr"],
    "sex": ["riagendr"],
    "race_ethnicity": ["ridreth1"],
    "education": ["dmdeduc2", "dmdeduc"],
    "smoked_100_cigarettes": ["smq020"],
    "smoking_now": ["smq040"],
    "mec_exam_weight": ["wtmec2yr"],
    "bmi": ["bmxbmi"],
    "waist_circumference": ["bmxwaist"],
    "glucose": ["lbxsgl", "lbdsglsi"],
    "triglycerides": ["lbxstr", "lbdstrsi"],
    "total_cholesterol": ["lbxtc", "lbxsch", "lbdschsi"],
    "hdl_cholesterol": ["lbdhdl", "lbdhdlsi", "lbxhdd", "lbdhdd", "lbdhddsi"],
    "albumin": ["lbxsal"],
    "alt": ["lbxsatsi"],
    "ast": ["lbxsassi"],
    "ggt": ["lbxsgtsi"],
    "alkaline_phosphatase": ["lbxsapsi", "lbdsapsi"],
    "total_bilirubin": ["lbxstb", "lbdstb"],
    "creatinine": ["lbxscr", "lbdscr"],
    "blood_urea_nitrogen": ["lbxsbu"],
    "uric_acid": ["lbxsua"],
    "white_blood_cell_count": ["lbxwbcsi"],
    "neutrophils": ["lbxnepct"],
    "lymphocytes": ["lbxlypct"],
    "monocytes": ["lbxmopct"],
    "hemoglobin": ["lbxhgb"],
    "hematocrit": ["lbxhct"],
    "red_blood_cell_count": ["lbxrbcsi"],
    "platelet_count": ["lbxpltsi"],
    "mean_corpuscular_volume": ["lbxmcvsi"],
}

NHANES3_CANONICAL_COLUMN_ALIASES = {
    "age": ["hsageir"],
    "sex": ["hssex"],
    "race_ethnicity": ["dmaracer", "dmarethn"],
    "education": ["hfa8r", "hfheducr"],
    "smoked_100_cigarettes": ["har1"],
    "smoking_now": ["har3"],
    "mec_exam_weight": ["wtpfex6"],
    "bmi": ["bmpbmi"],
    "waist_circumference": ["bmpwaist"],
    "glucose": ["g1p", "sgp"],
    "hba1c": ["ghp"],
    "triglycerides": ["tgp", "trp"],
    "total_cholesterol": ["tcp", "chp"],
    "hdl_cholesterol": ["hdp"],
    "ldl_cholesterol": ["lcp"],
    "albumin": ["amp"],
    "alt": ["atpsi"],
    "ast": ["aspsi"],
    "alkaline_phosphatase": ["appsi"],
    "total_bilirubin": ["tbp"],
    "creatinine": ["cep"],
    "blood_urea_nitrogen": ["bup"],
    "uric_acid": ["uap"],
    "crp": ["crp"],
    "white_blood_cell_count": ["wcp"],
    "neutrophils": ["grpdif", "grppcnt"],
    "lymphocytes": ["lmpdif", "lmppcnt", "lyp"],
    "monocytes": ["mopdif", "moppcnt", "mop"],
    "hemoglobin": ["hgp"],
    "hematocrit": ["htp"],
    "red_blood_cell_count": ["rcp"],
    "platelet_count": ["plp"],
    "mean_corpuscular_volume": ["mcv", "mcpsi"],
}

NHANES3_PUBLIC_USE_MISSING_CODES = {888.0, 8888.0, 88888.0, 999.0, 9999.0, 99999.0}

NHANES3_SENTINEL_CLEAN_COLUMNS = [
    "bmi",
    "waist_circumference",
    "glucose",
    "hba1c",
    "triglycerides",
    "total_cholesterol",
    "hdl_cholesterol",
    "ldl_cholesterol",
    "albumin",
    "alt",
    "ast",
    "alkaline_phosphatase",
    "total_bilirubin",
    "creatinine",
    "blood_urea_nitrogen",
    "uric_acid",
    "crp",
    "white_blood_cell_count",
    "neutrophils",
    "lymphocytes",
    "monocytes",
    "hemoglobin",
    "hematocrit",
    "red_blood_cell_count",
    "platelet_count",
    "mean_corpuscular_volume",
    "systolic_blood_pressure",
    "diastolic_blood_pressure",
    "pulse_pressure",
]

NHANES3_REQUIRED_COLUMNS = sorted(
    {
        "seqn",
        "sdpstra6",
        "sdppsu6",
        "pepmnk1r",
        "pepmnk5r",
        "had1",
        "had4",
        "hae2",
        "hae3",
        "haf10",
        "hac1c",
        "hac1d",
        "hac1n",
        "hac1o",
        "hak1",
        *[
            alias
            for aliases in NHANES3_CANONICAL_COLUMN_ALIASES.values()
            for alias in aliases
        ],
    }
)


def build_continuous_1999_2000_starter_dataset(raw_dir: str | Path) -> pd.DataFrame:
    """Build a first-pass merged Continuous NHANES 1999-2000 starter dataset."""
    return build_continuous_starter_dataset(
        raw_dir,
        xpt_files=CONTINUOUS_1999_2000_XPT_FILES,
        mortality_file="NHANES_1999_2000_MORT_2019_PUBLIC.dat",
    )


def build_nhanes3_starter_dataset(raw_dir: str | Path) -> pd.DataFrame:
    """Build a first-pass merged NHANES III starter dataset."""
    root = Path(raw_dir)
    tables = [
        read_sas_fixed_width(root / data_file, root / sas_file, use_columns=NHANES3_REQUIRED_COLUMNS)
        for data_file, sas_file in NHANES3_FIXED_WIDTH_FILES
    ]
    mortality = load_mortality_file(root / "NHANES_III_MORT_2019_PUBLIC.dat")
    merged = _merge_by_seqn_dropping_duplicate_columns([*tables, mortality])
    return add_nhanes3_canonical_columns(merged)


def build_continuous_starter_dataset(
    raw_dir: str | Path,
    xpt_files: list[str],
    mortality_file: str,
) -> pd.DataFrame:
    """Build a first-pass merged Continuous NHANES dataset from manifest file names."""
    root = Path(raw_dir)
    xpt_tables = [read_xpt(root / file_name) for file_name in xpt_files]
    mortality = load_mortality_file(root / mortality_file)
    merged = merge_by_seqn([*xpt_tables, mortality])
    return add_continuous_1999_2000_canonical_columns(merged)


def add_continuous_1999_2000_canonical_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add canonical analysis columns to a standardized NHANES 1999-2000 dataframe."""
    result = df.copy()
    for canonical_name, aliases in CANONICAL_COLUMN_ALIASES.items():
        _copy_first_available(result, canonical_name, aliases)

    if "mortstat" in result.columns:
        result["mortality_event"] = result["mortstat"]
    if "permth_exm" in result.columns:
        result["followup_time"] = result["permth_exm"]

    systolic_columns = [column for column in ["bpxsy1", "bpxsy2", "bpxsy3", "bpxsy4"] if column in result]
    diastolic_columns = [column for column in ["bpxdi1", "bpxdi2", "bpxdi3", "bpxdi4"] if column in result]
    if systolic_columns:
        result["systolic_blood_pressure"] = result[systolic_columns].mean(axis=1)
    if diastolic_columns:
        result["diastolic_blood_pressure"] = result[diastolic_columns].mean(axis=1)
    if {"systolic_blood_pressure", "diastolic_blood_pressure"}.issubset(result.columns):
        result["pulse_pressure"] = result["systolic_blood_pressure"] - result["diastolic_blood_pressure"]
    if {"smoked_100_cigarettes", "smoking_now"}.issubset(result.columns):
        result["current_smoker"] = (
            (result["smoked_100_cigarettes"] == 1) & result["smoking_now"].isin([1, 2])
        ).astype(float)
    _add_baseline_disease_flags(result)

    return result


def add_nhanes3_canonical_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add canonical analysis columns to a standardized NHANES III dataframe."""
    result = df.copy()
    for canonical_name, aliases in NHANES3_CANONICAL_COLUMN_ALIASES.items():
        _copy_first_available(result, canonical_name, aliases)

    if "mortstat" in result.columns:
        result["mortality_event"] = result["mortstat"]
    if "permth_exm" in result.columns:
        result["followup_time"] = result["permth_exm"]

    if "pepmnk1r" in result.columns:
        result["systolic_blood_pressure"] = result["pepmnk1r"]
    if "pepmnk5r" in result.columns:
        result["diastolic_blood_pressure"] = result["pepmnk5r"]
    if {"systolic_blood_pressure", "diastolic_blood_pressure"}.issubset(result.columns):
        result["pulse_pressure"] = result["systolic_blood_pressure"] - result["diastolic_blood_pressure"]
    if {"smoked_100_cigarettes", "smoking_now"}.issubset(result.columns):
        result["current_smoker"] = (
            (result["smoked_100_cigarettes"] == 1) & (result["smoking_now"] == 1)
        ).astype(float)

    _add_nhanes3_baseline_disease_flags(result)
    _replace_nhanes3_public_use_missing_codes(result)
    return result


def _copy_first_available(df: pd.DataFrame, target_column: str, source_columns: list[str]) -> None:
    if target_column in df.columns:
        return
    for source_column in source_columns:
        if source_column in df.columns:
            df[target_column] = df[source_column]
            return


def _replace_nhanes3_public_use_missing_codes(df: pd.DataFrame) -> None:
    for column in NHANES3_SENTINEL_CLEAN_COLUMNS:
        if column not in df.columns:
            continue
        values = pd.to_numeric(df[column], errors="coerce")
        df[column] = values.mask(values.isin(NHANES3_PUBLIC_USE_MISSING_CODES), np.nan)


def _merge_by_seqn_dropping_duplicate_columns(dataframes: list[pd.DataFrame]) -> pd.DataFrame:
    standardized = [standardize_column_names(dataframe) for dataframe in dataframes]
    seen_columns: set[str] = set()
    pruned = []
    for dataframe in standardized:
        keep_columns = ["seqn"]
        for column in dataframe.columns:
            if column == "seqn":
                continue
            if column not in seen_columns:
                keep_columns.append(column)
                seen_columns.add(column)
        pruned.append(dataframe.loc[:, keep_columns])
    return merge_by_seqn(pruned)


def _add_baseline_disease_flags(df: pd.DataFrame) -> None:
    if "diq010" in df.columns:
        df["diabetes_flag"] = (df["diq010"] == 1).astype(float)
    if "bpq020" in df.columns:
        df["hypertension_flag"] = (df["bpq020"] == 1).astype(float)

    cardiovascular_columns = [
        column
        for column in ["mcq160b", "mcq160c", "mcq160d", "mcq160e", "mcq160f"]
        if column in df.columns
    ]
    if cardiovascular_columns:
        df["cardiovascular_disease_flag"] = df[cardiovascular_columns].eq(1).any(axis=1).astype(float)
    if "mcq220" in df.columns:
        df["cancer_flag"] = (df["mcq220"] == 1).astype(float)

    kidney_columns = [column for column in ["kiq020", "kiq022"] if column in df.columns]
    if kidney_columns:
        df["kidney_disease_flag"] = df[kidney_columns].eq(1).any(axis=1).astype(float)

    disease_columns = [
        column
        for column in [
            "diabetes_flag",
            "hypertension_flag",
            "cardiovascular_disease_flag",
            "cancer_flag",
            "kidney_disease_flag",
        ]
        if column in df.columns
    ]
    if disease_columns:
        df["major_chronic_disease"] = df[disease_columns].eq(1).any(axis=1).astype(float)


def _add_nhanes3_baseline_disease_flags(df: pd.DataFrame) -> None:
    diabetes_columns = [column for column in ["had1", "had4"] if column in df.columns]
    if diabetes_columns:
        df["diabetes_flag"] = df[diabetes_columns].eq(1).any(axis=1).astype(float)

    hypertension_columns = [column for column in ["hae2", "hae3"] if column in df.columns]
    if hypertension_columns:
        df["hypertension_flag"] = df[hypertension_columns].eq(1).any(axis=1).astype(float)

    cardiovascular_columns = [
        column for column in ["haf10", "hac1c", "hac1d"] if column in df.columns
    ]
    if cardiovascular_columns:
        df["cardiovascular_disease_flag"] = df[cardiovascular_columns].eq(1).any(axis=1).astype(float)

    cancer_columns = [column for column in ["hac1n", "hac1o"] if column in df.columns]
    if cancer_columns:
        df["cancer_flag"] = df[cancer_columns].eq(1).any(axis=1).astype(float)

    if "hak1" in df.columns:
        df["kidney_disease_flag"] = (df["hak1"] == 1).astype(float)

    disease_columns = [
        column
        for column in [
            "diabetes_flag",
            "hypertension_flag",
            "cardiovascular_disease_flag",
            "cancer_flag",
            "kidney_disease_flag",
        ]
        if column in df.columns
    ]
    if disease_columns:
        df["major_chronic_disease"] = df[disease_columns].eq(1).any(axis=1).astype(float)
