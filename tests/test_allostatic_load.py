import numpy as np
import pandas as pd
import pytest

from physio_coupling.allostatic_load import (
    AllostaticLoadSpec,
    compute_configured_allostatic_load,
    compute_allostatic_load,
    compute_risk_thresholds,
    load_clinical_allostatic_load_components,
    sanitize_configured_allostatic_load_inputs,
)


def test_compute_risk_thresholds_uses_direction_specific_quantiles():
    df = pd.DataFrame(
        {
            "sbp": [100, 110, 120, 130, 140],
            "hdl": [40, 50, 60, 70, 80],
        }
    )
    specs = [
        AllostaticLoadSpec("sbp", "higher_worse"),
        AllostaticLoadSpec("hdl", "lower_worse"),
    ]

    thresholds = compute_risk_thresholds(df, specs, quantile=0.8)

    assert thresholds["sbp"] == pytest.approx(132)
    assert thresholds["hdl"] == pytest.approx(48)


def test_compute_allostatic_load_counts_high_and_low_risk_biomarkers():
    df = pd.DataFrame(
        {
            "sbp": [100, 135, 150],
            "hdl": [55, 45, 35],
            "glucose": [80, 90, 130],
        }
    )
    specs = [
        AllostaticLoadSpec("sbp", "higher_worse"),
        AllostaticLoadSpec("hdl", "lower_worse"),
        AllostaticLoadSpec("glucose", "higher_worse"),
    ]
    thresholds = {"sbp": 130, "hdl": 50, "glucose": 100}

    result = compute_allostatic_load(df, specs, thresholds=thresholds)

    assert result["allostatic_load"].tolist() == [0, 2, 3]
    assert result["allostatic_load_available"].tolist() == [3, 3, 3]
    assert result["allostatic_load_fraction"].tolist() == [0, pytest.approx(2 / 3), 1]


def test_compute_allostatic_load_keeps_missing_values_out_of_denominator():
    df = pd.DataFrame(
        {
            "sbp": [150, np.nan],
            "hdl": [np.nan, 35],
        }
    )
    specs = [
        AllostaticLoadSpec("sbp", "higher_worse"),
        AllostaticLoadSpec("hdl", "lower_worse"),
    ]
    thresholds = {"sbp": 130, "hdl": 50}

    result = compute_allostatic_load(df, specs, thresholds=thresholds)

    assert result["allostatic_load"].tolist() == [1, 1]
    assert result["allostatic_load_available"].tolist() == [1, 1]
    assert result["allostatic_load_fraction"].tolist() == [1, 1]


def test_compute_allostatic_load_requires_supported_direction():
    df = pd.DataFrame({"sbp": [120]})
    specs = [AllostaticLoadSpec("sbp", "sideways")]

    with pytest.raises(ValueError, match="Unsupported allostatic load direction"):
        compute_risk_thresholds(df, specs)


def test_load_clinical_allostatic_load_components_reads_yaml_config(tmp_path):
    config_path = tmp_path / "allostatic_load_thresholds.yml"
    config_path.write_text(
        """
        components:
          - name: triglycerides
            combine: any
            rules:
              - column: triglycerides
                direction: higher_worse
                threshold: 150
        """,
        encoding="utf-8",
    )

    components = load_clinical_allostatic_load_components(config_path)

    assert components == [
        {
            "name": "triglycerides",
            "combine": "any",
            "rules": [
                {
                    "column": "triglycerides",
                    "direction": "higher_worse",
                    "threshold": 150,
                }
            ],
        }
    ]


def test_compute_configured_allostatic_load_supports_sex_specific_and_compound_rules():
    df = pd.DataFrame(
        {
            "sex": [1, 2, 1, 2],
            "waist_circumference": [103.0, 89.0, 90.0, np.nan],
            "hdl_cholesterol": [39.0, 49.0, 55.0, 60.0],
            "systolic_blood_pressure": [120.0, 131.0, np.nan, np.nan],
            "diastolic_blood_pressure": [84.0, 80.0, 86.0, np.nan],
            "glucose": [99.0, 100.0, 110.0, 90.0],
        }
    )
    components = [
        {
            "name": "waist_circumference",
            "combine": "any",
            "rules": [
                {
                    "column": "waist_circumference",
                    "direction": "higher_worse",
                    "threshold_by_sex": {"1": 102, "2": 88},
                }
            ],
        },
        {
            "name": "hdl_cholesterol",
            "combine": "any",
            "rules": [
                {
                    "column": "hdl_cholesterol",
                    "direction": "lower_worse",
                    "threshold_by_sex": {"1": 40, "2": 50},
                }
            ],
        },
        {
            "name": "blood_pressure",
            "combine": "any",
            "rules": [
                {
                    "column": "systolic_blood_pressure",
                    "direction": "higher_worse",
                    "threshold": 130,
                },
                {
                    "column": "diastolic_blood_pressure",
                    "direction": "higher_worse",
                    "threshold": 85,
                },
            ],
        },
        {
            "name": "glucose",
            "combine": "any",
            "rules": [
                {
                    "column": "glucose",
                    "direction": "higher_worse",
                    "threshold": 100,
                }
            ],
        },
    ]

    result = compute_configured_allostatic_load(
        df,
        components,
        output_prefix="clinical_allostatic_load",
    )

    assert result["clinical_allostatic_load"].tolist() == [2, 4, 2, 0]
    assert result["clinical_allostatic_load_available"].tolist() == [4, 4, 4, 2]
    assert result["clinical_allostatic_load_fraction"].tolist() == [
        0.5,
        1.0,
        0.5,
        0.0,
    ]
    blood_pressure_risk = result["clinical_allostatic_load_blood_pressure_risk"]
    assert blood_pressure_risk.iloc[:3].tolist() == [0.0, 1.0, 1.0]
    assert pd.isna(blood_pressure_risk.iloc[3])


def test_sanitize_configured_allostatic_load_inputs_uses_rule_valid_ranges():
    df = pd.DataFrame(
        {
            "albumin": [4.2, 888.0, 3.2],
            "white_blood_cell_count": [7.0, 88888.0, 12.5],
            "age": [30, 40, 50],
        }
    )
    components = [
        {
            "name": "albumin",
            "rules": [
                {
                    "column": "albumin",
                    "direction": "lower_worse",
                    "threshold": 3.5,
                    "valid_min": 0,
                    "valid_max": 10,
                }
            ],
        },
        {
            "name": "white_blood_cell_count",
            "rules": [
                {
                    "column": "white_blood_cell_count",
                    "direction": "higher_worse",
                    "threshold": 11,
                    "valid_min": 0,
                    "valid_max": 100,
                }
            ],
        },
    ]

    cleaned = sanitize_configured_allostatic_load_inputs(df, components)

    assert cleaned["albumin"].tolist()[:1] == [4.2]
    assert pd.isna(cleaned.loc[1, "albumin"])
    assert pd.isna(cleaned.loc[1, "white_blood_cell_count"])
    assert cleaned["age"].tolist() == [30, 40, 50]
