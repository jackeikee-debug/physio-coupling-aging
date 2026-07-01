"""Allostatic load scoring helpers."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from physio_coupling.utils import load_yaml
from physio_coupling.utils import ensure_columns


@dataclass(frozen=True)
class AllostaticLoadSpec:
    """Specification for one biomarker in an allostatic load score."""

    column: str
    direction: str


DEFAULT_ALLOSTATIC_LOAD_SPECS = [
    AllostaticLoadSpec("systolic_blood_pressure", "higher_worse"),
    AllostaticLoadSpec("diastolic_blood_pressure", "higher_worse"),
    AllostaticLoadSpec("pulse_pressure", "higher_worse"),
    AllostaticLoadSpec("bmi", "higher_worse"),
    AllostaticLoadSpec("waist_circumference", "higher_worse"),
    AllostaticLoadSpec("glucose", "higher_worse"),
    AllostaticLoadSpec("triglycerides", "higher_worse"),
    AllostaticLoadSpec("total_cholesterol", "higher_worse"),
    AllostaticLoadSpec("hdl_cholesterol", "lower_worse"),
    AllostaticLoadSpec("albumin", "lower_worse"),
    AllostaticLoadSpec("creatinine", "higher_worse"),
    AllostaticLoadSpec("blood_urea_nitrogen", "higher_worse"),
    AllostaticLoadSpec("uric_acid", "higher_worse"),
    AllostaticLoadSpec("white_blood_cell_count", "higher_worse"),
]


def available_allostatic_load_specs(
    columns: pd.Index | list[str],
    specs: list[AllostaticLoadSpec] | None = None,
) -> list[AllostaticLoadSpec]:
    """Return allostatic load specs whose source columns are present."""
    specs = DEFAULT_ALLOSTATIC_LOAD_SPECS if specs is None else specs
    available = set(columns)
    return [spec for spec in specs if spec.column in available]


def compute_risk_thresholds(
    df: pd.DataFrame,
    specs: list[AllostaticLoadSpec],
    quantile: float = 0.75,
) -> dict[str, float]:
    """Estimate direction-specific high-risk quantile thresholds."""
    if not 0 < quantile < 1:
        raise ValueError("quantile must be between 0 and 1")
    ensure_columns(df.columns, [spec.column for spec in specs])

    thresholds = {}
    for spec in specs:
        _validate_direction(spec.direction)
        values = pd.to_numeric(df[spec.column], errors="coerce")
        if spec.direction == "higher_worse":
            threshold_quantile = quantile
        else:
            threshold_quantile = 1 - quantile
        threshold = values.quantile(threshold_quantile)
        if pd.isna(threshold):
            raise ValueError(f"Cannot compute allostatic load threshold for {spec.column}")
        thresholds[spec.column] = float(threshold)
    return thresholds


def compute_allostatic_load(
    df: pd.DataFrame,
    specs: list[AllostaticLoadSpec],
    thresholds: dict[str, float] | None = None,
    quantile: float = 0.75,
) -> pd.DataFrame:
    """Compute allostatic load count and fraction scores."""
    ensure_columns(df.columns, [spec.column for spec in specs])
    thresholds = compute_risk_thresholds(df, specs, quantile=quantile) if thresholds is None else thresholds

    risk_columns = []
    for spec in specs:
        _validate_direction(spec.direction)
        if spec.column not in thresholds:
            raise ValueError(f"Missing allostatic load threshold for {spec.column}")
        values = pd.to_numeric(df[spec.column], errors="coerce")
        if spec.direction == "higher_worse":
            risk = values.gt(thresholds[spec.column])
        else:
            risk = values.lt(thresholds[spec.column])
        risk = risk.astype(float).where(values.notna(), np.nan)
        risk_columns.append(risk.rename(f"{spec.column}_allostatic_risk"))

    risk_df = pd.concat(risk_columns, axis=1)
    result = df.copy()
    result["allostatic_load"] = risk_df.sum(axis=1, skipna=True)
    result["allostatic_load_available"] = risk_df.notna().sum(axis=1)
    result["allostatic_load_fraction"] = (
        result["allostatic_load"] / result["allostatic_load_available"].replace(0, np.nan)
    )
    return result


def load_clinical_allostatic_load_components(
    path: str | Path = "config/allostatic_load_thresholds.yml",
) -> list[dict[str, Any]]:
    """Load configured clinical allostatic-load component definitions."""
    config = load_yaml(path)
    components = config.get("components", [])
    if not isinstance(components, list) or not components:
        raise ValueError("Clinical allostatic-load config must define a nonempty components list")
    return components


def compute_configured_allostatic_load(
    df: pd.DataFrame,
    components: list[dict[str, Any]],
    output_prefix: str = "clinical_allostatic_load",
    sex_column: str = "sex",
) -> pd.DataFrame:
    """Compute an allostatic-load score from YAML-style clinical component rules."""
    risk_columns = []
    result = df.copy()
    for component in components:
        name = component["name"]
        combine = component.get("combine", "any")
        if combine != "any":
            raise ValueError(f"Unsupported clinical allostatic-load combine mode: {combine}")
        rules = component.get("rules", [])
        if not rules:
            raise ValueError(f"Clinical allostatic-load component {name} has no rules")
        rule_risks = [_compute_rule_risk(result, rule, sex_column=sex_column) for rule in rules]
        risk_df = pd.concat(rule_risks, axis=1)
        available = risk_df.notna().any(axis=1)
        component_risk = risk_df.eq(1).any(axis=1).astype(float).where(available, np.nan)
        risk_column = f"{output_prefix}_{name}_risk"
        result[risk_column] = component_risk
        risk_columns.append(result[risk_column])

    all_risks = pd.concat(risk_columns, axis=1)
    result[output_prefix] = all_risks.sum(axis=1, skipna=True)
    result[f"{output_prefix}_available"] = all_risks.notna().sum(axis=1)
    result[f"{output_prefix}_fraction"] = (
        result[output_prefix] / result[f"{output_prefix}_available"].replace(0, np.nan)
    )
    return result


def sanitize_configured_allostatic_load_inputs(
    df: pd.DataFrame,
    components: list[dict[str, Any]],
) -> pd.DataFrame:
    """Set out-of-range configured allostatic-load inputs to missing."""
    result = df.copy()
    for component in components:
        for rule in component.get("rules", []):
            column = rule["column"]
            ensure_columns(result.columns, [column])
            if "valid_min" not in rule and "valid_max" not in rule:
                continue
            values = pd.to_numeric(result[column], errors="coerce")
            valid = values.notna()
            if "valid_min" in rule:
                valid &= values.ge(float(rule["valid_min"]))
            if "valid_max" in rule:
                valid &= values.le(float(rule["valid_max"]))
            result[column] = values.where(valid, np.nan)
    return result


def _validate_direction(direction: str) -> None:
    if direction not in {"higher_worse", "lower_worse"}:
        raise ValueError(f"Unsupported allostatic load direction: {direction}")


def _compute_rule_risk(df: pd.DataFrame, rule: dict[str, Any], sex_column: str) -> pd.Series:
    column = rule["column"]
    direction = rule["direction"]
    _validate_direction(direction)
    ensure_columns(df.columns, [column])
    values = pd.to_numeric(df[column], errors="coerce")
    threshold = _threshold_series(df, rule, sex_column=sex_column)
    if direction == "higher_worse":
        risk = values.ge(threshold)
    else:
        risk = values.lt(threshold)
    return risk.astype(float).where(values.notna() & threshold.notna(), np.nan)


def _threshold_series(df: pd.DataFrame, rule: dict[str, Any], sex_column: str) -> pd.Series:
    if "threshold" in rule:
        return pd.Series(float(rule["threshold"]), index=df.index)
    if "threshold_by_sex" in rule:
        ensure_columns(df.columns, [sex_column])
        thresholds = {float(key): float(value) for key, value in rule["threshold_by_sex"].items()}
        sex_values = pd.to_numeric(df[sex_column], errors="coerce")
        return sex_values.map(thresholds)
    raise ValueError(f"Clinical allostatic-load rule for {rule['column']} must define a threshold")
