"""Survey design feasibility helpers."""

from pathlib import Path
from typing import Any

import pandas as pd

from physio_coupling.utils import load_yaml


def load_survey_design_config(path: str | Path = "config/survey_design.yml") -> dict[str, Any]:
    """Load survey-design column mappings."""
    config = load_yaml(path)
    if "datasets" not in config or not isinstance(config["datasets"], dict):
        raise ValueError("Survey design config must define a datasets mapping")
    return config


def summarize_survey_design_variables(
    df: pd.DataFrame,
    cohort: str,
    weight_col: str,
    strata_col: str,
    psu_col: str,
) -> dict[str, Any]:
    """Summarize whether a dataframe supports full weight/strata/PSU analysis."""
    has_weight = weight_col in df.columns
    has_strata = strata_col in df.columns
    has_psu = psu_col in df.columns

    weight = pd.to_numeric(df[weight_col], errors="coerce") if has_weight else pd.Series(index=df.index, dtype=float)
    strata = df[strata_col] if has_strata else pd.Series(index=df.index, dtype=float)
    psu = df[psu_col] if has_psu else pd.Series(index=df.index, dtype=float)

    complete_design = weight.gt(0) & strata.notna() & psu.notna()
    n_complete_design = int(complete_design.sum()) if has_weight and has_strata and has_psu else 0
    feasible = bool(n_complete_design > 0 and strata.loc[complete_design].nunique() > 0 and psu.loc[complete_design].nunique() > 0)

    return {
        "cohort": cohort,
        "n_rows": int(len(df)),
        "weight_col": weight_col,
        "strata_col": strata_col,
        "psu_col": psu_col,
        "has_weight": bool(has_weight),
        "has_strata": bool(has_strata),
        "has_psu": bool(has_psu),
        "n_weight_nonmissing": int(weight.notna().sum()) if has_weight else 0,
        "n_weight_positive": int(weight.gt(0).sum()) if has_weight else 0,
        "n_strata_nonmissing": int(strata.notna().sum()) if has_strata else 0,
        "n_psu_nonmissing": int(psu.notna().sum()) if has_psu else 0,
        "n_complete_design": n_complete_design,
        "n_strata": int(strata.loc[complete_design].nunique()) if n_complete_design else 0,
        "n_psu": int(psu.loc[complete_design].nunique()) if n_complete_design else 0,
        "is_full_design_feasible": feasible,
    }


def build_sample_reconciliation_table(
    df: pd.DataFrame,
    cohort: str,
    design_columns: dict[str, str],
    core_columns: list[str],
    model_column_sets: dict[str, list[str]],
    event_col: str = "mortality_event",
    duration_col: str = "followup_time",
) -> pd.DataFrame:
    """Build staged sample-size reconciliation rows for survey survival analyses."""
    weight_col = design_columns["weight"]
    strata_col = design_columns["strata"]
    psu_col = design_columns["psu"]
    weight = pd.to_numeric(df[weight_col], errors="coerce") if weight_col in df.columns else pd.Series(index=df.index, dtype=float)
    strata = df[strata_col] if strata_col in df.columns else pd.Series(index=df.index, dtype=float)
    psu = df[psu_col] if psu_col in df.columns else pd.Series(index=df.index, dtype=float)

    input_mask = pd.Series(True, index=df.index)
    mortality_mask = _complete_mask(df, [duration_col, event_col])
    positive_weight_mask = mortality_mask & weight.gt(0)
    complete_design_mask = positive_weight_mask & strata.notna() & psu.notna()
    core_covariate_mask = complete_design_mask & _complete_mask(df, core_columns)
    masks = {
        "input_rows": input_mask,
        "mortality_followup_available": mortality_mask,
        "positive_survey_weight": positive_weight_mask,
        "complete_survey_design": complete_design_mask,
        "core_covariates_complete": core_covariate_mask,
    }
    for model_name, columns in model_column_sets.items():
        masks[f"{model_name}_complete"] = masks["core_covariates_complete"] & _complete_mask(df, columns)

    rows = []
    previous_n = None
    for stage, mask in masks.items():
        row = _sample_reconciliation_row(df, cohort, stage, mask, event_col)
        row["dropped_from_previous"] = 0 if previous_n is None else int(previous_n - row["n"])
        rows.append(row)
        previous_n = row["n"]
    return pd.DataFrame(rows)


def _complete_mask(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    existing = [column for column in columns if column in df.columns]
    if len(existing) != len(columns):
        return pd.Series(False, index=df.index)
    return df[columns].notna().all(axis=1)


def _sample_reconciliation_row(
    df: pd.DataFrame,
    cohort: str,
    stage: str,
    mask: pd.Series,
    event_col: str,
) -> dict[str, Any]:
    event = pd.to_numeric(df[event_col], errors="coerce") if event_col in df.columns else pd.Series(index=df.index, dtype=float)
    retained = mask.fillna(False)
    return {
        "cohort": cohort,
        "stage": stage,
        "n": int(retained.sum()),
        "n_events": int(event.loc[retained].fillna(0).sum()),
    }


def build_survey_cox_model_grid(cohorts: list[str]) -> list[dict[str, Any]]:
    """Build pooled and cohort-specific survey Cox model specifications."""
    allostatic_specs = [
        {
            "allostatic_variant": "empirical",
            "allostatic_label": "Empirical AL",
            "allostatic_term": "allostatic_load_fraction",
        },
        {
            "allostatic_variant": "clinical",
            "allostatic_label": "Clinical AL",
            "allostatic_term": "clinical_allostatic_load_fraction",
        },
    ]
    ari_specs = [
        {
            "ari_variant": "classifier",
            "ari_label": "Classifier ARI",
            "ari_term": "classifier_ari_z",
        },
        {
            "ari_variant": "covariance",
            "ari_label": "Covariance ARI",
            "ari_term": "ari_z",
        },
    ]

    grid: list[dict[str, Any]] = []

    def add_specs(
        scope: str,
        cohort: str | None,
        include_cohort_fixed_effect: bool,
        adjustment_set: str,
    ) -> None:
        scope_id = "pooled" if cohort is None else cohort
        for allostatic in allostatic_specs:
            for ari in ari_specs:
                model_id = (
                    f"survey_{scope_id}_{allostatic['allostatic_variant']}_allostatic_"
                    f"{ari['ari_variant']}_ari"
                )
                grid.append(
                    {
                        "model_id": model_id,
                        "scope": scope,
                        "cohort": cohort,
                        "include_cohort_fixed_effect": include_cohort_fixed_effect,
                        "adjustment_set": adjustment_set,
                        **allostatic,
                        **ari,
                    }
                )

    add_specs(
        scope="pooled",
        cohort=None,
        include_cohort_fixed_effect=True,
        adjustment_set="full_demographics",
    )
    for cohort in cohorts:
        add_specs(
            scope="cohort_specific",
            cohort=cohort,
            include_cohort_fixed_effect=False,
            adjustment_set="collapsed_demographics",
        )

    return grid
