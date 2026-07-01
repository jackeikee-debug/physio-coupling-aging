"""Reconcile survey-design sample sizes for major revision."""

from pathlib import Path

import pandas as pd

from physio_coupling.survey_design import build_sample_reconciliation_table


CORE_COLUMNS = [
    "followup_time",
    "mortality_event",
    "age",
    "sex",
    "race_ethnicity",
    "education",
    "current_smoker",
]

MODEL_COLUMN_SETS = {
    "empirical_classifier_model": [
        *CORE_COLUMNS,
        "allostatic_load_fraction",
        "global_dysregulation",
        "classifier_ari_z",
    ],
    "empirical_covariance_model": [
        *CORE_COLUMNS,
        "allostatic_load_fraction",
        "global_dysregulation",
        "ari_z",
    ],
    "clinical_classifier_model": [
        *CORE_COLUMNS,
        "clinical_allostatic_load_fraction",
        "global_dysregulation",
        "classifier_ari_z",
    ],
    "clinical_covariance_model": [
        *CORE_COLUMNS,
        "clinical_allostatic_load_fraction",
        "global_dysregulation",
        "ari_z",
    ],
    "r_global_analysis": [
        *CORE_COLUMNS,
        "allostatic_load_fraction",
        "clinical_allostatic_load_fraction",
        "global_dysregulation",
        "ari_z",
        "classifier_ari_z",
    ],
}


def main() -> None:
    input_path = Path("data/processed/survey_design_pooled_survival.csv")
    diagnostics_path = Path("results/tables/survey_design_r_model_diagnostics.csv")
    output_table_dir = Path("results/tables")
    output_report_dir = Path("results/reports")
    output_table_dir.mkdir(parents=True, exist_ok=True)
    output_report_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path, low_memory=False)
    reconciliation = _build_all_reconciliation_rows(df)
    r_check = _compare_to_r_model_diagnostics(df, diagnostics_path)

    reconciliation.to_csv(
        output_table_dir / "revision_sample_reconciliation_by_stage.csv",
        index=False,
    )
    r_check.to_csv(
        output_table_dir / "revision_sample_reconciliation_r_model_check.csv",
        index=False,
    )
    _write_report(
        reconciliation,
        r_check,
        output_report_dir / "revision_sample_reconciliation.md",
    )
    print("Wrote revision sample-size reconciliation outputs.")


def _build_all_reconciliation_rows(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rows.append(_reconcile_frame(df, cohort="pooled"))
    for cohort, cohort_df in df.groupby("cohort", sort=True):
        rows.append(_reconcile_frame(cohort_df, cohort=str(cohort)))
    return pd.concat(rows, ignore_index=True)


def _reconcile_frame(df: pd.DataFrame, cohort: str) -> pd.DataFrame:
    result = build_sample_reconciliation_table(
        df,
        cohort=cohort,
        design_columns={
            "weight": "survey_weight",
            "strata": "survey_strata",
            "psu": "survey_psu",
        },
        core_columns=CORE_COLUMNS,
        model_column_sets=MODEL_COLUMN_SETS,
    )
    if cohort != "pooled":
        education_group_available = _education_group_available(df)
        base_mask = result.loc[result["stage"] == "r_global_analysis_complete", "n"].iloc[0]
        r_global_mask = _r_global_analysis_mask(df)
        collapsed_mask = r_global_mask & education_group_available
        collapsed_row = {
            "cohort": cohort,
            "stage": "r_cohort_specific_collapsed_education_complete",
            "n": int(collapsed_mask.sum()),
            "n_events": int(pd.to_numeric(df.loc[collapsed_mask, "mortality_event"], errors="coerce").fillna(0).sum()),
            "dropped_from_previous": int(base_mask - collapsed_mask.sum()),
        }
        result = pd.concat([result, pd.DataFrame([collapsed_row])], ignore_index=True)
    return result


def _compare_to_r_model_diagnostics(df: pd.DataFrame, diagnostics_path: Path) -> pd.DataFrame:
    diagnostics = pd.read_csv(diagnostics_path)
    r_global_counts = _r_global_counts_by_cohort(df)
    rows = []
    for _, row in diagnostics.iterrows():
        cohort = "pooled" if row["scope"] == "pooled" else row["cohort"]
        if row["scope"] == "pooled":
            expected_n, expected_events = r_global_counts["pooled"]
        else:
            cohort_df = df.loc[df["cohort"] == row["cohort"]]
            mask = _r_global_analysis_mask(cohort_df) & _education_group_available(cohort_df)
            expected_n = int(mask.sum())
            expected_events = int(
                pd.to_numeric(cohort_df.loc[mask, "mortality_event"], errors="coerce").fillna(0).sum()
            )
        rows.append(
            {
                "model": row["model"],
                "scope": row["scope"],
                "cohort": cohort,
                "r_reported_n": int(row["n"]),
                "recomputed_n": expected_n,
                "n_difference": int(row["n"]) - expected_n,
                "r_reported_events": int(row["events"]),
                "recomputed_events": expected_events,
                "event_difference": int(row["events"]) - expected_events,
                "status": row["status"],
            }
        )
    return pd.DataFrame(rows)


def _r_global_counts_by_cohort(df: pd.DataFrame) -> dict[str, tuple[int, int]]:
    mask = _r_global_analysis_mask(df)
    event = pd.to_numeric(df["mortality_event"], errors="coerce").fillna(0)
    counts = {"pooled": (int(mask.sum()), int(event.loc[mask].sum()))}
    for cohort, cohort_df in df.groupby("cohort", sort=True):
        cohort_mask = _r_global_analysis_mask(cohort_df)
        cohort_event = pd.to_numeric(cohort_df["mortality_event"], errors="coerce").fillna(0)
        counts[str(cohort)] = (int(cohort_mask.sum()), int(cohort_event.loc[cohort_mask].sum()))
    return counts


def _r_global_analysis_mask(df: pd.DataFrame) -> pd.Series:
    required = [
        *CORE_COLUMNS,
        "survey_weight",
        "survey_strata",
        "survey_psu",
        "allostatic_load_fraction",
        "clinical_allostatic_load_fraction",
        "global_dysregulation",
        "ari_z",
        "classifier_ari_z",
    ]
    complete = df[required].notna().all(axis=1)
    return complete & pd.to_numeric(df["survey_weight"], errors="coerce").gt(0)


def _education_group_available(df: pd.DataFrame) -> pd.Series:
    education = pd.to_numeric(df["education"], errors="coerce")
    cohort = df["cohort"].astype(str)
    continuous_valid = cohort.ne("nhanes3") & education.isin([1, 2, 3, 4, 5])
    nhanes3_valid = cohort.eq("nhanes3") & education.between(0, 17, inclusive="both")
    return continuous_valid | nhanes3_valid


def _write_report(
    reconciliation: pd.DataFrame,
    r_check: pd.DataFrame,
    output_path: Path,
) -> None:
    pooled = reconciliation.loc[reconciliation["cohort"] == "pooled"]
    r_mismatches = r_check.loc[(r_check["n_difference"] != 0) | (r_check["event_difference"] != 0)]
    final_stages = reconciliation.loc[
        reconciliation["stage"].isin(
            [
                "r_global_analysis_complete",
                "r_cohort_specific_collapsed_education_complete",
            ]
        )
    ].copy()

    lines = [
        "# Revision Sample-Size Reconciliation",
        "",
        "## Purpose",
        "",
        "This report reconciles the survey-design analytic sample sizes used by the R `survey::svycoxph` model grid.",
        "",
        "## Outputs",
        "",
        "- `results/tables/revision_sample_reconciliation_by_stage.csv`",
        "- `results/tables/revision_sample_reconciliation_r_model_check.csv`",
        "",
        "## Pooled Stage Counts",
        "",
        pooled[["stage", "n", "n_events", "dropped_from_previous"]].to_markdown(index=False),
        "",
        "## Final Survey-Design Counts by Cohort",
        "",
        final_stages[["cohort", "stage", "n", "n_events", "dropped_from_previous"]].to_markdown(index=False),
        "",
        "## R Model Diagnostic Check",
        "",
        "All R model diagnostic rows should match the recomputed Python counts exactly.",
        "",
        (
            "No mismatches detected."
            if r_mismatches.empty
            else r_mismatches.to_markdown(index=False)
        ),
        "",
        "## Interpretation Boundary",
        "",
        "The R survey script filters to a global complete-case analysis dataset containing both empirical and clinical allostatic-load variables and both ARI variants before fitting the model grid. This explains why the survey-design model `n` can differ from less restrictive penalized Cox or model-specific complete-case counts.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
