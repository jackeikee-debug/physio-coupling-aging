"""Run leave-one-cohort-out classifier ARI validation for major revision."""

from pathlib import Path

import pandas as pd

from physio_coupling.allostatic_load import (
    available_allostatic_load_specs,
    compute_allostatic_load,
)
from physio_coupling.revision_diagnostics import system_dysregulation_columns
from physio_coupling.rewiring import (
    leave_one_group_out_classifier_ari,
    standardize_ari,
)
from physio_coupling.survival import (
    add_cycle_dummies,
    extract_cox_summary,
    fit_cox_model,
    model_comparison_table,
    prepare_step4_covariates,
)


DURATION_COL = "followup_time"
EVENT_COL = "mortality_event"


def main() -> None:
    input_paths = sorted(Path("data/processed").glob("*_ari.csv"))
    output_data_dir = Path("data/processed")
    output_table_dir = Path("results/tables")
    output_report_dir = Path("results/reports")
    output_table_dir.mkdir(parents=True, exist_ok=True)
    output_report_dir.mkdir(parents=True, exist_ok=True)

    pooled = _prepare_pooled_frame(input_paths)
    score_columns = system_dysregulation_columns(pooled.columns)
    probabilities, diagnostics = leave_one_group_out_classifier_ari(
        pooled[score_columns],
        pooled["age_stratum"],
        pooled["cohort"],
        old_label="70+",
    )
    pooled["loco_classifier_ari_probability"] = probabilities
    pooled["loco_classifier_ari_z"] = standardize_ari(pooled["loco_classifier_ari_probability"])

    output_columns = [
        "cohort",
        "survey_cycle",
        "seqn",
        "age",
        "age_stratum",
        "mortality_event",
        "followup_time",
        "classifier_ari_probability",
        "classifier_ari_z",
        "loco_classifier_ari_probability",
        "loco_classifier_ari_z",
        *score_columns,
    ]
    pooled[[column for column in output_columns if column in pooled.columns]].to_csv(
        output_data_dir / "revision_loco_classifier_ari.csv",
        index=False,
    )
    diagnostics.to_csv(
        output_table_dir / "revision_loco_classifier_ari_fold_diagnostics.csv",
        index=False,
    )

    coefficients, comparison = _run_loco_mortality_models(pooled)
    coefficients.to_csv(
        output_table_dir / "revision_loco_classifier_ari_cox_coefficients.csv",
        index=False,
    )
    comparison.to_csv(
        output_table_dir / "revision_loco_classifier_ari_cox_comparison.csv",
        index=False,
    )
    _write_report(
        diagnostics,
        coefficients,
        comparison,
        output_report_dir / "revision_loco_classifier_ari.md",
    )
    print("Wrote revision leave-one-cohort-out classifier ARI outputs.")


def _prepare_pooled_frame(input_paths: list[Path]) -> pd.DataFrame:
    frames = []
    for input_path in input_paths:
        cohort = input_path.stem.replace("_ari", "")
        frame = pd.read_csv(input_path, low_memory=False)
        frame["cohort"] = cohort
        frame["survey_cycle"] = cohort.replace("continuous_", "").replace("_", "-")
        frames.append(frame)
    pooled = pd.concat(frames, ignore_index=True).copy()
    score_columns = system_dysregulation_columns(pooled.columns)
    pooled["global_dysregulation"] = pooled[score_columns].mean(axis=1, skipna=False)
    al_specs = available_allostatic_load_specs(pooled.columns)
    return compute_allostatic_load(pooled, al_specs, quantile=0.75)


def _run_loco_mortality_models(pooled: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_df, cycle_columns = add_cycle_dummies(pooled, "survey_cycle")
    model_df, base_covariates = prepare_step4_covariates(
        model_df,
        cycle_columns=cycle_columns,
        include_bmi=False,
        require_smoking=True,
    )
    common_covariates = [
        *base_covariates,
        "allostatic_load_fraction",
        "global_dysregulation",
    ]
    model_specs = {
        "pooled_original_classifier_ari": [
            *common_covariates,
            "classifier_ari_z",
        ],
        "pooled_loco_classifier_ari": [
            *common_covariates,
            "loco_classifier_ari_z",
        ],
        "pooled_original_and_loco_classifier_ari": [
            *common_covariates,
            "classifier_ari_z",
            "loco_classifier_ari_z",
        ],
    }

    models = {}
    summaries = []
    for model_name, covariates in model_specs.items():
        model, analysis_df = fit_cox_model(
            model_df,
            DURATION_COL,
            EVENT_COL,
            covariates,
            penalizer=0.2,
        )
        models[model_name] = (model, analysis_df)
        summary = extract_cox_summary(model, model_name)
        summary.insert(1, "penalizer", 0.2)
        summaries.append(summary)

    comparison = model_comparison_table(models, DURATION_COL, EVENT_COL)
    comparison.insert(1, "penalizer", 0.2)
    return pd.concat(summaries, ignore_index=True), comparison


def _write_report(
    diagnostics: pd.DataFrame,
    coefficients: pd.DataFrame,
    comparison: pd.DataFrame,
    output_path: Path,
) -> None:
    ari_terms = coefficients.loc[
        coefficients["covariate"].isin(["classifier_ari_z", "loco_classifier_ari_z"])
    ].copy()
    lines = [
        "# Revision Leave-One-Cohort-Out Classifier ARI",
        "",
        "## Purpose",
        "",
        "This analysis addresses information leakage by predicting each cohort's classifier ARI from a model trained only on the other cohorts.",
        "",
        "## Outputs",
        "",
        "- `data/processed/revision_loco_classifier_ari.csv`",
        "- `results/tables/revision_loco_classifier_ari_fold_diagnostics.csv`",
        "- `results/tables/revision_loco_classifier_ari_cox_coefficients.csv`",
        "- `results/tables/revision_loco_classifier_ari_cox_comparison.csv`",
        "",
        "## Fold Diagnostics",
        "",
        diagnostics.to_markdown(index=False),
        "",
        "## Classifier ARI Cox Terms",
        "",
        ari_terms[
            ["model", "covariate", "hazard_ratio", "ci_lower", "ci_upper", "p"]
        ].to_markdown(index=False, floatfmt=".4g"),
        "",
        "## Model Comparison",
        "",
        comparison[
            ["model", "n", "n_events", "n_parameters", "c_index", "partial_aic"]
        ].to_markdown(index=False, floatfmt=".4g"),
        "",
        "## Interpretation Boundary",
        "",
        "This is a leakage-resistant pooled diagnostic using leave-one-cohort-out prediction. It does not replace survey-design Cox models, but it directly tests whether the original same-sample classifier ARI signal persists when each cohort is predicted out of sample. This analysis addresses information leakage, not the age-proxy concern; it should be interpreted together with the flexible-age Cox results.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
