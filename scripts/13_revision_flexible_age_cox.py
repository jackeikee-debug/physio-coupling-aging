"""Run flexible-age Cox models for major revision."""

from pathlib import Path

import pandas as pd

from physio_coupling.allostatic_load import (
    available_allostatic_load_specs,
    compute_allostatic_load,
)
from physio_coupling.revision_diagnostics import (
    residualize_scores_on_age,
    system_dysregulation_columns,
)
from physio_coupling.survival import (
    add_cycle_dummies,
    add_flexible_age_covariates,
    build_revision_flexible_age_model_specs,
    extract_cox_summary,
    fit_cox_model,
    likelihood_ratio_tests,
    model_comparison_table,
    prepare_step4_covariates,
)


ARI_COLUMNS = ["ari_z", "classifier_ari_z"]
DURATION_COL = "followup_time"
EVENT_COL = "mortality_event"


def main() -> None:
    input_paths = sorted(Path("data/processed").glob("*_ari.csv"))
    output_table_dir = Path("results/tables")
    output_report_dir = Path("results/reports")
    output_table_dir.mkdir(parents=True, exist_ok=True)
    output_report_dir.mkdir(parents=True, exist_ok=True)

    pooled = _prepare_pooled_frame(input_paths)
    pooled, cycle_columns = add_cycle_dummies(pooled, "survey_cycle")
    pooled, base_covariates = prepare_step4_covariates(
        pooled,
        cycle_columns=cycle_columns,
        include_bmi=False,
        require_smoking=True,
    )
    pooled, flexible_age_columns, age_basis = add_flexible_age_covariates(
        pooled,
        age_column="age",
        basis="auto",
        degree=3,
    )
    residuals, residual_summary = residualize_scores_on_age(
        pooled,
        score_columns=ARI_COLUMNS,
        age_column="age",
        basis="auto",
        degree=3,
    )
    pooled = pd.concat([pooled, residuals], axis=1)

    model_specs = build_revision_flexible_age_model_specs(
        base_covariates=base_covariates,
        flexible_age_columns=flexible_age_columns,
        ari_columns=ARI_COLUMNS,
    )

    models = {}
    coefficient_tables = []
    for model_name, covariates in model_specs.items():
        model, analysis_df = fit_cox_model(
            pooled,
            DURATION_COL,
            EVENT_COL,
            covariates,
            penalizer=0.2,
        )
        models[model_name] = (model, analysis_df)
        summary = extract_cox_summary(model, model_name)
        summary.insert(1, "penalizer", 0.2)
        summary.insert(1, "age_basis", age_basis if model_name.startswith("flexible_age") else "linear")
        coefficient_tables.append(summary)

    coefficients = pd.concat(coefficient_tables, ignore_index=True)
    comparison = model_comparison_table(models, DURATION_COL, EVENT_COL)
    comparison.insert(1, "penalizer", 0.2)
    comparison.insert(
        1,
        "age_basis",
        comparison["model"].map(lambda name: age_basis if name.startswith("flexible_age") else "linear"),
    )
    lrt = likelihood_ratio_tests(comparison, _lrt_pairs())

    coefficients.to_csv(
        output_table_dir / "revision_flexible_age_cox_coefficients.csv",
        index=False,
    )
    comparison.to_csv(
        output_table_dir / "revision_flexible_age_cox_comparison.csv",
        index=False,
    )
    lrt.to_csv(
        output_table_dir / "revision_flexible_age_likelihood_ratio_tests.csv",
        index=False,
    )
    residual_summary.to_csv(
        output_table_dir / "revision_flexible_age_residualization_summary.csv",
        index=False,
    )
    _write_report(
        coefficients,
        comparison,
        lrt,
        residual_summary,
        output_report_dir / "revision_flexible_age_cox.md",
    )
    print("Wrote revision flexible-age Cox outputs.")


def _prepare_pooled_frame(input_paths: list[Path]) -> pd.DataFrame:
    frames = []
    for input_path in input_paths:
        cohort = input_path.stem.replace("_ari", "")
        frame = pd.read_csv(input_path, low_memory=False)
        frame["survey_cycle"] = cohort.replace("continuous_", "").replace("_", "-")
        frame["cohort"] = cohort
        frames.append(frame)
    pooled = pd.concat(frames, ignore_index=True).copy()
    score_columns = system_dysregulation_columns(pooled.columns)
    pooled["global_dysregulation"] = pooled[score_columns].mean(axis=1, skipna=False)
    al_specs = available_allostatic_load_specs(pooled.columns)
    return compute_allostatic_load(pooled, al_specs, quantile=0.75)


def _lrt_pairs() -> list[tuple[str, str, str]]:
    pairs = []
    for ari_column in ARI_COLUMNS:
        pairs.append(
            (
                f"linear_age_allostatic_global_{ari_column}",
                f"flexible_age_allostatic_global_{ari_column}",
                f"flexible_age_beyond_linear_age_for_{ari_column}",
            )
        )
    return pairs


def _write_report(
    coefficients: pd.DataFrame,
    comparison: pd.DataFrame,
    lrt: pd.DataFrame,
    residual_summary: pd.DataFrame,
    output_path: Path,
) -> None:
    ari_terms = [
        "ari_z",
        "classifier_ari_z",
        "ari_z_age_residual",
        "classifier_ari_z_age_residual",
    ]
    ari_coefficients = coefficients.loc[coefficients["covariate"].isin(ari_terms)].copy()
    lines = [
        "# Revision Flexible-Age Cox Models",
        "",
        "## Purpose",
        "",
        "These models address the major-revision concern that ARI may predict mortality mainly because it captures chronological age. The comparison fits pooled Cox models with linear age, flexible age, and age-residualized ARI terms.",
        "",
        "## Outputs",
        "",
        "- `results/tables/revision_flexible_age_cox_coefficients.csv`",
        "- `results/tables/revision_flexible_age_cox_comparison.csv`",
        "- `results/tables/revision_flexible_age_likelihood_ratio_tests.csv`",
        "- `results/tables/revision_flexible_age_residualization_summary.csv`",
        "",
        "## ARI Terms",
        "",
        ari_coefficients[
            ["model", "age_basis", "covariate", "hazard_ratio", "ci_lower", "ci_upper", "p"]
        ].to_markdown(index=False, floatfmt=".4g"),
        "",
        "## Model Comparison",
        "",
        comparison[
            ["model", "age_basis", "n", "n_events", "n_parameters", "c_index", "partial_aic"]
        ].to_markdown(index=False, floatfmt=".4g"),
        "",
        "## Likelihood-Ratio Tests",
        "",
        lrt.to_markdown(index=False, floatfmt=".4g") if not lrt.empty else "No LRT rows were generated.",
        "",
        "The age-residualized ARI models are not likelihood-ratio tested against the original ARI models because those specifications are not nested; compare their ARI hazard ratios and model-level fit statistics descriptively.",
        "",
        "## Age Residualization Summary",
        "",
        residual_summary[
            ["score", "basis", "n", "r_squared_age_model", "residual_mean", "residual_sd"]
        ].to_markdown(index=False, floatfmt=".4g"),
        "",
        "## Interpretation Boundary",
        "",
        "These pooled penalized Cox models are a revision diagnostic, not yet the final primary survey-design result. If ARI terms attenuate materially after flexible age adjustment or age residualization, the manuscript claim should be weakened further.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
