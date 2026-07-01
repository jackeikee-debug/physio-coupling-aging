"""Expanded laboratory allostatic-load sensitivity analysis."""

from pathlib import Path
from typing import Any

import pandas as pd

from physio_coupling.allostatic_load import (
    compute_configured_allostatic_load,
    load_clinical_allostatic_load_components,
    sanitize_configured_allostatic_load_inputs,
)
from physio_coupling.survival import (
    add_cycle_dummies,
    extract_cox_summary,
    fit_cox_model,
    likelihood_ratio_tests,
    model_comparison_table,
    prepare_step4_covariates,
)


OUTPUT_PREFIX = "expanded_lab_allostatic_load"
CONFIG_PATH = Path("config/expanded_allostatic_load_thresholds.yml")


def main() -> None:
    input_paths = sorted(Path("data/processed").glob("*_ari.csv"))
    if not input_paths:
        raise SystemExit("No processed ARI files found. Run 04_compute_ari.py first.")

    output_table_dir = Path("results/tables")
    output_table_dir.mkdir(parents=True, exist_ok=True)

    components = load_clinical_allostatic_load_components(CONFIG_PATH)
    pooled = _prepare_pooled_frame(input_paths, components)
    component_summary = _summarize_components(pooled, components)

    coefficients, comparison, lrt = _run_models(pooled)
    component_summary.to_csv(
        output_table_dir / f"{OUTPUT_PREFIX}_component_summary.csv",
        index=False,
    )
    coefficients.to_csv(
        output_table_dir / f"{OUTPUT_PREFIX}_cox_coefficients.csv",
        index=False,
    )
    comparison.to_csv(
        output_table_dir / f"{OUTPUT_PREFIX}_cox_comparison.csv",
        index=False,
    )
    lrt.to_csv(
        output_table_dir / f"{OUTPUT_PREFIX}_likelihood_ratio_tests.csv",
        index=False,
    )
    print("Wrote expanded laboratory allostatic-load sensitivity outputs.")


def _prepare_pooled_frame(
    input_paths: list[Path],
    components: list[dict[str, Any]],
) -> pd.DataFrame:
    frames = []
    for input_path in input_paths:
        cohort = input_path.stem.removesuffix("_ari")
        frame = pd.read_csv(input_path, low_memory=False)
        frame["cohort"] = cohort
        frame["survey_cycle"] = cohort.replace("continuous_", "").replace("_", "-")
        frame = sanitize_configured_allostatic_load_inputs(frame, components)
        frame = compute_configured_allostatic_load(
            frame,
            components,
            output_prefix=OUTPUT_PREFIX,
        )
        frames.append(frame)

    pooled = pd.concat(frames, ignore_index=True).copy()
    score_columns = [column for column in pooled.columns if column.endswith("_dysregulation")]
    pooled["global_dysregulation"] = pooled[score_columns].mean(axis=1, skipna=False)
    pooled, cycle_columns = add_cycle_dummies(pooled, "survey_cycle")
    pooled, base_covariates = prepare_step4_covariates(
        pooled,
        cycle_columns=[],
        include_bmi=False,
        require_smoking=True,
    )
    pooled.attrs["score_columns"] = score_columns
    pooled.attrs["cycle_columns"] = cycle_columns
    pooled.attrs["base_covariates"] = base_covariates
    return pooled


def _run_models(
    pooled: pd.DataFrame,
    duration_col: str = "followup_time",
    event_col: str = "mortality_event",
    penalizer: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base_covariates = list(pooled.attrs["base_covariates"])
    cycle_columns = list(pooled.attrs["cycle_columns"])
    base = [*base_covariates, *cycle_columns]
    model_specs = {
        f"{OUTPUT_PREFIX}_global": [
            *base,
            f"{OUTPUT_PREFIX}_fraction",
            "global_dysregulation",
        ],
        f"{OUTPUT_PREFIX}_global_ari": [
            *base,
            f"{OUTPUT_PREFIX}_fraction",
            "global_dysregulation",
            "ari_z",
        ],
        f"{OUTPUT_PREFIX}_global_classifier_ari": [
            *base,
            f"{OUTPUT_PREFIX}_fraction",
            "global_dysregulation",
            "classifier_ari_z",
        ],
    }

    models = {}
    summaries = []
    for model_name, covariates in model_specs.items():
        model, analysis_df = fit_cox_model(
            pooled,
            duration_col,
            event_col,
            covariates,
            penalizer=penalizer,
        )
        models[model_name] = (model, analysis_df)
        summary = extract_cox_summary(model, model_name)
        summary.insert(1, "penalizer", penalizer)
        summaries.append(summary)

    comparison = model_comparison_table(models, duration_col, event_col)
    comparison.insert(1, "penalizer", penalizer)
    lrt = likelihood_ratio_tests(
        comparison,
        [
            (
                f"{OUTPUT_PREFIX}_global",
                f"{OUTPUT_PREFIX}_global_ari",
                "covariance_ari_beyond_expanded_lab_allostatic_global",
            ),
            (
                f"{OUTPUT_PREFIX}_global",
                f"{OUTPUT_PREFIX}_global_classifier_ari",
                "classifier_ari_beyond_expanded_lab_allostatic_global",
            ),
        ],
    )
    return pd.concat(summaries, ignore_index=True), comparison, lrt


def _summarize_components(
    scored: pd.DataFrame,
    components: list[dict[str, Any]],
) -> pd.DataFrame:
    rows = []
    for cohort, cohort_df in scored.groupby("cohort", sort=True):
        for component in components:
            name = component["name"]
            risk_column = f"{OUTPUT_PREFIX}_{name}_risk"
            rules = component.get("rules", [])
            source_columns = ",".join(sorted({rule["column"] for rule in rules}))
            risk = cohort_df[risk_column]
            rows.append(
                {
                    "cohort": cohort,
                    "component": name,
                    "source_columns": source_columns,
                    "available_n": int(risk.notna().sum()),
                    "risk_n": int(risk.eq(1).sum()),
                    "risk_fraction": float(risk.mean()),
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
