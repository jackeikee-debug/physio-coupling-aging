"""BMI-excluded cardiovascular-score sensitivity analysis.

This script removes BMI from the cardiovascular system dysregulation score,
recomputes ARI, and fits pooled Cox models that include BMI as a separate
covariate. It writes separate sensitivity outputs and does not overwrite the
primary pipeline outputs.
"""

from pathlib import Path

import pandas as pd

from physio_coupling.allostatic_load import (
    available_allostatic_load_specs,
    compute_allostatic_load,
)
from physio_coupling.biomarkers import load_system_mapping
from physio_coupling.inventory import biomarker_systems_from_mapping
from physio_coupling.networks import build_age_stratified_network_tables
from physio_coupling.rewiring import compute_ari_table
from physio_coupling.survival import (
    add_cycle_dummies,
    extract_cox_summary,
    fit_cox_model,
    likelihood_ratio_tests,
    model_comparison_table,
    prepare_step4_covariates,
)
from physio_coupling.system_scores import (
    assign_age_strata,
    build_reference_mask,
    compute_system_scores,
    exclude_system_biomarkers,
    summarize_scores_by_age_stratum,
)


OUTPUT_PREFIX = "bmi_excluded_cardio"


def main() -> None:
    input_paths = sorted(Path("data/interim").glob("*.csv"))
    if not input_paths:
        raise SystemExit("No interim cohort files found. Run 01_build_dataset.py first.")

    output_data_dir = Path("data/processed") / OUTPUT_PREFIX
    output_table_dir = Path("results/tables")
    output_data_dir.mkdir(parents=True, exist_ok=True)
    output_table_dir.mkdir(parents=True, exist_ok=True)

    mapping = load_system_mapping()
    biomarker_systems = biomarker_systems_from_mapping(mapping)
    system_score_summaries = []
    ari_summaries = []
    classifier_ari_summaries = []
    network_metrics = []
    network_turnover = []
    ari_frames = []

    for input_path in input_paths:
        cohort = input_path.stem
        df = pd.read_csv(input_path, low_memory=False)
        adults = df.loc[df["age"] >= 20].copy()
        reference_mask = build_reference_mask(
            adults,
            age_column="age",
            age_min=20,
            age_max=39,
            exclusion_columns=_available_reference_exclusions(adults.columns),
        )
        system_columns = _systems_to_available_columns(biomarker_systems, adults.columns)
        system_columns = exclude_system_biomarkers(system_columns, {"cardiovascular": ["bmi"]})
        scored = compute_system_scores(adults, system_columns, reference_mask=reference_mask)
        scored["age_stratum"] = assign_age_strata(scored["age"])
        score_columns = [column for column in scored.columns if column.endswith("_dysregulation")]
        if "cardiovascular_dysregulation" not in score_columns:
            raise ValueError(f"Cardiovascular score was not computed for {cohort}")

        score_summary = summarize_scores_by_age_stratum(scored, score_columns)
        score_summary.insert(0, "cohort", cohort)
        score_summary.insert(1, "sensitivity", OUTPUT_PREFIX)
        system_score_summaries.append(score_summary)

        networks = build_age_stratified_network_tables(
            scored,
            score_columns,
            cohort=cohort,
            method="partial_correlation",
            threshold=0.05,
        )
        network_metrics.append(networks.metrics.assign(sensitivity=OUTPUT_PREFIX))
        network_turnover.append(networks.turnover.assign(sensitivity=OUTPUT_PREFIX))

        ari = compute_ari_table(
            scored,
            score_columns,
            system_score_method="zscore_aggregate_bmi_excluded_cardio",
            covariance_method="empirical",
        )
        ari["cohort"] = cohort
        ari.to_csv(output_data_dir / f"{cohort}_{OUTPUT_PREFIX}_ari.csv", index=False)
        ari_frames.append(ari)

        ari_summary = _summarize_ari(ari, "ari_z")
        ari_summary.insert(0, "cohort", cohort)
        ari_summaries.append(ari_summary)
        classifier_summary = _summarize_ari(ari, "classifier_ari_z")
        classifier_summary.insert(0, "cohort", cohort)
        classifier_ari_summaries.append(classifier_summary)
        scored.to_csv(output_data_dir / f"{cohort}_{OUTPUT_PREFIX}_system_scores.csv", index=False)

    pd.concat(system_score_summaries, ignore_index=True).to_csv(
        output_table_dir / f"{OUTPUT_PREFIX}_system_score_summary_by_age_stratum.csv",
        index=False,
    )
    pd.concat(network_metrics, ignore_index=True).to_csv(
        output_table_dir / f"{OUTPUT_PREFIX}_network_metrics.csv",
        index=False,
    )
    pd.concat(network_turnover, ignore_index=True).to_csv(
        output_table_dir / f"{OUTPUT_PREFIX}_network_turnover.csv",
        index=False,
    )
    pd.concat(ari_summaries, ignore_index=True).to_csv(
        output_table_dir / f"{OUTPUT_PREFIX}_ari_summary_by_age_stratum.csv",
        index=False,
    )
    pd.concat(classifier_ari_summaries, ignore_index=True).to_csv(
        output_table_dir / f"{OUTPUT_PREFIX}_classifier_ari_summary_by_age_stratum.csv",
        index=False,
    )

    coefficients, comparison, lrt = _run_pooled_bmi_sensitivity(ari_frames)
    coefficients.to_csv(output_table_dir / f"{OUTPUT_PREFIX}_cox_coefficients.csv", index=False)
    comparison.to_csv(output_table_dir / f"{OUTPUT_PREFIX}_cox_comparison.csv", index=False)
    lrt.to_csv(output_table_dir / f"{OUTPUT_PREFIX}_likelihood_ratio_tests.csv", index=False)
    print("Wrote BMI-excluded cardiovascular sensitivity outputs.")


def _run_pooled_bmi_sensitivity(
    ari_frames: list[pd.DataFrame],
    duration_col: str = "followup_time",
    event_col: str = "mortality_event",
    penalizer: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pooled_frames = []
    for frame in ari_frames:
        cohort = str(frame["cohort"].iloc[0])
        current = frame.copy()
        current["survey_cycle"] = cohort.replace("continuous_", "").replace("_", "-")
        pooled_frames.append(current)
    pooled = pd.concat(pooled_frames, ignore_index=True).copy()
    score_columns = [column for column in pooled.columns if column.endswith("_dysregulation")]

    al_specs = [
        spec for spec in available_allostatic_load_specs(pooled.columns) if spec.column != "bmi"
    ]
    pooled = compute_allostatic_load(pooled, al_specs, quantile=0.75)
    pooled = pooled.rename(
        columns={
            "allostatic_load": "bmi_excluded_allostatic_load",
            "allostatic_load_available": "bmi_excluded_allostatic_load_available",
            "allostatic_load_fraction": "bmi_excluded_allostatic_load_fraction",
        }
    )
    pooled["global_dysregulation"] = pooled[score_columns].mean(axis=1, skipna=False)
    pooled, cycle_columns = add_cycle_dummies(pooled, "survey_cycle")
    pooled, base_covariates = prepare_step4_covariates(
        pooled,
        cycle_columns=[],
        include_bmi=True,
        require_smoking=True,
    )

    base = [*base_covariates, *cycle_columns]
    model_specs = {
        f"{OUTPUT_PREFIX}_allostatic_global": [
            *base,
            "bmi_excluded_allostatic_load_fraction",
            "global_dysregulation",
        ],
        f"{OUTPUT_PREFIX}_allostatic_global_ari": [
            *base,
            "bmi_excluded_allostatic_load_fraction",
            "global_dysregulation",
            "ari_z",
        ],
        f"{OUTPUT_PREFIX}_allostatic_global_classifier_ari": [
            *base,
            "bmi_excluded_allostatic_load_fraction",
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
                f"{OUTPUT_PREFIX}_allostatic_global",
                f"{OUTPUT_PREFIX}_allostatic_global_ari",
                "covariance_ari_beyond_bmi_excluded_allostatic_global",
            ),
            (
                f"{OUTPUT_PREFIX}_allostatic_global",
                f"{OUTPUT_PREFIX}_allostatic_global_classifier_ari",
                "classifier_ari_beyond_bmi_excluded_allostatic_global",
            ),
        ],
    )
    return pd.concat(summaries, ignore_index=True), comparison, lrt


def _systems_to_available_columns(
    biomarker_systems: dict[str, str],
    dataframe_columns: pd.Index,
) -> dict[str, list[str]]:
    system_columns: dict[str, list[str]] = {}
    available = set(dataframe_columns)
    for biomarker, system in biomarker_systems.items():
        if biomarker in available:
            system_columns.setdefault(system, []).append(biomarker)
    return system_columns


def _available_reference_exclusions(dataframe_columns: pd.Index) -> list[str]:
    candidate_columns = [
        "current_smoker",
        "diabetes_flag",
        "hypertension_flag",
        "cancer_flag",
        "cardiovascular_disease_flag",
        "kidney_disease_flag",
    ]
    return [column for column in candidate_columns if column in dataframe_columns]


def _summarize_ari(df: pd.DataFrame, column: str) -> pd.DataFrame:
    grouped = df.groupby("age_stratum", observed=False)[column]
    summary = grouped.agg(["count", "mean", "std", "median"]).reset_index()
    summary["sem"] = summary["std"] / (summary["count"] ** 0.5)
    return summary.rename(columns={"count": "n"})


if __name__ == "__main__":
    main()
