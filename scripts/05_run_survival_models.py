"""Run mortality Cox survival models."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from physio_coupling.allostatic_load import (
    available_allostatic_load_specs,
    compute_configured_allostatic_load,
    compute_allostatic_load,
    compute_risk_thresholds,
    load_clinical_allostatic_load_components,
)
from physio_coupling.meta_analysis import summarize_cox_sensitivity_meta_analysis
from physio_coupling.survival import (
    add_cycle_dummies,
    build_pooled_ari_sensitivity_model_specs,
    build_survival_model_specs,
    extract_cox_summary,
    fit_cox_model,
    group_ari_sensitivity_paths,
    likelihood_ratio_tests,
    make_quantile_groups,
    model_comparison_table,
    parse_ari_sensitivity_name,
    prepare_step4_covariates,
    exploratory_idi_nri,
    survival_calibration_table,
)


def main() -> None:
    input_paths = sorted(Path("data/processed").glob("*_ari.csv"))
    output_table_dir = Path("results/tables")
    output_figure_dir = Path("results/figures")
    output_table_dir.mkdir(parents=True, exist_ok=True)
    output_figure_dir.mkdir(parents=True, exist_ok=True)

    duration_col = "followup_time"
    event_col = "mortality_event"
    all_coefficients = []
    all_comparisons = []
    all_lrt = []
    all_thresholds = []
    first_df = None
    for input_path in input_paths:
        cohort = input_path.stem.replace("_ari", "")
        df = pd.read_csv(input_path)
        score_columns = [column for column in df.columns if column.endswith("_dysregulation")]
        al_specs = available_allostatic_load_specs(df.columns)
        thresholds = compute_risk_thresholds(df, al_specs, quantile=0.75)
        df = compute_allostatic_load(df, al_specs, thresholds=thresholds)
        df["global_dysregulation"] = df[score_columns].mean(axis=1, skipna=False)
        df, base_covariates = prepare_step4_covariates(df, include_bmi=False, require_smoking=True)
        if first_df is None:
            first_df = df
        all_thresholds.extend(_threshold_rows(cohort, thresholds, al_specs))
        model_specs = build_survival_model_specs(
            score_columns,
            cycle_columns=[],
            prefix="age_sex",
            base_covariates=base_covariates,
        )

        models = {}
        summaries = []
        for model_name, covariates in model_specs.items():
            model, analysis_df = fit_cox_model(df, duration_col, event_col, covariates)
            models[model_name] = (model, analysis_df)
            model_summary = extract_cox_summary(model, model_name)
            model_summary.insert(0, "cohort", cohort)
            summaries.append(model_summary)

        cohort_coefficients = pd.concat(summaries, ignore_index=True)
        cohort_comparison = model_comparison_table(models, duration_col, event_col)
        cohort_comparison.insert(0, "cohort", cohort)
        cohort_lrt = likelihood_ratio_tests(cohort_comparison, _lrt_pairs("age_sex"))
        if not cohort_lrt.empty:
            cohort_lrt.insert(0, "cohort", cohort)
        all_coefficients.append(cohort_coefficients)
        all_comparisons.append(cohort_comparison)
        if not cohort_lrt.empty:
            all_lrt.append(cohort_lrt)

    coefficient_table = pd.concat(all_coefficients, ignore_index=True)
    comparison_table = pd.concat(all_comparisons, ignore_index=True)
    coefficient_table.to_csv(output_table_dir / "cox_model_coefficients.csv", index=False)
    comparison_table.to_csv(output_table_dir / "cox_model_comparison.csv", index=False)
    if all_lrt:
        pd.concat(all_lrt, ignore_index=True).to_csv(
            output_table_dir / "cox_likelihood_ratio_tests.csv",
            index=False,
        )
    pd.DataFrame(all_thresholds).to_csv(output_table_dir / "allostatic_load_thresholds.csv", index=False)
    pooled_coefficients, pooled_comparison = _run_pooled_models(
        input_paths, duration_col, event_col
    )
    pooled_coefficients.to_csv(output_table_dir / "pooled_cox_model_coefficients.csv", index=False)
    pooled_comparison.to_csv(output_table_dir / "pooled_cox_model_comparison.csv", index=False)
    pooled_lrt = likelihood_ratio_tests(pooled_comparison, _lrt_pairs("pooled_age_sex_cycle"))
    pooled_lrt.to_csv(output_table_dir / "pooled_likelihood_ratio_tests.csv", index=False)
    clinical_coefficients, clinical_comparison, clinical_lrt = _run_clinical_allostatic_models(
        input_paths,
        duration_col,
        event_col,
    )
    clinical_coefficients.to_csv(
        output_table_dir / "clinical_allostatic_cox_coefficients.csv",
        index=False,
    )
    clinical_comparison.to_csv(
        output_table_dir / "clinical_allostatic_cox_comparison.csv",
        index=False,
    )
    clinical_lrt.to_csv(
        output_table_dir / "clinical_allostatic_likelihood_ratio_tests.csv",
        index=False,
    )
    calibration = _run_pooled_classifier_calibration(
        input_paths,
        duration_col,
        event_col,
        time_horizon=120,
    )
    calibration.to_csv(output_table_dir / "pooled_classifier_ari_calibration_10y.csv", index=False)
    _plot_calibration(
        calibration,
        output_figure_dir / "pooled_classifier_ari_calibration_10y.png",
    )
    sensitivity_coefficients, sensitivity_comparison = _run_ari_sensitivity_models(
        sorted(Path("data/processed/ari_sensitivity").glob("*_ari.csv")),
        duration_col,
        event_col,
    )
    sensitivity_coefficients.to_csv(output_table_dir / "ari_sensitivity_cox_coefficients.csv", index=False)
    sensitivity_comparison.to_csv(output_table_dir / "ari_sensitivity_cox_comparison.csv", index=False)
    sensitivity_meta = summarize_cox_sensitivity_meta_analysis(sensitivity_coefficients)
    sensitivity_meta.to_csv(output_table_dir / "ari_sensitivity_meta_analysis.csv", index=False)
    pooled_sensitivity_coefficients, pooled_sensitivity_comparison = _run_pooled_ari_sensitivity_models(
        sorted(Path("data/processed/ari_sensitivity").glob("*_ari.csv")),
        duration_col,
        event_col,
    )
    pooled_sensitivity_coefficients.to_csv(
        output_table_dir / "pooled_ari_sensitivity_cox_coefficients.csv",
        index=False,
    )
    pooled_sensitivity_comparison.to_csv(
        output_table_dir / "pooled_ari_sensitivity_cox_comparison.csv",
        index=False,
    )
    weighted_coefficients, weighted_comparison = _run_pooled_weighted_classifier_model(
        input_paths, duration_col, event_col
    )
    weighted_coefficients.to_csv(
        output_table_dir / "pooled_weighted_classifier_ari_cox_coefficients.csv",
        index=False,
    )
    weighted_comparison.to_csv(
        output_table_dir / "pooled_weighted_classifier_ari_cox_comparison.csv",
        index=False,
    )
    sex_coefficients, sex_comparison = _run_sex_stratified_classifier_models(
        input_paths, duration_col, event_col
    )
    sex_coefficients.to_csv(output_table_dir / "sex_stratified_cox_coefficients.csv", index=False)
    sex_comparison.to_csv(output_table_dir / "sex_stratified_cox_comparison.csv", index=False)
    disease_coefficients, disease_comparison = _run_disease_excluded_classifier_model(
        input_paths, duration_col, event_col
    )
    disease_coefficients.to_csv(output_table_dir / "disease_excluded_cox_coefficients.csv", index=False)
    disease_comparison.to_csv(output_table_dir / "disease_excluded_cox_comparison.csv", index=False)
    bmi_coefficients, bmi_comparison = _run_bmi_adjusted_classifier_model(
        input_paths, duration_col, event_col
    )
    bmi_coefficients.to_csv(output_table_dir / "bmi_adjusted_cox_coefficients.csv", index=False)
    bmi_comparison.to_csv(output_table_dir / "bmi_adjusted_cox_comparison.csv", index=False)
    idi_nri = _run_classifier_idi_nri(input_paths, duration_col, event_col, time_horizon=120)
    idi_nri.to_csv(output_table_dir / "pooled_classifier_ari_idi_nri_10y.csv", index=False)
    _plot_ari_forest(coefficient_table, output_figure_dir / "cox_ari_forest.png")
    _plot_ari_forest(pooled_coefficients, output_figure_dir / "pooled_cox_ari_forest.png")
    _plot_km_by_quantile(
        first_df,
        duration_col,
        event_col,
        ari_column="ari_z",
        output_path=output_figure_dir / "km_by_covariance_ari_tertile.png",
    )
    _plot_km_by_quantile(
        first_df,
        duration_col,
        event_col,
        ari_column="classifier_ari_z",
        output_path=output_figure_dir / "km_by_classifier_ari_tertile.png",
    )

    print("Wrote Cox model tables and ARI forest plot.")


def _run_pooled_models(
    input_paths: list[Path],
    duration_col: str,
    event_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pooled_frames = []
    for input_path in input_paths:
        cohort = input_path.stem.replace("_ari", "")
        frame = pd.read_csv(input_path)
        frame["survey_cycle"] = cohort.replace("continuous_", "").replace("_", "-")
        pooled_frames.append(frame)

    pooled = pd.concat(pooled_frames, ignore_index=True).copy()
    score_columns = [column for column in pooled.columns if column.endswith("_dysregulation")]
    al_specs = available_allostatic_load_specs(pooled.columns)
    pooled = compute_allostatic_load(pooled, al_specs, quantile=0.75)
    pooled["global_dysregulation"] = pooled[score_columns].mean(axis=1, skipna=False)
    pooled, cycle_columns = add_cycle_dummies(pooled, "survey_cycle")
    pooled, base_covariates = prepare_step4_covariates(
        pooled,
        include_bmi=False,
        require_smoking=True,
    )

    model_specs = build_survival_model_specs(
        score_columns,
        cycle_columns=cycle_columns,
        include_system_score_model=False,
        base_covariates=base_covariates,
    )

    models = {}
    summaries = []
    for model_name, covariates in model_specs.items():
        model, analysis_df = fit_cox_model(pooled, duration_col, event_col, covariates, penalizer=0.2)
        models[model_name] = (model, analysis_df)
        summary = extract_cox_summary(model, model_name)
        summary.insert(1, "penalizer", 0.2)
        summaries.append(summary)

    comparison = model_comparison_table(models, duration_col, event_col)
    comparison.insert(1, "penalizer", 0.2)
    return (pd.concat(summaries, ignore_index=True), comparison)


def _run_clinical_allostatic_models(
    input_paths: list[Path],
    duration_col: str,
    event_col: str,
    penalizer: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pooled, base_covariates, cycle_columns, score_columns = _prepare_pooled_survival_frame(input_paths)
    clinical_components = load_clinical_allostatic_load_components()
    pooled = compute_configured_allostatic_load(
        pooled,
        clinical_components,
        output_prefix="clinical_allostatic_load",
    )
    pooled["global_dysregulation"] = pooled[score_columns].mean(axis=1, skipna=False)
    model_specs = {
        "pooled_clinical_allostatic_global": [
            *base_covariates,
            "clinical_allostatic_load_fraction",
            "global_dysregulation",
            *cycle_columns,
        ],
        "pooled_clinical_allostatic_global_ari": [
            *base_covariates,
            "clinical_allostatic_load_fraction",
            "global_dysregulation",
            "ari_z",
            *cycle_columns,
        ],
        "pooled_clinical_allostatic_global_classifier_ari": [
            *base_covariates,
            "clinical_allostatic_load_fraction",
            "global_dysregulation",
            "classifier_ari_z",
            *cycle_columns,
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
                "pooled_clinical_allostatic_global",
                "pooled_clinical_allostatic_global_ari",
                "covariance_ari_beyond_clinical_allostatic_global",
            ),
            (
                "pooled_clinical_allostatic_global",
                "pooled_clinical_allostatic_global_classifier_ari",
                "classifier_ari_beyond_clinical_allostatic_global",
            ),
        ],
    )
    return pd.concat(summaries, ignore_index=True), comparison, lrt


def _run_ari_sensitivity_models(
    input_paths: list[Path],
    duration_col: str,
    event_col: str,
    penalizer: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    coefficient_tables = []
    comparison_tables = []
    for input_path in input_paths:
        metadata = parse_ari_sensitivity_name(input_path.name)
        df = pd.read_csv(input_path)
        score_columns = [column for column in df.columns if column.endswith("_dysregulation")]
        al_specs = available_allostatic_load_specs(df.columns)
        df = compute_allostatic_load(df, al_specs, quantile=0.75)
        df["global_dysregulation"] = df[score_columns].mean(axis=1, skipna=False)
        df, base_covariates = prepare_step4_covariates(df, include_bmi=False, require_smoking=True)
        model_specs = {
            "age_sex_allostatic_global_ari": [
                *base_covariates,
                "allostatic_load_fraction",
                "global_dysregulation",
                "ari_z",
            ],
            "age_sex_allostatic_global_classifier_ari": [
                *base_covariates,
                "allostatic_load_fraction",
                "global_dysregulation",
                "classifier_ari_z",
            ],
        }

        models = {}
        summaries = []
        for model_name, covariates in model_specs.items():
            model, analysis_df = fit_cox_model(
                df,
                duration_col,
                event_col,
                covariates,
                penalizer=penalizer,
            )
            models[model_name] = (model, analysis_df)
            summary = extract_cox_summary(model, model_name)
            summary.insert(0, "penalizer", penalizer)
            for key, value in reversed(metadata.items()):
                summary.insert(0, key, value)
            summaries.append(summary)

        comparison = model_comparison_table(models, duration_col, event_col)
        comparison.insert(0, "penalizer", penalizer)
        for key, value in reversed(metadata.items()):
            comparison.insert(0, key, value)
        coefficient_tables.append(pd.concat(summaries, ignore_index=True))
        comparison_tables.append(comparison)

    if not coefficient_tables:
        return pd.DataFrame(), pd.DataFrame()
    return (
        pd.concat(coefficient_tables, ignore_index=True),
        pd.concat(comparison_tables, ignore_index=True),
    )


def _run_pooled_ari_sensitivity_models(
    input_paths: list[Path],
    duration_col: str,
    event_col: str,
    penalizer: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    coefficient_tables = []
    comparison_tables = []
    for (system_score_method, covariance_method), paths in group_ari_sensitivity_paths(input_paths).items():
        pooled_frames = []
        for input_path in paths:
            metadata = parse_ari_sensitivity_name(input_path.name)
            frame = pd.read_csv(input_path)
            frame["survey_cycle"] = metadata["cohort"].replace("continuous_", "").replace("_", "-")
            pooled_frames.append(frame)

        pooled = pd.concat(pooled_frames, ignore_index=True).copy()
        score_columns = [column for column in pooled.columns if column.endswith("_dysregulation")]
        al_specs = available_allostatic_load_specs(pooled.columns)
        pooled = compute_allostatic_load(pooled, al_specs, quantile=0.75)
        pooled["global_dysregulation"] = pooled[score_columns].mean(axis=1, skipna=False)
        pooled, cycle_columns = add_cycle_dummies(pooled, "survey_cycle")
        pooled, base_covariates = prepare_step4_covariates(
            pooled,
            include_bmi=False,
            require_smoking=True,
        )
        model_specs = build_pooled_ari_sensitivity_model_specs(cycle_columns)
        model_specs = {
            name: [
                *base_covariates,
                *[covariate for covariate in covariates if covariate not in ["age", "sex_female"]],
            ]
            for name, covariates in model_specs.items()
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
            summary.insert(0, "penalizer", penalizer)
            summary.insert(0, "covariance_method", covariance_method)
            summary.insert(0, "system_score_method", system_score_method)
            summaries.append(summary)

        comparison = model_comparison_table(models, duration_col, event_col)
        comparison.insert(0, "penalizer", penalizer)
        comparison.insert(0, "covariance_method", covariance_method)
        comparison.insert(0, "system_score_method", system_score_method)
        coefficient_tables.append(pd.concat(summaries, ignore_index=True))
        comparison_tables.append(comparison)

    if not coefficient_tables:
        return pd.DataFrame(), pd.DataFrame()
    return (
        pd.concat(coefficient_tables, ignore_index=True),
        pd.concat(comparison_tables, ignore_index=True),
    )


def _run_pooled_classifier_calibration(
    input_paths: list[Path],
    duration_col: str,
    event_col: str,
    time_horizon: float,
    penalizer: float = 0.2,
) -> pd.DataFrame:
    pooled_frames = []
    for input_path in input_paths:
        cohort = input_path.stem.replace("_ari", "")
        frame = pd.read_csv(input_path)
        frame["survey_cycle"] = cohort.replace("continuous_", "").replace("_", "-")
        pooled_frames.append(frame)

    pooled = pd.concat(pooled_frames, ignore_index=True).copy()
    score_columns = [column for column in pooled.columns if column.endswith("_dysregulation")]
    al_specs = available_allostatic_load_specs(pooled.columns)
    pooled = compute_allostatic_load(pooled, al_specs, quantile=0.75)
    pooled["global_dysregulation"] = pooled[score_columns].mean(axis=1, skipna=False)
    pooled, cycle_columns = add_cycle_dummies(pooled, "survey_cycle")
    pooled, base_covariates = prepare_step4_covariates(
        pooled,
        include_bmi=False,
        require_smoking=True,
    )
    covariates = [
        *base_covariates,
        "allostatic_load_fraction",
        "global_dysregulation",
        "classifier_ari_z",
        *cycle_columns,
    ]
    model, analysis_df = fit_cox_model(
        pooled,
        duration_col,
        event_col,
        covariates,
        penalizer=penalizer,
    )
    return survival_calibration_table(
        model,
        analysis_df,
        duration_col,
        event_col,
        time_horizon=time_horizon,
        n_groups=10,
    )


def _prepare_pooled_survival_frame(
    input_paths: list[Path],
    include_bmi: bool = False,
    exclude_disease: bool = False,
    sex_code: int | None = None,
    add_pooled_weight: bool = False,
) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    pooled_frames = []
    for input_path in input_paths:
        cohort = input_path.stem.replace("_ari", "")
        frame = pd.read_csv(input_path)
        frame["survey_cycle"] = cohort.replace("continuous_", "").replace("_", "-")
        pooled_frames.append(frame)

    pooled = pd.concat(pooled_frames, ignore_index=True).copy()
    if sex_code is not None:
        pooled = pooled.loc[pooled["sex"] == sex_code].copy()
    if exclude_disease:
        if "major_chronic_disease" not in pooled.columns:
            raise ValueError("major_chronic_disease is required for disease-excluded sensitivity")
        pooled = pooled.loc[pooled["major_chronic_disease"] == 0].copy()
    if add_pooled_weight:
        if "mec_exam_weight" not in pooled.columns:
            raise ValueError("mec_exam_weight is required for survey-weighted sensitivity")
        n_cycles = pooled["survey_cycle"].nunique()
        pooled["pooled_mec_exam_weight"] = pooled["mec_exam_weight"] / n_cycles

    score_columns = [column for column in pooled.columns if column.endswith("_dysregulation")]
    al_specs = available_allostatic_load_specs(pooled.columns)
    pooled = compute_allostatic_load(pooled, al_specs, quantile=0.75)
    pooled["global_dysregulation"] = pooled[score_columns].mean(axis=1, skipna=False)
    pooled, cycle_columns = add_cycle_dummies(pooled, "survey_cycle")
    pooled, base_covariates = prepare_step4_covariates(
        pooled,
        include_bmi=include_bmi,
        require_smoking=True,
    )
    return pooled, base_covariates, cycle_columns, score_columns


def _full_classifier_covariates(base_covariates: list[str], cycle_columns: list[str]) -> list[str]:
    return [
        *base_covariates,
        "allostatic_load_fraction",
        "global_dysregulation",
        "classifier_ari_z",
        *cycle_columns,
    ]


def _run_single_classifier_model(
    df: pd.DataFrame,
    duration_col: str,
    event_col: str,
    covariates: list[str],
    model_name: str,
    penalizer: float = 0.2,
    weights_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, object, pd.DataFrame]:
    model, analysis_df = fit_cox_model(
        df,
        duration_col,
        event_col,
        covariates,
        penalizer=penalizer,
        weights_col=weights_col,
    )
    coefficients = extract_cox_summary(model, model_name)
    coefficients.insert(1, "penalizer", penalizer)
    if weights_col is not None:
        coefficients.insert(2, "weights_col", weights_col)
    comparison = model_comparison_table({model_name: (model, analysis_df)}, duration_col, event_col)
    comparison.insert(1, "penalizer", penalizer)
    if weights_col is not None:
        comparison.insert(2, "weights_col", weights_col)
    return coefficients, comparison, model, analysis_df


def _run_pooled_weighted_classifier_model(
    input_paths: list[Path],
    duration_col: str,
    event_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pooled, base_covariates, cycle_columns, _score_columns = _prepare_pooled_survival_frame(
        input_paths,
        add_pooled_weight=True,
    )
    coefficients, comparison, _model, _analysis_df = _run_single_classifier_model(
        pooled,
        duration_col,
        event_col,
        _full_classifier_covariates(base_covariates, cycle_columns),
        model_name="pooled_weighted_allostatic_global_classifier_ari",
        weights_col="pooled_mec_exam_weight",
    )
    return coefficients, comparison


def _run_sex_stratified_classifier_models(
    input_paths: list[Path],
    duration_col: str,
    event_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    coefficient_tables = []
    comparison_tables = []
    for sex_code, sex_label in [(1, "male"), (2, "female")]:
        pooled, base_covariates, cycle_columns, _score_columns = _prepare_pooled_survival_frame(
            input_paths,
            sex_code=sex_code,
        )
        coefficients, comparison, _model, _analysis_df = _run_single_classifier_model(
            pooled,
            duration_col,
            event_col,
            _full_classifier_covariates(base_covariates, cycle_columns),
            model_name="sex_stratified_allostatic_global_classifier_ari",
        )
        coefficients.insert(0, "sex_stratum", sex_label)
        comparison.insert(0, "sex_stratum", sex_label)
        coefficient_tables.append(coefficients)
        comparison_tables.append(comparison)
    return pd.concat(coefficient_tables, ignore_index=True), pd.concat(comparison_tables, ignore_index=True)


def _run_disease_excluded_classifier_model(
    input_paths: list[Path],
    duration_col: str,
    event_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pooled, base_covariates, cycle_columns, _score_columns = _prepare_pooled_survival_frame(
        input_paths,
        exclude_disease=True,
    )
    coefficients, comparison, _model, _analysis_df = _run_single_classifier_model(
        pooled,
        duration_col,
        event_col,
        _full_classifier_covariates(base_covariates, cycle_columns),
        model_name="disease_excluded_allostatic_global_classifier_ari",
    )
    return coefficients, comparison


def _run_bmi_adjusted_classifier_model(
    input_paths: list[Path],
    duration_col: str,
    event_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pooled, base_covariates, cycle_columns, _score_columns = _prepare_pooled_survival_frame(
        input_paths,
        include_bmi=True,
    )
    coefficients, comparison, _model, _analysis_df = _run_single_classifier_model(
        pooled,
        duration_col,
        event_col,
        _full_classifier_covariates(base_covariates, cycle_columns),
        model_name="bmi_adjusted_allostatic_global_classifier_ari",
    )
    return coefficients, comparison


def _run_classifier_idi_nri(
    input_paths: list[Path],
    duration_col: str,
    event_col: str,
    time_horizon: float,
) -> pd.DataFrame:
    pooled, base_covariates, cycle_columns, _score_columns = _prepare_pooled_survival_frame(input_paths)
    reduced_covariates = [
        *base_covariates,
        "allostatic_load_fraction",
        "global_dysregulation",
        *cycle_columns,
    ]
    full_covariates = _full_classifier_covariates(base_covariates, cycle_columns)
    reduced_model, reduced_df = fit_cox_model(
        pooled,
        duration_col,
        event_col,
        reduced_covariates,
        penalizer=0.2,
    )
    full_model, full_df = fit_cox_model(
        pooled,
        duration_col,
        event_col,
        full_covariates,
        penalizer=0.2,
    )
    common_index = reduced_df.index.intersection(full_df.index)
    risk_df = reduced_df.loc[common_index, [duration_col, event_col]].copy()
    reduced_survival = reduced_model.predict_survival_function(
        reduced_df.loc[common_index],
        times=[time_horizon],
    ).T.iloc[:, 0]
    full_survival = full_model.predict_survival_function(
        full_df.loc[common_index],
        times=[time_horizon],
    ).T.iloc[:, 0]
    risk_df["reduced_risk"] = 1 - reduced_survival.to_numpy()
    risk_df["full_risk"] = 1 - full_survival.to_numpy()
    result = exploratory_idi_nri(
        risk_df,
        duration_col=duration_col,
        event_col=event_col,
        reduced_risk_col="reduced_risk",
        full_risk_col="full_risk",
        time_horizon=time_horizon,
    )
    result.insert(0, "full_model", "pooled_allostatic_global_classifier_ari")
    result.insert(0, "reduced_model", "pooled_allostatic_global")
    return result


def _lrt_pairs(prefix: str) -> list[tuple[str, str, str]]:
    return [
        (f"{prefix}_age_only", prefix, "base_covariates_beyond_age"),
        (prefix, f"{prefix}_allostatic", "allostatic_beyond_base"),
        (prefix, f"{prefix}_global", "global_dysregulation_beyond_base"),
        (prefix, f"{prefix}_ari", "covariance_ari_beyond_base"),
        (prefix, f"{prefix}_classifier_ari", "classifier_ari_beyond_base"),
        (
            f"{prefix}_allostatic_global",
            f"{prefix}_allostatic_global_ari",
            "covariance_ari_beyond_allostatic_global",
        ),
        (
            f"{prefix}_allostatic_global",
            f"{prefix}_allostatic_global_classifier_ari",
            "classifier_ari_beyond_allostatic_global",
        ),
    ]


def _threshold_rows(
    cohort: str,
    thresholds: dict[str, float],
    specs,
) -> list[dict]:
    direction_by_column = {spec.column: spec.direction for spec in specs}
    return [
        {
            "cohort": cohort,
            "biomarker": column,
            "direction": direction_by_column[column],
            "threshold": threshold,
        }
        for column, threshold in thresholds.items()
    ]


def _plot_ari_forest(coefficient_table: pd.DataFrame, output_path: Path) -> None:
    ari = coefficient_table.loc[
        coefficient_table["covariate"].isin(["ari_z", "classifier_ari_z"])
    ].copy()
    ari = ari.sort_values("model")
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    y = range(len(ari))
    ax.errorbar(
        ari["hazard_ratio"],
        y,
        xerr=[ari["hazard_ratio"] - ari["ci_lower"], ari["ci_upper"] - ari["hazard_ratio"]],
        fmt="o",
        color="#333333",
        ecolor="#555555",
        capsize=3,
    )
    ax.axvline(1.0, color="#999999", linestyle="--", linewidth=1)
    ax.set_yticks(list(y))
    ax.set_yticklabels(ari["model"])
    ax.set_xlabel("Hazard ratio per 1 SD higher ARI")
    ax.set_title("Age-Rewiring Index variants and all-cause mortality")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def _plot_km_by_quantile(
    df: pd.DataFrame,
    duration_col: str,
    event_col: str,
    ari_column: str,
    output_path: Path,
) -> None:
    from lifelines import KaplanMeierFitter

    km_df = df[[duration_col, event_col, ari_column]].dropna().copy()
    km_df["ari_group"] = make_quantile_groups(km_df[ari_column], q=3, prefix="T")
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for group, group_df in km_df.groupby("ari_group", observed=False):
        fitter = KaplanMeierFitter()
        fitter.fit(group_df[duration_col], event_observed=group_df[event_col], label=str(group))
        fitter.plot_survival_function(ax=ax, ci_show=False, linewidth=2)
    ax.set_xlabel("Follow-up time since examination (months)")
    ax.set_ylabel("Survival probability")
    ax.set_title(f"Kaplan-Meier curves by {ari_column} tertile")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def _plot_calibration(calibration: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    ax.scatter(
        calibration["mean_predicted_risk"],
        calibration["observed_risk"],
        color="#333333",
        s=38,
    )
    upper = max(
        float(calibration["mean_predicted_risk"].max()),
        float(calibration["observed_risk"].max()),
    )
    ax.plot([0, upper], [0, upper], color="#999999", linestyle="--", linewidth=1)
    ax.set_xlabel("Mean predicted 10-year mortality risk")
    ax.set_ylabel("Observed 10-year mortality risk")
    ax.set_title("Pooled classifier ARI Cox calibration")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
