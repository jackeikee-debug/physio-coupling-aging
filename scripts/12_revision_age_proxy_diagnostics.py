"""Run ARI age-proxy diagnostics for major revision."""

from pathlib import Path

import pandas as pd

from physio_coupling.allostatic_load import (
    available_allostatic_load_specs,
    compute_allostatic_load,
)
from physio_coupling.revision_diagnostics import (
    compute_pairwise_correlations,
    residualize_scores_on_age,
    system_dysregulation_columns,
)


ARI_COLUMNS = ["ari_z", "classifier_ari_z"]


def main() -> None:
    input_paths = sorted(Path("data/processed").glob("*_ari.csv"))
    output_table_dir = Path("results/tables")
    output_report_dir = Path("results/reports")
    output_table_dir.mkdir(parents=True, exist_ok=True)
    output_report_dir.mkdir(parents=True, exist_ok=True)

    prepared_frames = []
    correlation_tables = []
    residual_tables = []
    for input_path in input_paths:
        cohort = input_path.stem.replace("_ari", "")
        frame = _prepare_frame(pd.read_csv(input_path, low_memory=False), cohort=cohort)
        prepared_frames.append(frame)
        correlation_tables.append(_correlations_for_frame(frame, cohort=cohort))
        residual_tables.append(_residual_summary_for_frame(frame, cohort=cohort))

    pooled = pd.concat(prepared_frames, ignore_index=True)
    pooled = _refresh_pooled_allostatic_load(pooled)
    correlation_tables.append(_correlations_for_frame(pooled, cohort="pooled"))
    residual_tables.append(_residual_summary_for_frame(pooled, cohort="pooled"))

    correlations = pd.concat(correlation_tables, ignore_index=True)
    residual_summary = pd.concat(residual_tables, ignore_index=True)

    correlations.to_csv(
        output_table_dir / "revision_ari_correlation_diagnostics.csv",
        index=False,
    )
    residual_summary.to_csv(
        output_table_dir / "revision_ari_age_residual_summary.csv",
        index=False,
    )
    _write_report(
        correlations,
        residual_summary,
        output_report_dir / "revision_age_proxy_diagnostics.md",
    )
    print("Wrote revision ARI age-proxy diagnostics.")


def _prepare_frame(df: pd.DataFrame, cohort: str) -> pd.DataFrame:
    result = df.copy()
    result["cohort"] = cohort
    score_columns = _system_score_columns(result)
    result["global_dysregulation"] = result[score_columns].mean(axis=1, skipna=False)
    al_specs = available_allostatic_load_specs(result.columns)
    result = compute_allostatic_load(result, al_specs, quantile=0.75)
    return result


def _refresh_pooled_allostatic_load(df: pd.DataFrame) -> pd.DataFrame:
    result = df.drop(
        columns=[
            column
            for column in df.columns
            if column.endswith("_allostatic_risk")
            or column in ["allostatic_load", "allostatic_load_available", "allostatic_load_fraction"]
        ],
        errors="ignore",
    ).copy()
    al_specs = available_allostatic_load_specs(result.columns)
    return compute_allostatic_load(result, al_specs, quantile=0.75)


def _correlations_for_frame(df: pd.DataFrame, cohort: str) -> pd.DataFrame:
    comparator_columns = [
        "age",
        "allostatic_load_fraction",
        "global_dysregulation",
        *_system_score_columns(df),
    ]
    return compute_pairwise_correlations(
        df,
        score_columns=ARI_COLUMNS,
        comparator_columns=comparator_columns,
        cohort=cohort,
    )


def _residual_summary_for_frame(df: pd.DataFrame, cohort: str) -> pd.DataFrame:
    residuals, summary = residualize_scores_on_age(
        df,
        score_columns=ARI_COLUMNS,
        age_column="age",
        basis="auto",
        degree=3,
    )
    residual_age_correlations = compute_pairwise_correlations(
        pd.concat([df[["age"]], residuals], axis=1),
        score_columns=list(residuals.columns),
        comparator_columns=["age"],
        cohort=cohort,
    )
    summary = summary.copy()
    summary.insert(0, "cohort", cohort)
    summary["age_residual_pearson_r"] = summary["score"].map(
        _correlation_lookup(residual_age_correlations, method="pearson")
    )
    summary["age_residual_spearman_r"] = summary["score"].map(
        _correlation_lookup(residual_age_correlations, method="spearman")
    )
    return summary


def _correlation_lookup(correlations: pd.DataFrame, method: str) -> dict[str, float]:
    rows = correlations.loc[correlations["method"] == method]
    lookup = {}
    for _, row in rows.iterrows():
        score = str(row["score"]).replace("_age_residual", "")
        lookup[score] = float(row["correlation"])
    return lookup


def _system_score_columns(df: pd.DataFrame) -> list[str]:
    return system_dysregulation_columns(df.columns)


def _write_report(
    correlations: pd.DataFrame,
    residual_summary: pd.DataFrame,
    output_path: Path,
) -> None:
    age_rows = correlations.loc[
        (correlations["comparator"] == "age") & (correlations["method"] == "spearman")
    ].copy()
    age_rows["abs_r"] = age_rows["correlation"].abs()
    strongest = age_rows.sort_values("abs_r", ascending=False).head(10)
    pooled_age = age_rows.loc[age_rows["cohort"] == "pooled"].sort_values("score")
    pooled_residual = residual_summary.loc[residual_summary["cohort"] == "pooled"].sort_values("score")

    lines = [
        "# Revision ARI Age-Proxy Diagnostics",
        "",
        "## Purpose",
        "",
        "This report addresses the major-revision concern that ARI may function mainly as a chronological-age proxy or age classifier.",
        "",
        "## Outputs",
        "",
        "- `results/tables/revision_ari_correlation_diagnostics.csv`",
        "- `results/tables/revision_ari_age_residual_summary.csv`",
        "",
        "## Pooled Age Correlations",
        "",
        pooled_age[
            ["score", "method", "n", "correlation", "p"]
        ].to_markdown(index=False, floatfmt=".4g"),
        "",
        "## Pooled Flexible-Age Residualization",
        "",
        pooled_residual[
            [
                "score",
                "basis",
                "n",
                "r_squared_age_model",
                "age_residual_pearson_r",
                "age_residual_spearman_r",
            ]
        ].to_markdown(index=False, floatfmt=".4g"),
        "",
        "## Strongest Spearman Age Associations",
        "",
        strongest[
            ["cohort", "score", "n", "correlation", "p"]
        ].to_markdown(index=False, floatfmt=".4g"),
        "",
        "## Interpretation Boundary",
        "",
        "These diagnostics do not by themselves prove incremental mortality prediction. They provide the required first check for whether covariance ARI and classifier ARI are strongly age-driven. Mortality models using flexible age terms and age-residualized ARI remain required before submission.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
