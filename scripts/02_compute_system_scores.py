"""Compute physiological system dysregulation scores and first age trend figure."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from physio_coupling.biomarkers import load_system_mapping
from physio_coupling.inventory import biomarker_systems_from_mapping
from physio_coupling.system_scores import (
    AGE_STRATUM_ORDER,
    assign_age_strata,
    build_reference_mask,
    compute_system_score_methods,
    compute_system_scores,
    summarize_scores_by_age_stratum,
)


SYSTEM_SCORE_METHODS = [
    "zscore_aggregate",
    "mahalanobis",
    "robust_mahalanobis",
    "pca_first_component",
]


def main() -> None:
    input_paths = sorted(Path("data/interim").glob("*.csv"))
    output_table_path = Path("results/tables/system_score_summary_by_age_stratum.csv")
    output_figure_path = Path("results/figures/system_dysregulation_by_age.png")
    sensitivity_dir = Path("data/processed/system_score_sensitivity")

    mapping = load_system_mapping()
    biomarker_systems = biomarker_systems_from_mapping(mapping)
    summaries = []
    sensitivity_summaries = []
    reference_rows = []
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    sensitivity_dir.mkdir(parents=True, exist_ok=True)
    output_table_path.parent.mkdir(parents=True, exist_ok=True)
    output_figure_path.parent.mkdir(parents=True, exist_ok=True)

    for input_path in input_paths:
        cohort = input_path.stem
        df = pd.read_csv(input_path)
        adults = df.loc[df["age"] >= 20].copy()
        reference_mask = build_reference_mask(
            adults,
            age_column="age",
            age_min=20,
            age_max=39,
            exclusion_columns=_available_reference_exclusions(adults.columns),
        )
        reference_rows.append(
            {
                "cohort": cohort,
                "n_adults": int(len(adults)),
                "n_reference": int(reference_mask.sum()),
                "reference_fraction": float(reference_mask.mean()),
            }
        )
        system_columns = _systems_to_available_columns(biomarker_systems, adults.columns)
        scored = compute_system_scores(adults, system_columns, reference_mask=reference_mask)
        scored["age_stratum"] = assign_age_strata(scored["age"])
        score_columns = [column for column in scored.columns if column.endswith("_dysregulation")]
        summary = summarize_scores_by_age_stratum(scored, score_columns)
        summary.insert(0, "cohort", cohort)
        summaries.append(summary)
        output_data_path = Path("data/processed") / f"{cohort}_system_scores.csv"
        scored.to_csv(output_data_path, index=False)
        print(f"Wrote {output_data_path}")

        method_outputs = compute_system_score_methods(
            adults,
            system_columns,
            reference_mask=reference_mask,
            methods=SYSTEM_SCORE_METHODS,
        )
        for method, method_scored in method_outputs.items():
            method_scored = method_scored.copy()
            method_scored["age_stratum"] = assign_age_strata(method_scored["age"])
            method_score_columns = [
                column for column in method_scored.columns if column.endswith("_dysregulation")
            ]
            method_summary = summarize_scores_by_age_stratum(method_scored, method_score_columns)
            method_summary.insert(0, "method", method)
            method_summary.insert(0, "cohort", cohort)
            sensitivity_summaries.append(method_summary)
            method_output_path = sensitivity_dir / f"{cohort}_{method}_system_scores.csv"
            method_scored.to_csv(method_output_path, index=False)
            print(f"Wrote {method_output_path}")

    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(output_table_path, index=False)
    pd.concat(sensitivity_summaries, ignore_index=True).to_csv(
        output_table_path.parent / "system_score_sensitivity_summary_by_age_stratum.csv",
        index=False,
    )
    pd.DataFrame(reference_rows).to_csv(
        output_table_path.parent / "system_score_reference_groups.csv",
        index=False,
    )
    _plot_system_scores(summary.loc[summary["cohort"] == input_paths[0].stem], output_figure_path)
    print(f"Wrote {output_table_path}")
    print(f"Wrote {output_figure_path}")


def _systems_to_available_columns(
    biomarker_systems: dict[str, str], dataframe_columns: pd.Index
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


def _plot_system_scores(summary: pd.DataFrame, output_path: Path) -> None:
    plot_df = summary.copy()
    plot_df["system"] = plot_df["score"].str.replace("_dysregulation", "", regex=False)
    plot_df["age_stratum"] = pd.Categorical(
        plot_df["age_stratum"], categories=AGE_STRATUM_ORDER, ordered=True
    )

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for system, system_df in plot_df.sort_values("age_stratum").groupby("system"):
        ax.errorbar(
            system_df["age_stratum"].astype(str),
            system_df["mean"],
            yerr=system_df["sem"],
            marker="o",
            linewidth=2,
            capsize=3,
            label=system,
        )
    ax.set_xlabel("Age stratum")
    ax.set_ylabel("Mean system dysregulation score")
    ax.set_title("System dysregulation increases across adult age strata")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="System", frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
