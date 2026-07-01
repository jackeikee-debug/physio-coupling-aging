"""Compute the covariance-likelihood Age-Rewiring Index."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from physio_coupling.rewiring import (
    classifier_probability_ari,
    compute_ari_table,
    covariance_likelihood_ari,
    estimate_group_covariance,
    standardize_ari,
)
from physio_coupling.system_scores import AGE_STRATUM_ORDER


def main() -> None:
    input_paths = sorted(Path("data/processed").glob("*_system_scores.csv"))
    sensitivity_input_paths = sorted(Path("data/processed/system_score_sensitivity").glob("*_system_scores.csv"))
    output_summary_path = Path("results/tables/ari_summary_by_age_stratum.csv")
    output_figure_path = Path("results/figures/ari_distribution_by_age.png")
    sensitivity_output_dir = Path("data/processed/ari_sensitivity")
    summaries = []
    classifier_summaries = []
    sensitivity_summaries = []
    sensitivity_classifier_summaries = []

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    sensitivity_output_dir.mkdir(parents=True, exist_ok=True)
    output_summary_path.parent.mkdir(parents=True, exist_ok=True)
    output_figure_path.parent.mkdir(parents=True, exist_ok=True)
    for input_path in input_paths:
        cohort = input_path.stem.replace("_system_scores", "")
        output_data_path = Path("data/processed") / f"{cohort}_ari.csv"
        df = pd.read_csv(input_path)
        score_columns = [column for column in df.columns if column.endswith("_dysregulation")]
        if not score_columns:
            continue
        young = df.loc[df["age_stratum"] == "20-39"]
        old = df.loc[df["age_stratum"] == "70+"]
        young_covariance = estimate_group_covariance(young, score_columns, regularization=1e-3)
        old_covariance = estimate_group_covariance(old, score_columns, regularization=1e-3)

        result = df.copy()
        result["ari_raw"] = covariance_likelihood_ari(result[score_columns], young_covariance, old_covariance)
        result["ari_z"] = standardize_ari(result["ari_raw"])
        result["classifier_ari_probability"] = classifier_probability_ari(
            result[score_columns], result["age_stratum"], old_label="70+"
        )
        result["classifier_ari_z"] = standardize_ari(result["classifier_ari_probability"])

        summary = _summarize_ari(result, "ari_z")
        summary.insert(0, "cohort", cohort)
        summaries.append(summary)
        classifier_summary = _summarize_ari(result, "classifier_ari_z")
        classifier_summary.insert(0, "cohort", cohort)
        classifier_summaries.append(classifier_summary)
        result.to_csv(output_data_path, index=False)
        young_covariance.to_csv(f"results/tables/{cohort}_ari_young_covariance.csv")
        old_covariance.to_csv(f"results/tables/{cohort}_ari_old_covariance.csv")
        print(f"Wrote {output_data_path}")

    for input_path in sensitivity_input_paths:
        cohort, system_score_method = _parse_sensitivity_input_name(input_path)
        df = pd.read_csv(input_path)
        score_columns = [column for column in df.columns if column.endswith("_dysregulation")]
        if not score_columns:
            continue
        for covariance_method in ["empirical", "graphical_lasso"]:
            result = compute_ari_table(
                df,
                score_columns,
                system_score_method=system_score_method,
                covariance_method=covariance_method,
            )
            output_data_path = (
                sensitivity_output_dir
                / f"{cohort}_{system_score_method}_{covariance_method}_ari.csv"
            )
            result.to_csv(output_data_path, index=False)

            summary = _summarize_ari(result, "ari_z")
            summary.insert(0, "covariance_method", covariance_method)
            summary.insert(0, "system_score_method", system_score_method)
            summary.insert(0, "cohort", cohort)
            sensitivity_summaries.append(summary)

            classifier_summary = _summarize_ari(result, "classifier_ari_z")
            classifier_summary.insert(0, "covariance_method", covariance_method)
            classifier_summary.insert(0, "system_score_method", system_score_method)
            classifier_summary.insert(0, "cohort", cohort)
            sensitivity_classifier_summaries.append(classifier_summary)
            print(f"Wrote {output_data_path}")

    summary = pd.concat(summaries, ignore_index=True)
    classifier_summary = pd.concat(classifier_summaries, ignore_index=True)
    summary.to_csv(output_summary_path, index=False)
    classifier_summary.to_csv("results/tables/classifier_ari_summary_by_age_stratum.csv", index=False)
    if sensitivity_summaries:
        pd.concat(sensitivity_summaries, ignore_index=True).to_csv(
            "results/tables/ari_sensitivity_summary_by_age_stratum.csv",
            index=False,
        )
        pd.concat(sensitivity_classifier_summaries, ignore_index=True).to_csv(
            "results/tables/classifier_ari_sensitivity_summary_by_age_stratum.csv",
            index=False,
        )
    _plot_ari_by_age(summary.loc[summary["cohort"] == input_paths[0].stem.replace("_system_scores", "")], output_figure_path)
    _plot_ari_by_age(
        classifier_summary.loc[classifier_summary["cohort"] == input_paths[0].stem.replace("_system_scores", "")],
        Path("results/figures/classifier_ari_distribution_by_age.png"),
        ylabel="Classifier Age-Rewiring Index (z-score)",
        title="Classifier ARI shifts across adult age strata",
    )

    print(f"Wrote {output_summary_path}")
    print(f"Wrote {output_figure_path}")


def _parse_sensitivity_input_name(input_path: Path) -> tuple[str, str]:
    stem = input_path.name.removesuffix("_system_scores.csv")
    parts = stem.split("_")
    if len(parts) >= 4 and parts[0] == "continuous":
        cohort = "_".join(parts[:3])
        system_score_method = "_".join(parts[3:])
        return cohort, system_score_method
    if len(parts) >= 2 and parts[0] == "nhanes3":
        cohort = "nhanes3"
        system_score_method = "_".join(parts[1:])
        return cohort, system_score_method
    else:
        raise ValueError(f"Cannot parse system-score sensitivity file name: {input_path.name}")


def _summarize_ari(df: pd.DataFrame, column: str) -> pd.DataFrame:
    grouped = df.groupby("age_stratum", observed=False)[column]
    summary = grouped.agg(["count", "mean", "std", "median"]).reset_index()
    summary["sem"] = summary["std"] / (summary["count"] ** 0.5)
    return summary.rename(columns={"count": "n"})


def _plot_ari_by_age(
    summary: pd.DataFrame,
    output_path: Path,
    ylabel: str = "Age-Rewiring Index (z-score)",
    title: str = "Age-Rewiring Index shifts across adult age strata",
) -> None:
    plot_df = summary.copy()
    plot_df["age_stratum"] = pd.Categorical(
        plot_df["age_stratum"], categories=AGE_STRATUM_ORDER, ordered=True
    )
    plot_df = plot_df.sort_values("age_stratum")

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.errorbar(
        plot_df["age_stratum"].astype(str),
        plot_df["mean"],
        yerr=plot_df["sem"],
        marker="o",
        linewidth=2.5,
        capsize=4,
        color="#333333",
    )
    ax.axhline(0, color="#999999", linewidth=1, linestyle="--")
    ax.set_xlabel("Age stratum")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
