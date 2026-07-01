"""Run bootstrap and permutation stability checks for age networks."""

from pathlib import Path

import pandas as pd

from physio_coupling.networks import (
    bootstrap_age_network_metrics,
    permutation_age_network_metric_ranges,
)
from physio_coupling.revision_diagnostics import system_dysregulation_columns


BOOTSTRAP_REPLICATES = 100
PERMUTATION_REPLICATES = 100
NETWORK_METRICS = [
    "density",
    "global_strength",
    "average_clustering",
    "degree_centralization",
]


def main() -> None:
    input_paths = sorted(Path("data/processed").glob("*_system_scores.csv"))
    output_table_dir = Path("results/tables")
    output_report_dir = Path("results/reports")
    output_table_dir.mkdir(parents=True, exist_ok=True)
    output_report_dir.mkdir(parents=True, exist_ok=True)

    bootstrap_tables = []
    permutation_tables = []
    for input_path in input_paths:
        cohort = input_path.name.removesuffix("_system_scores.csv")
        df = pd.read_csv(input_path, low_memory=False)
        score_columns = system_dysregulation_columns(df.columns)
        bootstrap = bootstrap_age_network_metrics(
            df,
            score_columns,
            n_bootstrap=BOOTSTRAP_REPLICATES,
            random_state=7,
            threshold=0.05,
            metrics=NETWORK_METRICS,
        )
        bootstrap.insert(0, "cohort", cohort)
        permutation = permutation_age_network_metric_ranges(
            df,
            score_columns,
            metrics=NETWORK_METRICS,
            n_permutations=PERMUTATION_REPLICATES,
            random_state=7,
            threshold=0.05,
        )
        permutation.insert(0, "cohort", cohort)
        bootstrap_tables.append(bootstrap)
        permutation_tables.append(permutation)

    bootstrap_results = pd.concat(bootstrap_tables, ignore_index=True)
    permutation_results = pd.concat(permutation_tables, ignore_index=True)
    bootstrap_results.to_csv(
        output_table_dir / "revision_network_bootstrap_metrics.csv",
        index=False,
    )
    permutation_results.to_csv(
        output_table_dir / "revision_network_age_permutation_tests.csv",
        index=False,
    )
    _write_report(
        bootstrap_results,
        permutation_results,
        output_report_dir / "revision_network_stability.md",
    )
    print("Wrote revision network stability outputs.")


def _write_report(
    bootstrap: pd.DataFrame,
    permutation: pd.DataFrame,
    output_path: Path,
) -> None:
    strength = bootstrap.loc[bootstrap["metric"] == "global_strength"].copy()
    significant = permutation.loc[permutation["empirical_p"] <= 0.05].copy()
    lines = [
        "# Revision Network Stability",
        "",
        "## Purpose",
        "",
        "This report quantifies uncertainty in six-node age-stratified coupling networks using bootstrap confidence intervals and age-label permutation tests.",
        "",
        "## Outputs",
        "",
        "- `results/tables/revision_network_bootstrap_metrics.csv`",
        "- `results/tables/revision_network_age_permutation_tests.csv`",
        "",
        "## Bootstrap Global Strength",
        "",
        strength[
            ["cohort", "age_stratum", "estimate", "ci_lower", "ci_upper", "n_complete", "n_bootstrap"]
        ].to_markdown(index=False, floatfmt=".4g"),
        "",
        "## Age-Label Permutation Tests",
        "",
        permutation[
            [
                "cohort",
                "metric",
                "observed_range",
                "null_mean_range",
                "null_ci_lower",
                "null_ci_upper",
                "empirical_p",
                "n_permutations",
            ]
        ].to_markdown(index=False, floatfmt=".4g"),
        "",
        "## Significant Metric Ranges at p <= 0.05",
        "",
        (
            "No permutation tests reached p <= 0.05."
            if significant.empty
            else significant[
                ["cohort", "metric", "observed_range", "empirical_p"]
            ].to_markdown(index=False, floatfmt=".4g")
        ),
        "",
        "## Interpretation Boundary",
        "",
        "These checks support descriptive uncertainty reporting for six-node networks. They do not by themselves establish mechanistic rewiring; manuscript language should remain conservative and refer to age-stratified differences in coupling architecture.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
