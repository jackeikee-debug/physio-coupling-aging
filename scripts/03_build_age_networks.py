"""Build age-stratified physiological coupling networks."""

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from physio_coupling.networks import (
    build_age_stratified_network_tables,
)
from physio_coupling.system_scores import AGE_STRATUM_ORDER


NETWORK_METHODS = [
    {"method": "partial_correlation", "threshold": 0.05},
    {"method": "graphical_lasso", "threshold": 0.05, "alpha": 0.05},
    {"method": "mutual_information", "threshold": 0.0, "n_neighbors": 3, "top_k": 8},
]


def main() -> None:
    input_paths = sorted(Path("data/processed").glob("*_system_scores.csv"))
    output_table_dir = Path("results/tables")
    output_figure_dir = Path("results/figures")
    sensitivity_table_dir = output_table_dir / "network_sensitivity"
    output_table_dir.mkdir(parents=True, exist_ok=True)
    sensitivity_table_dir.mkdir(parents=True, exist_ok=True)
    output_figure_dir.mkdir(parents=True, exist_ok=True)

    if not input_paths:
        raise SystemExit("No system score files found. Run 02_compute_system_scores.py first.")

    metric_tables = []
    edge_tables = []
    turnover_tables = []
    sensitivity_metric_tables = []
    sensitivity_edge_tables = []
    sensitivity_turnover_tables = []
    first_graphs = None
    first_cohort = None
    for input_path in input_paths:
        cohort = input_path.name.removesuffix("_system_scores.csv")
        df = pd.read_csv(input_path)
        score_columns = [column for column in df.columns if column.endswith("_dysregulation")]
        if not score_columns:
            raise SystemExit(f"No system dysregulation score columns found in {input_path}.")

        result = build_age_stratified_network_tables(
            df,
            score_columns,
            cohort=cohort,
            method="partial_correlation",
            threshold=0.05,
        )
        metric_tables.append(result.metrics)
        edge_tables.append(result.edges)
        turnover_tables.append(result.turnover)
        _plot_age_networks(
            result.graphs,
            output_figure_dir / f"age_stratified_coupling_networks_{cohort}.png",
            title=f"{cohort.replace('_', ' ')} age-stratified coupling networks",
        )
        if first_graphs is None:
            first_graphs = result.graphs
            first_cohort = cohort

        for method_spec in NETWORK_METHODS:
            sensitivity = build_age_stratified_network_tables(
                df,
                score_columns,
                cohort=cohort,
                method=method_spec["method"],
                threshold=method_spec["threshold"],
                alpha=method_spec.get("alpha", 0.05),
                n_neighbors=method_spec.get("n_neighbors", 3),
                top_k=method_spec.get("top_k"),
            )
            sensitivity.metrics.to_csv(
                sensitivity_table_dir / f"{cohort}_{method_spec['method']}_network_metrics.csv",
                index=False,
            )
            sensitivity.edges.to_csv(
                sensitivity_table_dir / f"{cohort}_{method_spec['method']}_network_edges.csv",
                index=False,
            )
            sensitivity.turnover.to_csv(
                sensitivity_table_dir / f"{cohort}_{method_spec['method']}_network_turnover.csv",
                index=False,
            )
            sensitivity_metric_tables.append(sensitivity.metrics)
            sensitivity_edge_tables.append(sensitivity.edges)
            sensitivity_turnover_tables.append(sensitivity.turnover)

    metrics = pd.concat(metric_tables, ignore_index=True)
    edges = pd.concat(edge_tables, ignore_index=True)
    turnover = pd.concat(turnover_tables, ignore_index=True)
    metrics.to_csv(output_table_dir / "age_network_metrics.csv", index=False)
    edges.to_csv(output_table_dir / "age_network_edges.csv", index=False)
    turnover.to_csv(output_table_dir / "age_network_turnover.csv", index=False)
    pd.concat(sensitivity_metric_tables, ignore_index=True).to_csv(
        output_table_dir / "network_sensitivity_metrics.csv",
        index=False,
    )
    pd.concat(sensitivity_edge_tables, ignore_index=True).to_csv(
        output_table_dir / "network_sensitivity_edges.csv",
        index=False,
    )
    pd.concat(sensitivity_turnover_tables, ignore_index=True).to_csv(
        output_table_dir / "network_sensitivity_turnover.csv",
        index=False,
    )
    _plot_turnover_summary(turnover, output_figure_dir / "age_network_turnover_by_cohort.png")

    if first_graphs is not None:
        _plot_age_networks(
            first_graphs,
            output_figure_dir / "age_stratified_coupling_networks.png",
            title=f"{first_cohort.replace('_', ' ')} age-stratified coupling networks",
        )
    print(f"Wrote age-stratified network tables and figures for {len(input_paths)} cohorts.")


def _plot_age_networks(graphs: dict[str, nx.Graph], output_path: Path, title: str) -> None:
    all_nodes = sorted({node for graph in graphs.values() for node in graph.nodes})
    layout_seed = nx.Graph()
    layout_seed.add_nodes_from(all_nodes)
    for graph in graphs.values():
        layout_seed.add_edges_from(graph.edges())
    pos = nx.spring_layout(layout_seed, seed=7)

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, age_stratum in zip(axes.ravel(), AGE_STRATUM_ORDER, strict=True):
        graph = graphs[age_stratum]
        edge_colors = ["#1f77b4" if data["weight"] >= 0 else "#d62728" for _, _, data in graph.edges(data=True)]
        edge_widths = [1.0 + 5.0 * data["abs_weight"] for _, _, data in graph.edges(data=True)]
        labels = {node: node.replace("_dysregulation", "").replace("_", "\n") for node in graph.nodes}
        nx.draw_networkx_nodes(graph, pos, ax=ax, node_color="#f2f2f2", edgecolors="#333333", node_size=1700)
        nx.draw_networkx_edges(graph, pos, ax=ax, edge_color=edge_colors, width=edge_widths, alpha=0.8)
        nx.draw_networkx_labels(graph, pos, labels=labels, ax=ax, font_size=8)
        ax.set_title(f"{age_stratum} (n={graph.graph.get('n_complete')})")
        ax.axis("off")
    fig.suptitle(title, fontsize=16)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def _plot_turnover_summary(turnover: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for cohort, subset in turnover.groupby("cohort", sort=True):
        subset = subset.set_index("comparison").loc[
            ["20-39_to_40-54", "40-54_to_55-69", "55-69_to_70+"]
        ]
        ax.plot(subset.index, subset["edge_turnover"], marker="o", label=cohort.replace("continuous_", ""))
    ax.set_ylabel("Edge turnover")
    ax.set_xlabel("Adjacent age-stratum comparison")
    ax.set_ylim(0, 1.05)
    ax.legend(title="NHANES cycle", frameon=False)
    ax.set_title("Age-related coupling edge turnover across NHANES cycles")
    fig.autofmt_xdate(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
