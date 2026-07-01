import networkx as nx
import pandas as pd
import pytest

from physio_coupling.networks import (
    bootstrap_age_network_metrics,
    build_age_stratified_network_tables,
    build_graphical_lasso_network,
    build_mutual_information_network,
    build_partial_correlation_network,
    compare_networks_between_age_groups,
    compute_edge_turnover,
    permutation_age_network_metric_ranges,
    compute_network_metrics,
)


def test_build_partial_correlation_network_adds_weighted_system_edges():
    df = pd.DataFrame(
        {
            "a": [1, 2, 3, 4, 5, 6],
            "b": [1, 2, 3, 4, 5, 7],
            "c": [6, 5, 4, 3, 2, 1],
        }
    )

    graph = build_partial_correlation_network(df, ["a", "b", "c"], threshold=0.0)

    assert set(graph.nodes) == {"a", "b", "c"}
    assert graph.number_of_edges() == 3
    assert all("weight" in data for _, _, data in graph.edges(data=True))
    assert all("abs_weight" in data for _, _, data in graph.edges(data=True))


def test_build_partial_correlation_network_applies_absolute_threshold():
    df = pd.DataFrame(
        {
            "a": [1, 2, 3, 4, 5, 6, 7, 8],
            "b": [1, 2, 3, 4, 5, 6, 7, 9],
            "c": [2, 1, 2, 1, 2, 1, 2, 1],
        }
    )

    graph = build_partial_correlation_network(df, ["a", "b", "c"], threshold=0.95)

    assert graph.number_of_edges() < 3


def test_compute_network_metrics_reports_density_strength_and_hub():
    graph = nx.Graph()
    graph.add_edge("a", "b", weight=0.5, abs_weight=0.5)
    graph.add_edge("b", "c", weight=-0.25, abs_weight=0.25)

    metrics = compute_network_metrics(graph)

    assert metrics["n_nodes"] == 3
    assert metrics["n_edges"] == 2
    assert metrics["density"] == pytest.approx(2 / 3)
    assert metrics["global_strength"] == pytest.approx(0.75)
    assert metrics["dominant_hub"] == "b"
    assert "degree_centralization" in metrics
    assert "average_path_length" in metrics
    assert "modularity" in metrics


def test_build_graphical_lasso_network_adds_weighted_edges():
    df = pd.DataFrame(
        {
            "a": [1, 2, 3, 4, 5, 6, 7, 8],
            "b": [1, 2, 3, 4, 6, 6, 8, 8],
            "c": [8, 7, 6, 5, 4, 3, 2, 1],
        }
    )

    graph = build_graphical_lasso_network(df, ["a", "b", "c"], alpha=0.01, threshold=0.0)

    assert set(graph.nodes) == {"a", "b", "c"}
    assert graph.number_of_edges() == 3
    assert all("weight" in data for _, _, data in graph.edges(data=True))
    assert graph.graph["method"] == "graphical_lasso"


def test_build_mutual_information_network_adds_nonnegative_weighted_edges():
    df = pd.DataFrame(
        {
            "a": [1, 2, 3, 4, 5, 6, 7, 8],
            "b": [1, 2, 4, 4, 5, 7, 7, 9],
            "c": [2, 1, 2, 1, 2, 1, 2, 1],
        }
    )

    graph = build_mutual_information_network(df, ["a", "b", "c"], threshold=0.0)

    assert set(graph.nodes) == {"a", "b", "c"}
    assert graph.number_of_edges() == 3
    assert all(data["weight"] >= 0 for _, _, data in graph.edges(data=True))
    assert graph.graph["method"] == "mutual_information"


def test_build_mutual_information_network_can_keep_top_edges_only():
    df = pd.DataFrame(
        {
            "a": [1, 2, 3, 4, 5, 6, 7, 8],
            "b": [1, 2, 4, 4, 5, 7, 7, 9],
            "c": [2, 1, 2, 1, 2, 1, 2, 1],
        }
    )

    graph = build_mutual_information_network(df, ["a", "b", "c"], threshold=0.0, top_k=1)

    assert graph.number_of_edges() == 1
    assert graph.graph["top_k"] == 1


def test_compute_edge_turnover_uses_symmetric_difference_over_union():
    graph_a = nx.Graph()
    graph_a.add_edges_from([("a", "b"), ("b", "c")])
    graph_b = nx.Graph()
    graph_b.add_edges_from([("a", "b"), ("a", "c")])

    assert compute_edge_turnover(graph_a, graph_b) == pytest.approx(2 / 3)


def test_compare_networks_between_age_groups_includes_turnover_and_strength_delta():
    young = nx.Graph()
    young.add_edge("a", "b", weight=0.5, abs_weight=0.5)
    old = nx.Graph()
    old.add_edge("a", "c", weight=0.8, abs_weight=0.8)

    result = compare_networks_between_age_groups(young, old)

    assert result["edge_turnover"] == 1.0
    assert result["global_strength_delta"] == pytest.approx(0.3)


def test_build_age_stratified_network_tables_adds_cohort_to_outputs():
    rows = []
    for age_stratum in ["20-39", "40-54", "55-69", "70+"]:
        for i in range(8):
            rows.append(
                {
                    "age_stratum": age_stratum,
                    "cardiometabolic_dysregulation": i,
                    "renal_dysregulation": i + 0.2,
                    "immune_inflammatory_dysregulation": 8 - i,
                }
            )
    df = pd.DataFrame(rows)

    result = build_age_stratified_network_tables(
        df,
        [
            "cardiometabolic_dysregulation",
            "renal_dysregulation",
            "immune_inflammatory_dysregulation",
        ],
        cohort="continuous_test",
        threshold=0.0,
    )

    assert set(result.metrics["cohort"]) == {"continuous_test"}
    assert set(result.edges["cohort"]) == {"continuous_test"}
    assert set(result.turnover["cohort"]) == {"continuous_test"}
    assert result.metrics["age_stratum"].tolist() == ["20-39", "40-54", "55-69", "70+"]
    assert result.turnover["comparison"].tolist() == ["20-39_to_40-54", "40-54_to_55-69", "55-69_to_70+"]


def test_build_age_stratified_network_tables_records_network_method():
    rows = []
    for age_stratum in ["20-39", "40-54", "55-69", "70+"]:
        for i in range(8):
            rows.append(
                {
                    "age_stratum": age_stratum,
                    "a_dysregulation": i,
                    "b_dysregulation": i + (i % 2),
                    "c_dysregulation": 8 - i,
                }
            )
    df = pd.DataFrame(rows)

    result = build_age_stratified_network_tables(
        df,
        ["a_dysregulation", "b_dysregulation", "c_dysregulation"],
        cohort="continuous_test",
        method="graphical_lasso",
        threshold=0.0,
        alpha=0.01,
    )

    assert set(result.metrics["network_method"]) == {"graphical_lasso"}
    assert set(result.edges["network_method"]) == {"graphical_lasso"}
    assert set(result.turnover["network_method"]) == {"graphical_lasso"}


def test_build_age_stratified_network_tables_supports_mutual_information_method():
    rows = []
    for age_stratum in ["20-39", "40-54", "55-69", "70+"]:
        for i in range(8):
            rows.append(
                {
                    "age_stratum": age_stratum,
                    "a_dysregulation": i,
                    "b_dysregulation": i + (i % 2),
                    "c_dysregulation": 8 - i,
                }
            )
    df = pd.DataFrame(rows)

    result = build_age_stratified_network_tables(
        df,
        ["a_dysregulation", "b_dysregulation", "c_dysregulation"],
        cohort="continuous_test",
        method="mutual_information",
        threshold=0.0,
    )

    assert set(result.metrics["network_method"]) == {"mutual_information"}
    assert set(result.edges["network_method"]) == {"mutual_information"}
    assert set(result.turnover["network_method"]) == {"mutual_information"}


def test_bootstrap_age_network_metrics_returns_confidence_intervals():
    rows = []
    for age_stratum in ["20-39", "40-54", "55-69", "70+"]:
        for i in range(10):
            rows.append(
                {
                    "age_stratum": age_stratum,
                    "a_dysregulation": i,
                    "b_dysregulation": i + (i % 3),
                    "c_dysregulation": 10 - i,
                }
            )
    df = pd.DataFrame(rows)

    result = bootstrap_age_network_metrics(
        df,
        ["a_dysregulation", "b_dysregulation", "c_dysregulation"],
        n_bootstrap=5,
        random_state=11,
        threshold=0.0,
    )

    assert {"age_stratum", "metric", "estimate", "ci_lower", "ci_upper", "n_bootstrap"}.issubset(result.columns)
    assert set(result["age_stratum"]) == {"20-39", "40-54", "55-69", "70+"}
    assert result["n_bootstrap"].eq(5).all()
    assert (result["ci_lower"] <= result["ci_upper"]).all()


def test_permutation_age_network_metric_ranges_returns_empirical_p_values():
    rows = []
    for age_stratum, offset in [("20-39", 0), ("40-54", 1), ("55-69", 2), ("70+", 3)]:
        for i in range(10):
            rows.append(
                {
                    "age_stratum": age_stratum,
                    "a_dysregulation": i + offset,
                    "b_dysregulation": i * (1 + offset),
                    "c_dysregulation": 10 - i,
                }
            )
    df = pd.DataFrame(rows)

    result = permutation_age_network_metric_ranges(
        df,
        ["a_dysregulation", "b_dysregulation", "c_dysregulation"],
        metrics=["global_strength"],
        n_permutations=5,
        random_state=11,
        threshold=0.0,
    )

    assert result.loc[0, "metric"] == "global_strength"
    assert result.loc[0, "n_permutations"] == 5
    assert 0 <= result.loc[0, "empirical_p"] <= 1
    assert result.loc[0, "observed_range"] >= 0
