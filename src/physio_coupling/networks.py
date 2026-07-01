"""Age-stratified physiological coupling network construction."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import networkx as nx
import pandas as pd

from physio_coupling.system_scores import AGE_STRATUM_ORDER
from physio_coupling.utils import ensure_columns


@dataclass(frozen=True)
class AgeNetworkTables:
    """Container for age-stratified coupling network outputs."""

    graphs: dict[str, nx.Graph]
    metrics: pd.DataFrame
    edges: pd.DataFrame
    turnover: pd.DataFrame


def build_partial_correlation_network(
    df: pd.DataFrame,
    columns: list[str],
    threshold: float = 0.05,
) -> nx.Graph:
    """Placeholder for a partial-correlation system coupling network."""
    ensure_columns(df.columns, columns)
    complete = df[columns].dropna().astype(float)
    if len(complete) < len(columns) + 2:
        raise ValueError("Not enough complete rows to estimate a partial-correlation network")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")

    covariance = complete.cov().to_numpy()
    precision = np.linalg.pinv(covariance)
    diagonal = np.diag(precision)
    denominator = np.sqrt(np.outer(diagonal, diagonal))
    partial = -precision / denominator
    np.fill_diagonal(partial, 1.0)

    graph = nx.Graph()
    graph.add_nodes_from(columns)
    for i, source in enumerate(columns):
        for j in range(i + 1, len(columns)):
            target = columns[j]
            weight = float(partial[i, j])
            if abs(weight) >= threshold:
                graph.add_edge(source, target, weight=weight, abs_weight=abs(weight))
    graph.graph["n_complete"] = int(len(complete))
    graph.graph["threshold"] = threshold
    graph.graph["method"] = "partial_correlation"
    return graph


def build_graphical_lasso_network(
    df: pd.DataFrame,
    columns: list[str],
    alpha: float = 0.05,
    threshold: float = 0.05,
) -> nx.Graph:
    """Build a sparse partial-correlation network using graphical lasso."""
    import warnings

    from sklearn.covariance import GraphicalLasso
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.preprocessing import StandardScaler

    ensure_columns(df.columns, columns)
    complete = df[columns].dropna().astype(float)
    if len(complete) < len(columns) + 2:
        raise ValueError("Not enough complete rows to estimate a graphical lasso network")
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")

    scaled = StandardScaler().fit_transform(complete.to_numpy())
    model = None
    fitted_alpha = alpha
    for candidate_alpha in [alpha, alpha * 10, alpha * 100]:
        candidate = GraphicalLasso(alpha=candidate_alpha, max_iter=1000)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                candidate.fit(scaled)
            model = candidate
            fitted_alpha = candidate_alpha
            break
        except FloatingPointError:
            continue
    if model is None:
        raise ValueError("Graphical lasso failed to converge for this dataset")
    precision = model.precision_
    diagonal = np.diag(precision)
    denominator = np.sqrt(np.outer(diagonal, diagonal))
    partial = -precision / denominator
    np.fill_diagonal(partial, 1.0)

    graph = nx.Graph()
    graph.add_nodes_from(columns)
    for i, source in enumerate(columns):
        for j in range(i + 1, len(columns)):
            target = columns[j]
            weight = float(partial[i, j])
            if abs(weight) >= threshold:
                graph.add_edge(source, target, weight=weight, abs_weight=abs(weight))
    graph.graph["n_complete"] = int(len(complete))
    graph.graph["alpha"] = fitted_alpha
    graph.graph["threshold"] = threshold
    graph.graph["method"] = "graphical_lasso"
    return graph


def build_mutual_information_network(
    df: pd.DataFrame,
    columns: list[str],
    threshold: float = 0.0,
    n_neighbors: int = 3,
    top_k: int | None = None,
) -> nx.Graph:
    """Build an undirected network from pairwise mutual information."""
    from sklearn.feature_selection import mutual_info_regression
    from sklearn.preprocessing import StandardScaler

    ensure_columns(df.columns, columns)
    complete = df[columns].dropna().astype(float)
    if len(complete) < max(len(columns) + 2, n_neighbors + 1):
        raise ValueError("Not enough complete rows to estimate a mutual-information network")
    if not 0 <= threshold:
        raise ValueError("threshold must be nonnegative")
    if n_neighbors < 1:
        raise ValueError("n_neighbors must be positive")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be positive when provided")

    scaled = pd.DataFrame(
        StandardScaler().fit_transform(complete.to_numpy()),
        columns=columns,
        index=complete.index,
    )
    graph = nx.Graph()
    graph.add_nodes_from(columns)
    candidate_edges = []
    for i, source in enumerate(columns):
        for j in range(i + 1, len(columns)):
            target = columns[j]
            source_to_target = mutual_info_regression(
                scaled[[source]],
                scaled[target],
                n_neighbors=n_neighbors,
                random_state=7,
            )[0]
            target_to_source = mutual_info_regression(
                scaled[[target]],
                scaled[source],
                n_neighbors=n_neighbors,
                random_state=7,
            )[0]
            weight = float((source_to_target + target_to_source) / 2)
            if weight >= threshold:
                candidate_edges.append((source, target, weight))
    if top_k is not None:
        candidate_edges = sorted(candidate_edges, key=lambda edge: edge[2], reverse=True)[:top_k]
    for source, target, weight in candidate_edges:
        graph.add_edge(source, target, weight=weight, abs_weight=weight)
    graph.graph["n_complete"] = int(len(complete))
    graph.graph["threshold"] = threshold
    graph.graph["n_neighbors"] = n_neighbors
    graph.graph["top_k"] = top_k
    graph.graph["method"] = "mutual_information"
    return graph


def compute_network_metrics(graph: nx.Graph) -> dict[str, float]:
    """Placeholder for network summary metrics."""
    n_nodes = graph.number_of_nodes()
    n_edges = graph.number_of_edges()
    strengths = dict(graph.degree(weight="abs_weight"))
    dominant_hub = max(strengths, key=strengths.get) if strengths else None
    global_strength = float(sum(data.get("abs_weight", 1.0) for _, _, data in graph.edges(data=True)))
    metrics = {
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "density": nx.density(graph) if n_nodes > 1 else 0.0,
        "global_strength": global_strength,
        "average_clustering": nx.average_clustering(graph, weight="abs_weight") if n_nodes else 0.0,
        "average_path_length": _average_path_length_largest_component(graph),
        "degree_centralization": _degree_centralization(graph),
        "modularity": _modularity(graph),
        "dominant_hub": dominant_hub,
        "dominant_hub_strength": float(strengths[dominant_hub]) if dominant_hub else 0.0,
    }
    return metrics


def compare_networks_between_age_groups(young_graph: nx.Graph, old_graph: nx.Graph) -> dict[str, float]:
    """Placeholder for comparing two age-stratified networks."""
    young_metrics = compute_network_metrics(young_graph)
    old_metrics = compute_network_metrics(old_graph)
    return {
        "edge_turnover": compute_edge_turnover(young_graph, old_graph),
        "density_delta": old_metrics["density"] - young_metrics["density"],
        "global_strength_delta": old_metrics["global_strength"] - young_metrics["global_strength"],
        "n_edges_delta": old_metrics["n_edges"] - young_metrics["n_edges"],
    }


def build_age_stratified_network_tables(
    df: pd.DataFrame,
    score_columns: list[str],
    cohort: str | None = None,
    threshold: float = 0.05,
    method: str = "partial_correlation",
    alpha: float = 0.05,
    n_neighbors: int = 3,
    top_k: int | None = None,
) -> AgeNetworkTables:
    """Build age-stratified network graphs and tidy output tables."""
    ensure_columns(df.columns, ["age_stratum", *score_columns])

    graphs = {}
    edge_rows = []
    metric_rows = []
    for age_stratum in AGE_STRATUM_ORDER:
        subset = df.loc[df["age_stratum"] == age_stratum]
        graph = _build_network_by_method(
            subset,
            score_columns,
            method=method,
            threshold=threshold,
            alpha=alpha,
            n_neighbors=n_neighbors,
            top_k=top_k,
        )
        graphs[age_stratum] = graph

        metric = compute_network_metrics(graph)
        metric["age_stratum"] = age_stratum
        metric["n_complete"] = graph.graph.get("n_complete")
        metric["network_method"] = graph.graph.get("method", method)
        if cohort is not None:
            metric["cohort"] = cohort
        metric_rows.append(metric)

        for source, target, data in graph.edges(data=True):
            row = {
                "age_stratum": age_stratum,
                "source": source,
                "target": target,
                "weight": data["weight"],
                "abs_weight": data["abs_weight"],
                "network_method": graph.graph.get("method", method),
            }
            if cohort is not None:
                row["cohort"] = cohort
            edge_rows.append(row)

    comparison_rows = []
    for younger, older in pairwise(AGE_STRATUM_ORDER):
        comparison = compare_networks_between_age_groups(graphs[younger], graphs[older])
        comparison["comparison"] = f"{younger}_to_{older}"
        comparison["network_method"] = method
        if cohort is not None:
            comparison["cohort"] = cohort
        comparison_rows.append(comparison)

    return AgeNetworkTables(
        graphs=graphs,
        metrics=pd.DataFrame(metric_rows),
        edges=pd.DataFrame(edge_rows),
        turnover=pd.DataFrame(comparison_rows),
    )


def bootstrap_age_network_metrics(
    df: pd.DataFrame,
    score_columns: list[str],
    n_bootstrap: int = 100,
    random_state: int = 7,
    threshold: float = 0.05,
    metrics: list[str] | None = None,
) -> pd.DataFrame:
    """Bootstrap age-stratified partial-correlation network metrics."""
    ensure_columns(df.columns, ["age_stratum", *score_columns])
    metrics = [
        "density",
        "global_strength",
        "average_clustering",
        "degree_centralization",
    ] if metrics is None else metrics
    rng = np.random.default_rng(random_state)
    rows = []
    for age_stratum in AGE_STRATUM_ORDER:
        subset = df.loc[df["age_stratum"] == age_stratum, score_columns].dropna()
        if len(subset) < len(score_columns) + 2:
            continue
        observed_graph = build_partial_correlation_network(subset, score_columns, threshold=threshold)
        observed_metrics = compute_network_metrics(observed_graph)
        boot_values = {metric: [] for metric in metrics}
        for _ in range(n_bootstrap):
            sample_index = rng.choice(subset.index.to_numpy(), size=len(subset), replace=True)
            sample = subset.loc[sample_index].reset_index(drop=True)
            try:
                graph = build_partial_correlation_network(sample, score_columns, threshold=threshold)
            except ValueError:
                continue
            sample_metrics = compute_network_metrics(graph)
            for metric in metrics:
                boot_values[metric].append(float(sample_metrics[metric]))
        for metric in metrics:
            values = np.asarray(boot_values[metric], dtype=float)
            if len(values) == 0:
                ci_lower = np.nan
                ci_upper = np.nan
            else:
                ci_lower, ci_upper = np.quantile(values, [0.025, 0.975])
            rows.append(
                {
                    "age_stratum": age_stratum,
                    "metric": metric,
                    "estimate": float(observed_metrics[metric]),
                    "ci_lower": float(ci_lower) if not np.isnan(ci_lower) else np.nan,
                    "ci_upper": float(ci_upper) if not np.isnan(ci_upper) else np.nan,
                    "n_complete": int(len(subset)),
                    "n_bootstrap": int(len(values)),
                }
            )
    return pd.DataFrame(rows)


def permutation_age_network_metric_ranges(
    df: pd.DataFrame,
    score_columns: list[str],
    metrics: list[str] | None = None,
    n_permutations: int = 100,
    random_state: int = 7,
    threshold: float = 0.05,
) -> pd.DataFrame:
    """Permutation test for age-stratum ranges in network metrics."""
    ensure_columns(df.columns, ["age_stratum", *score_columns])
    metrics = ["density", "global_strength"] if metrics is None else metrics
    observed = build_age_stratified_network_tables(
        df,
        score_columns,
        threshold=threshold,
        method="partial_correlation",
    ).metrics
    rng = np.random.default_rng(random_state)
    null_ranges = {metric: [] for metric in metrics}
    complete = df[["age_stratum", *score_columns]].dropna().copy()
    for _ in range(n_permutations):
        permuted = complete.copy()
        permuted["age_stratum"] = rng.permutation(permuted["age_stratum"].to_numpy())
        try:
            permuted_metrics = build_age_stratified_network_tables(
                permuted,
                score_columns,
                threshold=threshold,
                method="partial_correlation",
            ).metrics
        except ValueError:
            continue
        for metric in metrics:
            null_ranges[metric].append(_metric_range(permuted_metrics, metric))

    rows = []
    for metric in metrics:
        observed_range = _metric_range(observed, metric)
        null = np.asarray(null_ranges[metric], dtype=float)
        if len(null) == 0:
            empirical_p = np.nan
            null_mean = np.nan
            null_ci_lower = np.nan
            null_ci_upper = np.nan
        else:
            empirical_p = (np.sum(null >= observed_range) + 1) / (len(null) + 1)
            null_mean = float(np.mean(null))
            null_ci_lower, null_ci_upper = np.quantile(null, [0.025, 0.975])
        rows.append(
            {
                "metric": metric,
                "observed_range": float(observed_range),
                "null_mean_range": null_mean,
                "null_ci_lower": float(null_ci_lower) if not np.isnan(null_ci_lower) else np.nan,
                "null_ci_upper": float(null_ci_upper) if not np.isnan(null_ci_upper) else np.nan,
                "empirical_p": float(empirical_p) if not np.isnan(empirical_p) else np.nan,
                "n_permutations": int(len(null)),
            }
        )
    return pd.DataFrame(rows)


def _metric_range(metrics_df: pd.DataFrame, metric: str) -> float:
    values = pd.to_numeric(metrics_df[metric], errors="coerce").dropna()
    if values.empty:
        return 0.0
    return float(values.max() - values.min())


def _build_network_by_method(
    df: pd.DataFrame,
    score_columns: list[str],
    method: str,
    threshold: float,
    alpha: float,
    n_neighbors: int,
    top_k: int | None,
) -> nx.Graph:
    if method == "partial_correlation":
        return build_partial_correlation_network(df, score_columns, threshold=threshold)
    if method == "graphical_lasso":
        return build_graphical_lasso_network(df, score_columns, alpha=alpha, threshold=threshold)
    if method == "mutual_information":
        return build_mutual_information_network(
            df,
            score_columns,
            threshold=threshold,
            n_neighbors=n_neighbors,
            top_k=top_k,
        )
    raise ValueError(f"Unsupported network method: {method}")


def compute_edge_turnover(graph_a: nx.Graph, graph_b: nx.Graph) -> float:
    """Placeholder for edge turnover between two graphs."""
    edges_a = _normalized_edges(graph_a)
    edges_b = _normalized_edges(graph_b)
    union = edges_a | edges_b
    if not union:
        return 0.0
    return len(edges_a ^ edges_b) / len(union)


def _normalized_edges(graph: nx.Graph) -> set[tuple[str, str]]:
    return {tuple(sorted((str(source), str(target)))) for source, target in graph.edges()}


def _degree_centralization(graph: nx.Graph) -> float:
    n_nodes = graph.number_of_nodes()
    if n_nodes <= 2:
        return 0.0
    degrees = dict(graph.degree())
    max_degree = max(degrees.values()) if degrees else 0
    numerator = sum(max_degree - degree for degree in degrees.values())
    denominator = (n_nodes - 1) * (n_nodes - 2)
    return float(numerator / denominator) if denominator else 0.0


def _average_path_length_largest_component(graph: nx.Graph) -> float:
    if graph.number_of_nodes() < 2 or graph.number_of_edges() == 0:
        return 0.0
    if nx.is_connected(graph):
        return float(nx.average_shortest_path_length(graph))
    largest_nodes = max(nx.connected_components(graph), key=len)
    subgraph = graph.subgraph(largest_nodes)
    if subgraph.number_of_nodes() < 2:
        return 0.0
    return float(nx.average_shortest_path_length(subgraph))


def _modularity(graph: nx.Graph) -> float:
    if graph.number_of_edges() == 0:
        return 0.0
    communities = list(nx.community.greedy_modularity_communities(graph, weight="abs_weight"))
    if len(communities) <= 1:
        return 0.0
    return float(nx.community.modularity(graph, communities, weight="abs_weight"))
