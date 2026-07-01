"""Publication-quality figure helpers."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


AGE_STRATA_ORDER = ["20-39", "40-54", "55-69", "70+"]
FLOW_STAGE_LABELS = {
    "input_rows": "Adult cohort table",
    "mortality_followup_available": "Mortality linkage",
    "r_global_analysis_complete": "Complete survey Cox",
}
FLOW_STAGE_ORDER = list(FLOW_STAGE_LABELS)
FLOW_STAGE_ALIASES = {
    "input_adult_rows": "input_rows",
    "final_global_survey_complete_case": "r_global_analysis_complete",
}
COHORT_LABELS = {
    "nhanes3": "NHANES III",
    "continuous_1999_2000": "NHANES 1999-2000",
    "continuous_2001_2002": "NHANES 2001-2002",
    "continuous_2003_2004": "NHANES 2003-2004",
    "continuous_2005_2006": "NHANES 2005-2006",
}


def set_publication_style() -> None:
    """Apply a compact, journal-friendly matplotlib/seaborn style."""
    sns.set_theme(
        context="paper",
        style="whitegrid",
        font="DejaVu Sans",
        rc={
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
        },
    )


def save_figure(fig: plt.Figure, output_path: str | Path, dpi: int = 300) -> Path:
    """Save a figure and create the parent directory if needed."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return destination


def _label_cohort(value: str) -> str:
    return COHORT_LABELS.get(str(value), str(value))


def prepare_survey_ari_forest_data(summary: pd.DataFrame) -> pd.DataFrame:
    """Prepare ARI rows from R survey Cox output for forest plotting."""
    required = {"model", "covariate", "hazard_ratio", "ci_lower", "ci_upper", "p"}
    missing = required.difference(summary.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"survey Cox summary is missing required columns: {missing_text}")

    ari_rows = summary[summary["covariate"].isin(["classifier_ari_z", "ari_z"])].copy()
    ari_rows["ari_variant"] = ari_rows["covariate"].map(
        {
            "classifier_ari_z": "Classifier ARI",
            "ari_z": "Covariance ARI",
        }
    )
    ari_rows["allostatic_variant"] = ari_rows["model"].map(
        lambda value: "Clinical AL" if "clinical" in str(value) else "Empirical AL"
    )
    ari_rows["label"] = ari_rows["allostatic_variant"] + " - " + ari_rows["ari_variant"]

    allostatic_order = {"Empirical AL": 0, "Clinical AL": 1}
    ari_order = {"Classifier ARI": 0, "Covariance ARI": 1}
    ari_rows["_allostatic_order"] = ari_rows["allostatic_variant"].map(allostatic_order)
    ari_rows["_ari_order"] = ari_rows["ari_variant"].map(ari_order)
    ari_rows = ari_rows.sort_values(["_allostatic_order", "_ari_order"]).drop(
        columns=["_allostatic_order", "_ari_order"]
    )
    return ari_rows.reset_index(drop=True)


def format_p_value(value: float) -> str:
    """Format p values for compact figure annotations."""
    if pd.isna(value):
        return "p = NA"
    if value < 0.001:
        return f"p = {value:.1e}"
    return f"p = {value:.3f}"


def plot_survey_ari_forest(prepared: pd.DataFrame, output_path: str | Path) -> Path:
    """Create a forest plot for design-aware survey Cox ARI estimates."""
    required = {"label", "hazard_ratio", "ci_lower", "ci_upper", "p"}
    missing = required.difference(prepared.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"forest data is missing required columns: {missing_text}")
    if prepared.empty:
        raise ValueError("forest data is empty")

    set_publication_style()
    data = prepared.iloc[::-1].reset_index(drop=True)
    fig_height = max(2.4, 0.46 * len(data) + 1.0)
    fig, ax = plt.subplots(figsize=(6.4, fig_height))
    y_positions = range(len(data))

    ax.errorbar(
        data["hazard_ratio"],
        y_positions,
        xerr=[
            data["hazard_ratio"] - data["ci_lower"],
            data["ci_upper"] - data["hazard_ratio"],
        ],
        fmt="o",
        color="#1f5a85",
        ecolor="#6a8faf",
        elinewidth=1.5,
        capsize=3,
        markersize=5,
    )
    ax.axvline(1.0, color="#444444", linestyle="--", linewidth=1)
    ax.set_yticks(list(y_positions))
    ax.set_yticklabels(data["label"])
    ax.set_xlabel("Hazard ratio per SD increase")
    ax.set_title("Survey-design Cox models for Age-Rewiring Index")

    x_max = max(float(data["ci_upper"].max()) * 1.12, 1.22)
    x_min = min(float(data["ci_lower"].min()) * 0.92, 0.95)
    ax.set_xlim(x_min, x_max)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.2f}"))

    for y_pos, row in enumerate(data.itertuples(index=False)):
        ax.text(
            float(row.ci_upper) * 1.02,
            y_pos,
            f"{row.hazard_ratio:.3f} ({row.ci_lower:.3f}-{row.ci_upper:.3f}), "
            f"{format_p_value(row.p)}",
            va="center",
            fontsize=8,
        )

    return save_figure(fig, output_path)


def plot_cohort_heterogeneity_forest(heterogeneity: pd.DataFrame, output_path: str | Path) -> Path:
    """Create a cohort-specific classifier ARI heterogeneity forest plot."""
    required = {
        "cohort",
        "allostatic_label",
        "hazard_ratio",
        "ci_lower",
        "ci_upper",
        "p",
        "support_category",
    }
    missing = required.difference(heterogeneity.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"heterogeneity table is missing required columns: {missing_text}")
    if heterogeneity.empty:
        raise ValueError("heterogeneity table is empty")

    set_publication_style()
    data = heterogeneity.copy()
    data["cohort_label"] = data["cohort"].map(_label_cohort)
    cohort_order = sorted(data["cohort_label"].unique())
    allostatic_order = {"Empirical AL": 0, "Clinical AL": 1}
    data["_cohort_order"] = data["cohort_label"].map({cohort: idx for idx, cohort in enumerate(cohort_order)})
    data["_allostatic_order"] = data["allostatic_label"].map(allostatic_order).fillna(99)
    data = data.sort_values(["_cohort_order", "_allostatic_order"]).reset_index(drop=True)
    data["label"] = data["cohort_label"] + " - " + data["allostatic_label"]

    fig_height = max(3.2, 0.36 * len(data) + 1.4)
    fig, ax = plt.subplots(figsize=(7.2, fig_height))
    palette = {"Empirical AL": "#356b8c", "Clinical AL": "#b05f2c"}
    y_positions = range(len(data))
    for y_pos, row in zip(y_positions, data.itertuples(index=False), strict=True):
        color = palette.get(row.allostatic_label, "#666666")
        ax.errorbar(
            row.hazard_ratio,
            y_pos,
            xerr=[[row.hazard_ratio - row.ci_lower], [row.ci_upper - row.hazard_ratio]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1.3,
            capsize=2.5,
            markersize=4.5,
        )
        ax.text(
            row.ci_upper * 1.02,
            y_pos,
            f"{row.hazard_ratio:.3f} ({row.ci_lower:.3f}-{row.ci_upper:.3f}), "
            f"{format_p_value(row.p)}",
            va="center",
            fontsize=7.5,
        )

    ax.axvline(1.0, color="#444444", linestyle="--", linewidth=1)
    ax.set_yticks(list(y_positions))
    ax.set_yticklabels(data["label"])
    ax.invert_yaxis()
    ax.set_xlabel("Hazard ratio per SD increase in classifier ARI")
    ax.set_title("Cohort-specific survey-design classifier ARI estimates")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.2f}"))
    x_min = min(float(data["ci_lower"].min()) * 0.94, 0.90)
    x_max = max(float(data["ci_upper"].max()) * 1.16, 1.18)
    ax.set_xlim(x_min, x_max)
    return save_figure(fig, output_path)


def _age_ordered_frame(df: pd.DataFrame) -> pd.DataFrame:
    ordered = df.copy()
    if "cohort" in ordered.columns:
        ordered["cohort_label"] = ordered["cohort"].map(_label_cohort)
    ordered["age_stratum"] = pd.Categorical(
        ordered["age_stratum"], categories=AGE_STRATA_ORDER, ordered=True
    )
    sort_cohort = "cohort_label" if "cohort_label" in ordered.columns else "cohort"
    return ordered.sort_values([sort_cohort, "age_stratum"])


def plot_network_metric_panels(metrics: pd.DataFrame, output_path: str | Path) -> Path:
    """Plot age-stratified coupling-network metrics across cohorts."""
    required = {"cohort", "age_stratum", "density", "global_strength", "modularity", "n_edges"}
    missing = required.difference(metrics.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"network metrics are missing required columns: {missing_text}")

    set_publication_style()
    data = _age_ordered_frame(metrics)
    panels = [
        ("density", "Edge density"),
        ("global_strength", "Global strength"),
        ("modularity", "Modularity"),
        ("n_edges", "Number of edges"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.8), sharex=True)
    axes_flat = axes.ravel()
    palette = sns.color_palette("Set2", n_colors=data["cohort_label"].nunique())

    for ax, (metric, title) in zip(axes_flat, panels, strict=True):
        sns.lineplot(
            data=data,
            x="age_stratum",
            y=metric,
            hue="cohort_label",
            marker="o",
            linewidth=1.4,
            palette=palette,
            ax=ax,
        )
        mean_data = data.groupby("age_stratum", observed=False)[metric].mean().reset_index()
        ax.plot(
            mean_data["age_stratum"],
            mean_data[metric],
            color="#111111",
            marker="o",
            linewidth=2.2,
            label="Mean",
        )
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel("")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    for ax in axes_flat:
        legend = ax.get_legend()
        if legend is not None:
            legend.remove()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Descriptive age-stratified network summaries", y=0.98, fontsize=11)
    fig.subplots_adjust(bottom=0.18, hspace=0.32, wspace=0.24)
    return save_figure(fig, output_path)


def plot_ari_age_gradient(
    covariance_summary: pd.DataFrame,
    classifier_summary: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot covariance and classifier ARI means across age strata."""
    required = {"cohort", "age_stratum", "mean", "sem"}
    for name, frame in {
        "covariance_summary": covariance_summary,
        "classifier_summary": classifier_summary,
    }.items():
        missing = required.difference(frame.columns)
        if missing:
            missing_text = ", ".join(sorted(missing))
            raise ValueError(f"{name} is missing required columns: {missing_text}")

    set_publication_style()
    covariance = covariance_summary.copy()
    covariance["ari_variant"] = "Covariance ARI"
    classifier = classifier_summary.copy()
    classifier["ari_variant"] = "Classifier ARI"
    data = _age_ordered_frame(pd.concat([covariance, classifier], ignore_index=True))

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.5), sharex=True)
    for ax, variant in zip(axes, ["Covariance ARI", "Classifier ARI"], strict=True):
        subset = data[data["ari_variant"] == variant]
        sns.lineplot(
            data=subset,
            x="age_stratum",
            y="mean",
            hue="cohort_label",
            marker="o",
            linewidth=1.2,
            alpha=0.75,
            ax=ax,
            legend=False,
        )
        mean_data = (
            subset.groupby("age_stratum", observed=False)
            .agg(mean=("mean", "mean"), sem=("mean", "sem"))
            .reset_index()
        )
        ax.errorbar(
            mean_data["age_stratum"],
            mean_data["mean"],
            yerr=1.96 * mean_data["sem"].fillna(0.0),
            color="#111111",
            marker="o",
            linewidth=2.1,
            capsize=3,
            label="Mean across cohorts",
        )
        ax.axhline(0, color="#666666", linewidth=0.8, linestyle="--")
        ax.set_title(variant)
        ax.set_xlabel("")
        ax.set_ylabel("Mean standardized ARI")
    fig.suptitle("Age gradient in physiological-profile similarity indices", y=1.02, fontsize=11)
    fig.tight_layout()
    return save_figure(fig, output_path)


def plot_study_flow(flow_rows: pd.DataFrame, output_path: str | Path) -> Path:
    """Create a compact study-flow figure from step labels and counts."""
    required = {"step", "label", "count"}
    missing = required.difference(flow_rows.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"flow rows are missing required columns: {missing_text}")

    set_publication_style()
    data = flow_rows.sort_values("step").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.axis("off")
    y = 0.58
    box_width = 0.24
    box_height = 0.30
    x_positions = [0.06, 0.38, 0.70]
    for idx, row in data.iterrows():
        x = x_positions[idx] if idx < len(x_positions) else 0.06 + idx * 0.28
        rect = plt.Rectangle(
            (x, y),
            box_width,
            box_height,
            facecolor="#edf4f8",
            edgecolor="#2f5f74",
            linewidth=1.2,
        )
        ax.add_patch(rect)
        display_label = str(row["label"]).replace(" cohort ", " cohort\n").replace(" survey ", " survey\n")
        ax.text(x + box_width / 2, y + 0.225, display_label, ha="center", va="center", fontsize=8.5)
        ax.text(
            x + box_width / 2,
            y + 0.125,
            f"n = {int(row['count']):,}",
            ha="center",
            va="center",
            fontsize=10,
            weight="bold",
        )
        if "events" in data.columns and pd.notna(row.get("events")):
            ax.text(
                x + box_width / 2,
                y + 0.055,
                f"deaths = {int(row['events']):,}",
                ha="center",
                va="center",
                fontsize=8,
                color="#333333",
            )
        if idx < len(data) - 1:
            ax.annotate(
                "",
                xy=(x + box_width + 0.055, y + 0.15),
                xytext=(x + box_width + 0.01, y + 0.15),
                arrowprops={"arrowstyle": "->", "linewidth": 1.2, "color": "#2f5f74"},
            )
    ax.text(
        0.5,
        0.30,
        "Sequential pooled analysis counts; penalized Cox models are exploratory non-survey analyses",
        ha="center",
        va="center",
        fontsize=8.5,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return save_figure(fig, output_path)


def prepare_study_flow_rows(reconciliation: pd.DataFrame) -> pd.DataFrame:
    """Prepare reconciled sequential study-flow rows for Figure 1."""
    event_column = "n_events" if "n_events" in reconciliation.columns else "events"
    required = {"stage", "n", event_column}
    missing = required.difference(reconciliation.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"sample reconciliation table is missing required columns: {missing_text}")

    pooled = reconciliation.copy()
    pooled["stage"] = pooled["stage"].replace(FLOW_STAGE_ALIASES)
    if "cohort" in pooled.columns:
        pooled = pooled[pooled["cohort"].eq("pooled")].copy()
    selected = pooled[pooled["stage"].isin(FLOW_STAGE_ORDER)].copy()
    if selected["stage"].nunique() != len(FLOW_STAGE_ORDER):
        found = ", ".join(sorted(selected["stage"].dropna().unique()))
        raise ValueError(f"sample reconciliation table lacks required pooled stages; found: {found}")

    selected["_order"] = selected["stage"].map({stage: index for index, stage in enumerate(FLOW_STAGE_ORDER, start=1)})
    selected = selected.sort_values("_order").reset_index(drop=True)
    return pd.DataFrame(
        {
            "step": selected["_order"].astype(int),
            "label": selected["stage"].map(FLOW_STAGE_LABELS),
            "count": pd.to_numeric(selected["n"], errors="raise").astype(int),
            "events": pd.to_numeric(selected[event_column], errors="raise").astype(int),
        }
    )
