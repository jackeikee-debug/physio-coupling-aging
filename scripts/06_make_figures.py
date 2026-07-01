"""Generate manuscript-oriented figures from completed analysis tables."""

from pathlib import Path

import pandas as pd

from physio_coupling.plotting import (
    plot_ari_age_gradient,
    plot_network_metric_panels,
    plot_study_flow,
    plot_survey_ari_forest,
    prepare_survey_ari_forest_data,
    prepare_study_flow_rows,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = PROJECT_ROOT / "results" / "tables"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def _read_table(name: str) -> pd.DataFrame:
    path = TABLE_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Required table not found: {path}")
    return pd.read_csv(path)


def _build_flow_rows() -> pd.DataFrame:
    reconciliation_path = TABLE_DIR / "revision_sample_reconciliation_by_stage.csv"
    if reconciliation_path.exists():
        return prepare_study_flow_rows(pd.read_csv(reconciliation_path))

    feasibility = _read_table("survey_design_feasibility.csv")
    pooled_path = PROCESSED_DIR / "survey_design_pooled_survival.csv"
    if not pooled_path.exists():
        raise FileNotFoundError(f"Required pooled survival file not found: {pooled_path}")

    pooled = pd.read_csv(pooled_path)
    analytic_columns = [
        "followup_time",
        "mortality_event",
        "age",
        "sex",
        "race_ethnicity",
        "education",
        "current_smoker",
        "cohort",
        "survey_weight",
        "survey_strata",
        "survey_psu",
        "global_dysregulation",
        "classifier_ari_z",
    ]
    analytic_n = int(
        pooled.dropna(subset=[col for col in analytic_columns if col in pooled.columns]).shape[0]
    )

    return pd.DataFrame(
        {
            "step": [1, 2, 3, 4],
            "label": [
                "Adults 20+",
                "Design vars",
                "Pooled survival",
                "Survey Cox",
            ],
            "count": [
                int(feasibility["n_rows"].sum()),
                int(feasibility["n_complete_design"].sum()),
                int(pooled.shape[0]),
                analytic_n,
            ],
        }
    )


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    inventory: list[dict[str, str]] = []

    flow_path = plot_study_flow(
        _build_flow_rows(),
        FIGURE_DIR / "manuscript_study_flow.png",
    )
    inventory.append(
        {
            "figure": str(flow_path.relative_to(PROJECT_ROOT)),
            "source_tables": "survey_design_feasibility.csv; survey_design_pooled_survival.csv",
            "caption": "Study-flow summary for adult NHANES III and Continuous NHANES cohorts.",
        }
    )

    network_path = plot_network_metric_panels(
        _read_table("age_network_metrics.csv"),
        FIGURE_DIR / "manuscript_network_metrics_by_age.png",
    )
    inventory.append(
        {
            "figure": str(network_path.relative_to(PROJECT_ROOT)),
            "source_tables": "age_network_metrics.csv",
            "caption": "Age-stratified physiological coupling-network metrics across cohorts.",
        }
    )

    ari_path = plot_ari_age_gradient(
        _read_table("ari_summary_by_age_stratum.csv"),
        _read_table("classifier_ari_summary_by_age_stratum.csv"),
        FIGURE_DIR / "manuscript_ari_age_gradient.png",
    )
    inventory.append(
        {
            "figure": str(ari_path.relative_to(PROJECT_ROOT)),
            "source_tables": (
                "ari_summary_by_age_stratum.csv; "
                "classifier_ari_summary_by_age_stratum.csv"
            ),
            "caption": "Age gradients in covariance and classifier Age-Rewiring Index.",
        }
    )

    survey_forest = prepare_survey_ari_forest_data(_read_table("survey_design_r_cox_summary.csv"))
    survey_forest_path = plot_survey_ari_forest(
        survey_forest,
        FIGURE_DIR / "manuscript_survey_design_ari_forest.png",
    )
    inventory.append(
        {
            "figure": str(survey_forest_path.relative_to(PROJECT_ROOT)),
            "source_tables": "survey_design_r_cox_summary.csv",
            "caption": "Design-aware Cox estimates for covariance and classifier Age-Rewiring Index.",
        }
    )

    inventory_path = TABLE_DIR / "manuscript_figure_inventory.csv"
    pd.DataFrame(inventory).to_csv(inventory_path, index=False)
    print(f"Wrote {len(inventory)} manuscript figures and {inventory_path}.")


if __name__ == "__main__":
    main()
