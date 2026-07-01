"""Generate cohort heterogeneity and evidence-boundary artifacts."""

from pathlib import Path

import pandas as pd

from physio_coupling.plotting import plot_cohort_heterogeneity_forest
from physio_coupling.reporting import build_cohort_heterogeneity_table, build_evidence_matrix


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = PROJECT_ROOT / "results" / "tables"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"
REPORT_DIR = PROJECT_ROOT / "results" / "reports"


def _read_table(name: str) -> pd.DataFrame:
    path = TABLE_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Required table not found: {path}")
    return pd.read_csv(path)


def _read_optional_table(name: str) -> pd.DataFrame:
    path = TABLE_DIR / name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    cohort_survey = _read_table("manuscript_table_s1_cohort_specific_survey_cox.csv")
    heterogeneity = build_cohort_heterogeneity_table(cohort_survey)
    heterogeneity_path = TABLE_DIR / "manuscript_table_s5_cohort_heterogeneity.csv"
    heterogeneity.to_csv(heterogeneity_path, index=False)

    evidence = build_evidence_matrix(
        pooled_penalized=_read_table("pooled_cox_model_coefficients.csv"),
        pooled_survey=_read_table("manuscript_table3_pooled_survey_cox.csv"),
        bmi_excluded=_read_table("manuscript_table_s3_bmi_excluded_cardio_sensitivity.csv"),
        expanded_lab=_read_table("manuscript_table_s4_expanded_lab_allostatic_sensitivity.csv"),
        flexible_age=_read_optional_table("revision_flexible_age_cox_coefficients.csv"),
        survey_flexible_age=_read_optional_table("revision_survey_flexible_age_cox.csv"),
        loco=_read_optional_table("revision_loco_classifier_ari_cox_coefficients.csv"),
    )
    evidence_path = TABLE_DIR / "manuscript_table_s6_evidence_matrix.csv"
    evidence.to_csv(evidence_path, index=False)

    figure_path = plot_cohort_heterogeneity_forest(
        heterogeneity,
        FIGURE_DIR / "manuscript_cohort_heterogeneity_forest.png",
    )
    summary_path = REPORT_DIR / "evidence_boundary_summary.md"
    summary_path.write_text(_build_summary(heterogeneity, evidence, figure_path), encoding="utf-8")
    _upsert_inventory(
        TABLE_DIR / "manuscript_table_inventory.csv",
        [
            {
                "table": str(heterogeneity_path.relative_to(PROJECT_ROOT)),
                "n_rows": str(len(heterogeneity)),
                "caption": "Cohort-specific survey-design classifier ARI heterogeneity.",
            },
            {
                "table": str(evidence_path.relative_to(PROJECT_ROOT)),
                "n_rows": str(len(evidence)),
                "caption": "Primary and sensitivity evidence matrix for ARI variants.",
            },
            {
                "table": str(summary_path.relative_to(PROJECT_ROOT)),
                "n_rows": "",
                "caption": "Evidence-boundary summary for manuscript claim framing.",
            },
        ],
        key_column="table",
    )
    _upsert_inventory(
        TABLE_DIR / "manuscript_figure_inventory.csv",
        [
            {
                "figure": str(figure_path.relative_to(PROJECT_ROOT)),
                "source_tables": "manuscript_table_s5_cohort_heterogeneity.csv",
                "caption": "Cohort-specific survey-design classifier ARI heterogeneity forest plot.",
            }
        ],
        key_column="figure",
    )
    print(f"Wrote {heterogeneity_path}, {evidence_path}, {figure_path}, and {summary_path}.")


def _build_summary(
    heterogeneity: pd.DataFrame,
    evidence: pd.DataFrame,
    figure_path: Path,
) -> str:
    positive = heterogeneity["support_category"].eq("positive_significant")
    positive_n = int(positive.sum())
    total_n = int(len(heterogeneity))
    empirical = evidence[evidence["model_family"].eq("Survey-design Cox: Empirical AL")].iloc[0]
    clinical = evidence[evidence["model_family"].eq("Survey-design Cox: Clinical AL")].iloc[0]
    lines = [
        "# Evidence Boundary Summary",
        "",
        "## Cohort Heterogeneity",
        "",
        (
            f"Cohort-specific survey-design classifier ARI estimates were positive and "
            f"statistically significant in {positive_n} of {total_n} cohort-by-allostatic-load rows."
        ),
        f"The cohort heterogeneity forest plot is `{figure_path.relative_to(PROJECT_ROOT)}`.",
        "",
        "## Evidence Matrix",
        "",
        (
            f"Under pooled survey-design empirical allostatic-load adjustment, the classifier ARI read is "
            f"{empirical['classifier_interpretation']}: {empirical['classifier_ari']}."
        ),
        (
            f"Under pooled survey-design clinical allostatic-load adjustment, the classifier ARI read is "
            f"{clinical['classifier_interpretation']}: {clinical['classifier_ari']}."
        ),
        "",
        "## Manuscript Implication",
        "",
        (
            "The defensible manuscript framing is an exploratory classifier-ARI signal that is positive "
            "in selected pooled and sensitivity analyses, but age-sensitive, largely attenuated after "
            "age residualization except for a small clinical-cutpoint survey-design signal, heterogeneous "
            "across cohorts, and attenuated under empirical survey-design allostatic-load adjustment."
        ),
        "",
    ]
    return "\n".join(lines)


def _upsert_inventory(path: Path, rows: list[dict[str, str]], key_column: str) -> None:
    update = pd.DataFrame(rows)
    if path.exists():
        inventory = pd.read_csv(path, dtype=str).fillna("")
        inventory = inventory[~inventory[key_column].isin(update[key_column])]
        inventory = pd.concat([inventory, update], ignore_index=True)
    else:
        inventory = update
    inventory.to_csv(path, index=False)


if __name__ == "__main__":
    main()
