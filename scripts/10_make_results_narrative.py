"""Generate a manuscript Results narrative draft from current tables."""

from pathlib import Path

import pandas as pd

from physio_coupling.manuscript import build_results_narrative


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = PROJECT_ROOT / "results" / "tables"
REPORT_DIR = PROJECT_ROOT / "results" / "reports"


def _read_table(name: str) -> pd.DataFrame:
    path = TABLE_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Required table not found: {path}")
    return pd.read_csv(path)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    narrative = build_results_narrative(
        cohort_table=_read_table("manuscript_table1_cohort_characteristics.csv"),
        network_table=_read_table("manuscript_table2_network_rewiring.csv"),
        pooled_survey=_read_table("manuscript_table3_pooled_survey_cox.csv"),
        bmi_excluded_table=_read_table("manuscript_table_s3_bmi_excluded_cardio_sensitivity.csv"),
        expanded_lab_table=_read_table("manuscript_table_s4_expanded_lab_allostatic_sensitivity.csv"),
    )
    output_path = REPORT_DIR / "manuscript_results_draft.md"
    output_path.write_text(narrative, encoding="utf-8")
    print(f"Wrote {output_path}.")


if __name__ == "__main__":
    main()
