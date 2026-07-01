"""Audit NHANES survey-design variables and export R-ready survival data."""

from pathlib import Path

import pandas as pd

from physio_coupling.allostatic_load import (
    available_allostatic_load_specs,
    compute_allostatic_load,
    compute_configured_allostatic_load,
    load_clinical_allostatic_load_components,
)
from physio_coupling.survey_design import (
    load_survey_design_config,
    summarize_survey_design_variables,
)


OUTPUT_COLUMNS = [
    "cohort",
    "followup_time",
    "mortality_event",
    "age",
    "sex",
    "race_ethnicity",
    "education",
    "current_smoker",
    "allostatic_load_fraction",
    "clinical_allostatic_load_fraction",
    "global_dysregulation",
    "ari_z",
    "classifier_ari_z",
    "survey_weight",
    "survey_strata",
    "survey_psu",
]


def main() -> None:
    config = load_survey_design_config()
    input_paths = sorted(Path("data/processed").glob("*_ari.csv"))
    output_table_dir = Path("results/tables")
    output_data_dir = Path("data/processed")
    output_table_dir.mkdir(parents=True, exist_ok=True)
    output_data_dir.mkdir(parents=True, exist_ok=True)
    Path("scripts/r").mkdir(parents=True, exist_ok=True)

    feasibility_rows = []
    pooled_frames = []
    clinical_components = load_clinical_allostatic_load_components()
    for input_path in input_paths:
        cohort = input_path.name.removesuffix("_ari.csv")
        dataset_config = config["datasets"].get(cohort)
        if dataset_config is None:
            continue
        df = pd.read_csv(input_path, low_memory=False)
        feasibility_rows.append(
            summarize_survey_design_variables(
                df,
                cohort=cohort,
                weight_col=dataset_config["weight"],
                strata_col=dataset_config["strata"],
                psu_col=dataset_config["psu"],
            )
        )
        pooled_frames.append(_r_ready_frame(df, cohort, dataset_config, clinical_components))

    feasibility = pd.DataFrame(feasibility_rows)
    feasibility.to_csv(output_table_dir / "survey_design_feasibility.csv", index=False)
    pooled = pd.concat(pooled_frames, ignore_index=True)
    pooled.to_csv(output_data_dir / "survey_design_pooled_survival.csv", index=False)
    _write_r_template(Path("scripts/r/survey_cox_template.R"))
    print("Wrote survey-design feasibility table, R-ready pooled survival data, and R template.")


def _r_ready_frame(
    df: pd.DataFrame,
    cohort: str,
    dataset_config: dict[str, str],
    clinical_components: list[dict],
) -> pd.DataFrame:
    frame = df.copy()
    score_columns = [column for column in frame.columns if column.endswith("_dysregulation")]
    al_specs = available_allostatic_load_specs(frame.columns)
    frame = compute_allostatic_load(frame, al_specs, quantile=0.75)
    frame = compute_configured_allostatic_load(
        frame,
        clinical_components,
        output_prefix="clinical_allostatic_load",
    )
    frame["cohort"] = cohort
    frame["survey_weight"] = pd.to_numeric(frame[dataset_config["weight"]], errors="coerce")
    frame["survey_strata"] = frame[dataset_config["strata"]]
    frame["survey_psu"] = frame[dataset_config["psu"]]
    if "global_dysregulation" not in frame.columns:
        frame["global_dysregulation"] = frame[score_columns].mean(axis=1, skipna=False)
    return frame.reindex(columns=OUTPUT_COLUMNS)


def _write_r_template(path: Path) -> None:
    if path.exists():
        return
    path.write_text(
        """# Survey-design Cox model grid
# The canonical implementation lives at scripts/r/survey_cox_template.R.
# Re-run from the repository root with:
# $env:R_LIBS_USER='C:\\Users\\jacke\\Documents\\R\\win-library\\4.5'
# & 'C:\\Program Files\\R\\R-4.5.2\\bin\\Rscript.exe' scripts\\r\\survey_cox_template.R
""",
        encoding="utf-8",
    )
    return
    path.write_text(
        """# Full survey-design Cox template for physio-coupling-aging
# Run from the repository root in an R environment with: install.packages("survey")

library(survey)

options(survey.lonely.psu = "adjust")

df <- read.csv("data/processed/survey_design_pooled_survival.csv")

analysis <- subset(
  df,
  !is.na(followup_time) &
    !is.na(mortality_event) &
    !is.na(survey_weight) &
    survey_weight > 0 &
    !is.na(survey_strata) &
    !is.na(survey_psu) &
    !is.na(age) &
    !is.na(sex) &
    !is.na(race_ethnicity) &
    !is.na(education) &
    !is.na(current_smoker) &
    !is.na(allostatic_load_fraction) &
    !is.na(clinical_allostatic_load_fraction) &
    !is.na(global_dysregulation) &
    !is.na(ari_z) &
    !is.na(classifier_ari_z)
)

design <- svydesign(
  ids = ~survey_psu,
  strata = ~survey_strata,
  weights = ~survey_weight,
  nest = TRUE,
  data = analysis
)

empirical_classifier_model <- svycoxph(
  Surv(followup_time, mortality_event) ~
    age +
    factor(sex) +
    factor(race_ethnicity) +
    factor(education) +
    current_smoker +
    factor(cohort) +
    allostatic_load_fraction +
    global_dysregulation +
    classifier_ari_z,
  design = design
)

empirical_covariance_model <- svycoxph(
  Surv(followup_time, mortality_event) ~
    age +
    factor(sex) +
    factor(race_ethnicity) +
    factor(education) +
    current_smoker +
    factor(cohort) +
    allostatic_load_fraction +
    global_dysregulation +
    ari_z,
  design = design
)

clinical_classifier_model <- svycoxph(
  Surv(followup_time, mortality_event) ~
    age +
    factor(sex) +
    factor(race_ethnicity) +
    factor(education) +
    current_smoker +
    factor(cohort) +
    clinical_allostatic_load_fraction +
    global_dysregulation +
    classifier_ari_z,
  design = design
)

clinical_covariance_model <- svycoxph(
  Surv(followup_time, mortality_event) ~
    age +
    factor(sex) +
    factor(race_ethnicity) +
    factor(education) +
    current_smoker +
    factor(cohort) +
    clinical_allostatic_load_fraction +
    global_dysregulation +
    ari_z,
  design = design
)

print(summary(empirical_classifier_model))
print(summary(empirical_covariance_model))
print(summary(clinical_classifier_model))
print(summary(clinical_covariance_model))

extract_terms <- function(model, model_name, terms) {
  coef_table <- coef(summary(model))
  available <- intersect(terms, rownames(coef_table))
  if (length(available) == 0) {
    return(data.frame())
  }
  rows <- coef_table[available, , drop = FALSE]
  data.frame(
    model = model_name,
    covariate = rownames(rows),
    coef = rows[, "coef"],
    hazard_ratio = rows[, "exp(coef)"],
    robust_se = rows[, "robust se"],
    z = rows[, "z"],
    p = rows[, "Pr(>|z|)"],
    ci_lower = exp(rows[, "coef"] - 1.96 * rows[, "robust se"]),
    ci_upper = exp(rows[, "coef"] + 1.96 * rows[, "robust se"]),
    row.names = NULL
  )
}

summary_rows <- rbind(
  extract_terms(
    empirical_classifier_model,
    "survey_empirical_allostatic_global_classifier_ari",
    c("allostatic_load_fraction", "global_dysregulation", "classifier_ari_z")
  ),
  extract_terms(
    empirical_covariance_model,
    "survey_empirical_allostatic_global_ari",
    c("allostatic_load_fraction", "global_dysregulation", "ari_z")
  ),
  extract_terms(
    clinical_classifier_model,
    "survey_clinical_allostatic_global_classifier_ari",
    c("clinical_allostatic_load_fraction", "global_dysregulation", "classifier_ari_z")
  ),
  extract_terms(
    clinical_covariance_model,
    "survey_clinical_allostatic_global_ari",
    c("clinical_allostatic_load_fraction", "global_dysregulation", "ari_z")
  )
)

dir.create("results/tables", recursive = TRUE, showWarnings = FALSE)
write.csv(summary_rows, "results/tables/survey_design_r_cox_summary.csv", row.names = FALSE)
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
