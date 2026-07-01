# physio-coupling-aging

Reproducible research project for testing whether age-related rewiring of multisystem physiological coupling predicts all-cause mortality beyond chronological age, allostatic load, and global physiological dysregulation.

## Scientific Aim

This project estimates system-level physiological dysregulation, constructs age-stratified coupling networks, and derives an Age-Rewiring Index (ARI) that quantifies whether an individual's multisystem profile resembles older versus younger coupling architecture.

The core claim boundary is intentionally conservative:

> Age-related rewiring of physiological coupling is associated with mortality risk and provides information beyond chronological age and global physiological dysregulation.

The project is not intended to simply reproduce allostatic load, Mahalanobis dysregulation, single-sample physiological network topology, or organ age clock studies.

## Planned Data

- NHANES III linked mortality files as discovery cohort.
- Continuous NHANES 1999-2018 linked mortality files as validation cohort, depending on biomarker availability.
- Public-use all-cause mortality outcome with follow-up time from examination to death or censoring.

## Pipeline

1. Download and inventory NHANES biomarker, demographic, examination, and mortality files.
2. Harmonize biomarkers across survey cycles.
3. Calculate physiological system dysregulation scores using a young healthy reference group.
4. Build age-stratified system coupling networks.
5. Compute Age-Rewiring Index values.
6. Fit Cox survival models adjusted for age, covariates, allostatic load, and global dysregulation.
7. Generate publication-quality figures and model comparison tables.

The full analytical plan is maintained in `docs/methods_plan.md`. Execution status and remaining work are tracked in `docs/project_roadmap.md`.

## Repository Layout

```text
config/                 YAML configuration files
data/                   Local data directories; raw data are not tracked
docs/                   Methods notes, manuscript outline, and Superpowers planning docs
notebooks/              Exploratory notebooks
results/                Tables, figures, models, and logs
scripts/                Numbered command-line workflow scripts
src/physio_coupling/    Python source package
tests/                  Unit and smoke tests
```

## Current Analysis Status

The repository now contains a first executable NHANES analysis pipeline rather than only a skeleton.

Implemented first-pass workflow:

- NHANES III 1988-1994 fixed-width `.dat` + SAS INPUT ingestion, harmonization, and linked mortality integration.
- Continuous NHANES 1999-2000, 2001-2002, 2003-2004, and 2005-2006 download and harmonization.
- System-level dysregulation scores using z-score aggregation.
- Age-stratified partial-correlation coupling networks.
- Network rewiring summaries across adjacent age strata.
- Covariance-likelihood and classifier-probability Age-Rewiring Index variants.
- Per-cycle and pooled Cox survival models with race / ethnicity, education, current smoking, allostatic load, global dysregulation, and survey-cycle adjustment where pooled.
- Per-cycle, meta-analyzed, and pooled individual-level ARI sensitivity Cox summaries across alternative system-score and covariance methods.
- Likelihood-ratio tests, pooled 10-year calibration, exploratory IDI/NRI, and Step 4 sensitivity outputs for survey weights, sex strata, disease exclusion, BMI adjustment, and BMI-excluded cardiovascular scoring.
- Clinical-cutpoint allostatic-load sensitivity using cardiometabolic thresholds.
- Expanded laboratory allostatic-load sensitivity using non-cardiometabolic lab markers with documented first-pass clinical/reference cutpoints.
- Survey-design feasibility audit with R-ready pooled data export plus pooled and cohort-specific R `survey::svycoxph` model-grid results.
- First-pass result tables, standard figures, and a manuscript-oriented Step 5 figure set.
- Manuscript-oriented main/supplementary tables and a claim-audit report.
- Reproducible manuscript Results narrative draft generated from current tables.
- Cohort-heterogeneity summary and primary-versus-sensitivity evidence matrix for conservative claim framing.
- Unit and behavior tests for core functions.
- Empirical-quantile allostatic load comparator in Cox model ladders.

The current result audit is available at `results/reports/first_pass_results.md`.

Not yet manuscript-ready:

- Final claim wording must preserve cohort heterogeneity and attenuation in the pooled survey-design empirical-allostatic-load specification.
- Final journal-specific table styling after target-journal selection.
- Final manuscript-grade results report and claim audit.

Current manuscript-oriented figures:

- `results/figures/manuscript_study_flow.png`
- `results/figures/manuscript_network_metrics_by_age.png`
- `results/figures/manuscript_ari_age_gradient.png`
- `results/figures/manuscript_survey_design_ari_forest.png`
- `results/figures/manuscript_cohort_heterogeneity_forest.png`

Current manuscript-oriented tables and report:

- `results/tables/manuscript_table1_cohort_characteristics.csv`
- `results/tables/manuscript_table2_network_rewiring.csv`
- `results/tables/manuscript_table3_pooled_survey_cox.csv`
- `results/tables/manuscript_table_s1_cohort_specific_survey_cox.csv`
- `results/tables/manuscript_table_s2_survey_model_diagnostics.csv`
- `results/tables/manuscript_table_s3_bmi_excluded_cardio_sensitivity.csv`
- `results/tables/manuscript_table_s4_expanded_lab_allostatic_sensitivity.csv`
- `results/tables/manuscript_table_s5_cohort_heterogeneity.csv`
- `results/tables/manuscript_table_s6_evidence_matrix.csv`
- `results/reports/manuscript_claim_audit.md`
- `results/reports/manuscript_results_draft.md`
- `results/reports/evidence_boundary_summary.md`

## Quick Start

```bash
conda env create -f environment.yml
conda activate physio-coupling-aging
pip install -e .
pytest
```

## Status

Current stage: first-pass NHANES III discovery plus Continuous NHANES validation analysis is executable, with robustness and publication-readiness work remaining.

The conservative claim boundary is unchanged: Age-Rewiring Index should be interpreted as an association and potential incremental prognostic signal, not evidence that coupling architecture causally determines lifespan.
