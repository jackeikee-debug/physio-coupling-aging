# Full survey-design Cox model grid for physio-coupling-aging.
# Run from the repository root after installing the R package `survey`.

project_lib <- normalizePath(".r-lib", mustWork = FALSE)
if (dir.exists(project_lib)) {
  .libPaths(c(project_lib, .libPaths()))
}

library(survey)
library(survival)
library(splines)

options(survey.lonely.psu = "adjust")

input_path <- "data/processed/survey_design_pooled_survival.csv"
df <- read.csv(input_path)

required_columns <- c(
  "cohort",
  "followup_time",
  "mortality_event",
  "survey_weight",
  "survey_strata",
  "survey_psu",
  "age",
  "sex",
  "race_ethnicity",
  "education",
  "current_smoker",
  "allostatic_load_fraction",
  "clinical_allostatic_load_fraction",
  "global_dysregulation",
  "ari_z",
  "classifier_ari_z"
)

missing_columns <- setdiff(required_columns, names(df))
if (length(missing_columns) > 0) {
  stop(paste("Missing required columns:", paste(missing_columns, collapse = ", ")))
}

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

analysis$survey_strata_nested <- interaction(
  analysis$cohort,
  analysis$survey_strata,
  drop = TRUE
)
analysis$survey_psu_nested <- interaction(
  analysis$cohort,
  analysis$survey_strata,
  analysis$survey_psu,
  drop = TRUE
)

collapse_education <- function(cohort, education) {
  if (is.na(education)) {
    return(NA_character_)
  }
  if (cohort == "nhanes3") {
    if (education <= 11) {
      return("less_than_high_school")
    }
    if (education == 12) {
      return("high_school_or_ged")
    }
    if (education >= 13 && education <= 17) {
      return("some_college_or_more")
    }
    return(NA_character_)
  }
  if (education %in% c(1, 2)) {
    return("less_than_high_school")
  }
  if (education == 3) {
    return("high_school_or_ged")
  }
  if (education %in% c(4, 5)) {
    return("some_college_or_more")
  }
  NA_character_
}

analysis$education_group <- mapply(
  collapse_education,
  analysis$cohort,
  analysis$education,
  USE.NAMES = FALSE
)

classifier_age_residual_model <- lm(
  classifier_ari_z ~ ns(age, df = 4),
  data = analysis
)
analysis$classifier_ari_z_age_residual <- as.numeric(scale(residuals(classifier_age_residual_model)))

allostatic_specs <- data.frame(
  allostatic_variant = c("empirical", "clinical"),
  allostatic_label = c("Empirical AL", "Clinical AL"),
  allostatic_term = c(
    "allostatic_load_fraction",
    "clinical_allostatic_load_fraction"
  ),
  stringsAsFactors = FALSE
)

ari_specs <- data.frame(
  ari_variant = c("classifier", "covariance"),
  ari_label = c("Classifier ARI", "Covariance ARI"),
  ari_term = c("classifier_ari_z", "ari_z"),
  stringsAsFactors = FALSE
)

build_model_grid <- function(cohorts) {
  rows <- list()
  row_index <- 1

  add_rows <- function(scope, cohort, include_cohort_fixed_effect) {
    for (allostatic_index in seq_len(nrow(allostatic_specs))) {
      for (ari_index in seq_len(nrow(ari_specs))) {
        allostatic <- allostatic_specs[allostatic_index, ]
        ari <- ari_specs[ari_index, ]
        scope_id <- if (is.na(cohort)) "pooled" else cohort
        rows[[row_index]] <<- data.frame(
          model_id = paste0(
            "survey_",
            scope_id,
            "_",
            allostatic$allostatic_variant,
            "_allostatic_",
            ari$ari_variant,
            "_ari"
          ),
          scope = scope,
          cohort = cohort,
          include_cohort_fixed_effect = include_cohort_fixed_effect,
          adjustment_set = ifelse(
            scope == "pooled",
            "full_demographics",
            "collapsed_demographics"
          ),
          allostatic_variant = allostatic$allostatic_variant,
          allostatic_label = allostatic$allostatic_label,
          allostatic_term = allostatic$allostatic_term,
          ari_variant = ari$ari_variant,
          ari_label = ari$ari_label,
          ari_term = ari$ari_term,
          stringsAsFactors = FALSE
        )
        row_index <<- row_index + 1
      }
    }
  }

  add_rows("pooled", NA_character_, TRUE)
  for (cohort in cohorts) {
    add_rows("cohort_specific", cohort, FALSE)
  }

  do.call(rbind, rows)
}

extract_terms <- function(model, spec, terms) {
  coef_table <- coef(summary(model))
  available <- intersect(terms, rownames(coef_table))
  if (length(available) == 0) {
    return(data.frame())
  }
  rows <- coef_table[available, , drop = FALSE]
  data.frame(
    model = spec$model_id,
    scope = spec$scope,
    cohort = ifelse(is.na(spec$cohort), "pooled", spec$cohort),
    adjustment_set = spec$adjustment_set,
    allostatic_variant = spec$allostatic_variant,
    ari_variant = spec$ari_variant,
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

fit_survey_model <- function(spec, analysis_data) {
  if (spec$scope == "cohort_specific") {
    model_data <- subset(analysis_data, cohort == spec$cohort)
    if (spec$adjustment_set == "collapsed_demographics") {
      model_data <- subset(model_data, !is.na(education_group))
    }
  } else {
    model_data <- analysis_data
  }

  diagnostic <- data.frame(
    model = spec$model_id,
    scope = spec$scope,
    cohort = ifelse(is.na(spec$cohort), "pooled", spec$cohort),
    adjustment_set = spec$adjustment_set,
    allostatic_variant = spec$allostatic_variant,
    ari_variant = spec$ari_variant,
    n = nrow(model_data),
    events = sum(model_data$mortality_event == 1, na.rm = TRUE),
    n_strata = length(unique(model_data$survey_strata_nested)),
    n_psu = length(unique(model_data$survey_psu_nested)),
    status = "not_run",
    error = NA_character_,
    stringsAsFactors = FALSE
  )

  if (nrow(model_data) == 0 || diagnostic$events == 0) {
    diagnostic$status <- "skipped"
    diagnostic$error <- "No analyzable rows or no events"
    return(list(summary = data.frame(), diagnostic = diagnostic))
  }

  design <- svydesign(
    ids = ~survey_psu_nested,
    strata = ~survey_strata_nested,
    weights = ~survey_weight,
    nest = TRUE,
    data = model_data
  )

  rhs <- c(
    "age",
    "factor(sex)",
    "factor(race_ethnicity)",
    "current_smoker"
  )
  if (spec$adjustment_set == "collapsed_demographics") {
    rhs <- c(rhs, "factor(education_group)")
  } else {
    rhs <- c(rhs, "factor(education)")
  }
  if (isTRUE(spec$include_cohort_fixed_effect)) {
    rhs <- c(rhs, "factor(cohort)")
  }
  rhs <- c(
    rhs,
    spec$allostatic_term,
    "global_dysregulation",
    spec$ari_term
  )
  formula <- as.formula(
    paste(
      "Surv(followup_time, mortality_event) ~",
      paste(rhs, collapse = " + ")
    )
  )

  fit_result <- tryCatch(
    {
      model <- svycoxph(formula, design = design)
      summary_rows <- extract_terms(
        model,
        spec,
        c(spec$allostatic_term, "global_dysregulation", spec$ari_term)
      )
      diagnostic$status <- "ok"
      list(summary = summary_rows, diagnostic = diagnostic)
    },
    error = function(err) {
      diagnostic$status <- "error"
      diagnostic$error <- conditionMessage(err)
      list(summary = data.frame(), diagnostic = diagnostic)
    }
  )

  fit_result
}

cohorts <- sort(unique(analysis$cohort))
model_grid <- build_model_grid(cohorts)

fit_results <- lapply(seq_len(nrow(model_grid)), function(index) {
  fit_survey_model(model_grid[index, ], analysis)
})

summary_rows <- do.call(
  rbind,
  lapply(fit_results, function(result) result$summary)
)
diagnostic_rows <- do.call(
  rbind,
  lapply(fit_results, function(result) result$diagnostic)
)

legacy_name_map <- c(
  survey_pooled_empirical_allostatic_classifier_ari =
    "survey_empirical_allostatic_global_classifier_ari",
  survey_pooled_empirical_allostatic_covariance_ari =
    "survey_empirical_allostatic_global_ari",
  survey_pooled_clinical_allostatic_classifier_ari =
    "survey_clinical_allostatic_global_classifier_ari",
  survey_pooled_clinical_allostatic_covariance_ari =
    "survey_clinical_allostatic_global_ari"
)

legacy_rows <- subset(summary_rows, scope == "pooled")
legacy_rows$model <- legacy_name_map[legacy_rows$model]
legacy_rows <- legacy_rows[
  ,
  c("model", "covariate", "coef", "hazard_ratio", "robust_se", "z", "p", "ci_lower", "ci_upper")
]

dir.create("results/tables", recursive = TRUE, showWarnings = FALSE)
write.csv(
  summary_rows,
  "results/tables/survey_design_r_cox_grid_summary.csv",
  row.names = FALSE
)
write.csv(
  diagnostic_rows,
  "results/tables/survey_design_r_model_diagnostics.csv",
  row.names = FALSE
)
write.csv(
  legacy_rows,
  "results/tables/survey_design_r_cox_summary.csv",
  row.names = FALSE
)

fit_revision_pooled_model <- function(model_id, allostatic_variant, allostatic_term, ari_term) {
  design <- svydesign(
    ids = ~survey_psu_nested,
    strata = ~survey_strata_nested,
    weights = ~survey_weight,
    nest = TRUE,
    data = analysis
  )
  formula <- as.formula(
    paste(
      "Surv(followup_time, mortality_event) ~",
      paste(
        c(
          "ns(age, df = 4)",
          "factor(sex)",
          "factor(race_ethnicity)",
          "factor(education)",
          "current_smoker",
          "factor(cohort)",
          allostatic_term,
          "global_dysregulation",
          ari_term
        ),
        collapse = " + "
      )
    )
  )
  diagnostic <- data.frame(
    model = model_id,
    scope = "pooled",
    cohort = "pooled",
    adjustment_set = "full_demographics_flexible_age",
    allostatic_variant = allostatic_variant,
    ari_variant = "classifier",
    n = nrow(analysis),
    events = sum(analysis$mortality_event == 1, na.rm = TRUE),
    n_strata = length(unique(analysis$survey_strata_nested)),
    n_psu = length(unique(analysis$survey_psu_nested)),
    status = "not_run",
    error = NA_character_,
    stringsAsFactors = FALSE
  )
  tryCatch(
    {
      model <- svycoxph(formula, design = design)
      spec <- data.frame(
        model_id = model_id,
        scope = "pooled",
        cohort = NA_character_,
        adjustment_set = "full_demographics_flexible_age",
        allostatic_variant = allostatic_variant,
        ari_variant = "classifier",
        stringsAsFactors = FALSE
      )
      summary_rows <- extract_terms(
        model,
        spec,
        c(allostatic_term, "global_dysregulation", ari_term)
      )
      diagnostic$status <- "ok"
      list(summary = summary_rows, diagnostic = diagnostic)
    },
    error = function(err) {
      diagnostic$status <- "error"
      diagnostic$error <- conditionMessage(err)
      list(summary = data.frame(), diagnostic = diagnostic)
    }
  )
}

revision_specs <- data.frame(
  model = c(
    "survey_empirical_flexible_age_classifier_ari",
    "survey_clinical_flexible_age_classifier_ari",
    "survey_empirical_flexible_age_residualized_classifier_ari",
    "survey_clinical_flexible_age_residualized_classifier_ari"
  ),
  allostatic_variant = c("empirical", "clinical", "empirical", "clinical"),
  allostatic_term = c(
    "allostatic_load_fraction",
    "clinical_allostatic_load_fraction",
    "allostatic_load_fraction",
    "clinical_allostatic_load_fraction"
  ),
  ari_term = c(
    "classifier_ari_z",
    "classifier_ari_z",
    "classifier_ari_z_age_residual",
    "classifier_ari_z_age_residual"
  ),
  stringsAsFactors = FALSE
)

revision_results <- lapply(seq_len(nrow(revision_specs)), function(index) {
  spec <- revision_specs[index, ]
  fit_revision_pooled_model(
    spec$model,
    spec$allostatic_variant,
    spec$allostatic_term,
    spec$ari_term
  )
})
revision_summary_rows <- do.call(
  rbind,
  lapply(revision_results, function(result) result$summary)
)
revision_diagnostic_rows <- do.call(
  rbind,
  lapply(revision_results, function(result) result$diagnostic)
)

write.csv(
  revision_summary_rows,
  "results/tables/revision_survey_flexible_age_cox.csv",
  row.names = FALSE
)
write.csv(
  revision_diagnostic_rows,
  "results/tables/revision_survey_flexible_age_diagnostics.csv",
  row.names = FALSE
)

print(table(diagnostic_rows$status))
print(diagnostic_rows[, c("model", "scope", "cohort", "n", "events", "status", "error")])
print(revision_diagnostic_rows[, c("model", "n", "events", "status", "error")])
