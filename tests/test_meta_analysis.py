import math

import pandas as pd

from physio_coupling.meta_analysis import summarize_cox_sensitivity_meta_analysis


def test_summarize_cox_sensitivity_meta_analysis_pools_ari_terms_by_method():
    rows = [
        {
            "cohort": "continuous_1999_2000",
            "system_score_method": "zscore_aggregate",
            "covariance_method": "empirical",
            "penalizer": 0.2,
            "model": "age_sex_allostatic_global_classifier_ari",
            "covariate": "classifier_ari_z",
            "coef": math.log(1.20),
            "hazard_ratio": 1.20,
            "ci_lower": 1.10,
            "ci_upper": 1.30,
            "p": 0.001,
        },
        {
            "cohort": "continuous_2001_2002",
            "system_score_method": "zscore_aggregate",
            "covariance_method": "empirical",
            "penalizer": 0.2,
            "model": "age_sex_allostatic_global_classifier_ari",
            "covariate": "classifier_ari_z",
            "coef": math.log(1.30),
            "hazard_ratio": 1.30,
            "ci_lower": 1.18,
            "ci_upper": 1.43,
            "p": 0.001,
        },
        {
            "cohort": "continuous_1999_2000",
            "system_score_method": "zscore_aggregate",
            "covariance_method": "empirical",
            "penalizer": 0.2,
            "model": "age_sex_allostatic_global_ari",
            "covariate": "age",
            "coef": math.log(1.04),
            "hazard_ratio": 1.04,
            "ci_lower": 1.02,
            "ci_upper": 1.06,
            "p": 0.001,
        },
    ]

    result = summarize_cox_sensitivity_meta_analysis(pd.DataFrame(rows))

    assert len(result) == 1
    pooled = result.iloc[0]
    assert pooled["covariate"] == "classifier_ari_z"
    assert pooled["n_cohorts"] == 2
    assert 1.20 < pooled["fixed_hazard_ratio"] < 1.30
    assert pooled["fixed_ci_lower"] < pooled["fixed_hazard_ratio"] < pooled["fixed_ci_upper"]
    assert pooled["random_ci_lower"] < pooled["random_hazard_ratio"] < pooled["random_ci_upper"]
    assert 0 <= pooled["i2"] <= 1


def test_summarize_cox_sensitivity_meta_analysis_keeps_single_cohort_rows():
    df = pd.DataFrame(
        [
            {
                "cohort": "continuous_1999_2000",
                "system_score_method": "mahalanobis",
                "covariance_method": "graphical_lasso",
                "penalizer": 0.2,
                "model": "age_sex_allostatic_global_ari",
                "covariate": "ari_z",
                "coef": math.log(0.95),
                "hazard_ratio": 0.95,
                "ci_lower": 0.90,
                "ci_upper": 1.00,
                "p": 0.05,
            }
        ]
    )

    result = summarize_cox_sensitivity_meta_analysis(df)

    assert result.loc[0, "n_cohorts"] == 1
    assert result.loc[0, "tau2"] == 0
    assert result.loc[0, "i2"] == 0
    assert result.loc[0, "fixed_hazard_ratio"] == result.loc[0, "random_hazard_ratio"]
