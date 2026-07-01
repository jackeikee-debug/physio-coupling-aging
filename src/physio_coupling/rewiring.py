"""Age-Rewiring Index calculation methods."""

import numpy as np
import pandas as pd

from physio_coupling.utils import ensure_columns


def estimate_group_covariance(
    df: pd.DataFrame,
    columns: list[str],
    regularization: float = 1e-3,
    method: str = "empirical",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Estimate a regularized covariance matrix for selected score columns."""
    ensure_columns(df.columns, columns)
    complete = df[columns].dropna().astype(float)
    if len(complete) < 2:
        raise ValueError("At least two complete rows are required to estimate covariance")
    if method == "empirical":
        covariance = complete.cov()
    elif method == "graphical_lasso":
        covariance = _graphical_lasso_covariance(complete, alpha=alpha)
    else:
        raise ValueError(f"Unsupported covariance method: {method}")
    covariance = covariance + np.eye(len(columns)) * regularization
    return pd.DataFrame(covariance, index=columns, columns=columns)


def compute_ari_table(
    df: pd.DataFrame,
    score_columns: list[str],
    system_score_method: str,
    covariance_method: str = "empirical",
    young_label: str = "20-39",
    old_label: str = "70+",
) -> pd.DataFrame:
    """Compute covariance-likelihood and classifier ARI columns with metadata."""
    ensure_columns(df.columns, ["age_stratum", *score_columns])
    young = df.loc[df["age_stratum"] == young_label]
    old = df.loc[df["age_stratum"] == old_label]
    young_covariance = estimate_group_covariance(
        young,
        score_columns,
        regularization=1e-3,
        method=covariance_method,
    )
    old_covariance = estimate_group_covariance(
        old,
        score_columns,
        regularization=1e-3,
        method=covariance_method,
    )

    result = df.copy()
    result["system_score_method"] = system_score_method
    result["covariance_method"] = covariance_method
    result["ari_raw"] = covariance_likelihood_ari(result[score_columns], young_covariance, old_covariance)
    result["ari_z"] = standardize_ari(result["ari_raw"])
    result["classifier_ari_probability"] = classifier_probability_ari(
        result[score_columns],
        result["age_stratum"],
        old_label=old_label,
    )
    result["classifier_ari_z"] = standardize_ari(result["classifier_ari_probability"])
    return result


def covariance_likelihood_ari(
    system_scores: pd.DataFrame,
    young_covariance: pd.DataFrame,
    old_covariance: pd.DataFrame,
) -> pd.Series:
    """Placeholder for covariance-likelihood Age-Rewiring Index."""
    columns = list(young_covariance.columns)
    ensure_columns(system_scores.columns, columns)
    young_covariance = _ensure_covariance_labels(young_covariance, columns)
    old_covariance = _ensure_covariance_labels(old_covariance, columns)
    old_covariance = old_covariance.loc[columns, columns]
    young_covariance = young_covariance.loc[columns, columns]

    young_loglik = _zero_mean_gaussian_loglik(system_scores[columns], young_covariance)
    old_loglik = _zero_mean_gaussian_loglik(system_scores[columns], old_covariance)
    return old_loglik - young_loglik


def standardize_ari(values: pd.Series) -> pd.Series:
    """Standardize ARI to mean 0 and sample SD 1."""
    mean = values.mean(skipna=True)
    std = values.std(skipna=True, ddof=1)
    if pd.isna(std) or std == 0:
        raise ValueError("Cannot standardize ARI with zero or missing standard deviation")
    return (values - mean) / std


def classifier_probability_ari(
    system_scores: pd.DataFrame,
    age_group_labels: pd.Series,
    old_label: str = "70+",
) -> pd.Series:
    """Placeholder for classifier-probability Age-Rewiring Index."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    labels = age_group_labels.reindex(system_scores.index)
    complete_mask = system_scores.notna().all(axis=1) & labels.notna()
    if complete_mask.sum() < 2:
        raise ValueError("At least two complete labeled rows are required")

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=7),
    )
    model.fit(system_scores.loc[complete_mask], labels.loc[complete_mask])
    classifier = model.named_steps["logisticregression"]
    classes = list(classifier.classes_)
    if old_label not in classes:
        raise ValueError(f"old_label {old_label!r} was not present in training labels")
    old_index = classes.index(old_label)

    result = pd.Series(np.nan, index=system_scores.index, dtype=float)
    prediction_mask = system_scores.notna().all(axis=1)
    result.loc[prediction_mask] = model.predict_proba(system_scores.loc[prediction_mask])[:, old_index]
    return result


def leave_one_group_out_classifier_ari(
    system_scores: pd.DataFrame,
    age_group_labels: pd.Series,
    group_labels: pd.Series,
    old_label: str = "70+",
) -> tuple[pd.Series, pd.DataFrame]:
    """Predict old-group probability for each group using models trained on other groups."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    labels = age_group_labels.reindex(system_scores.index)
    groups = group_labels.reindex(system_scores.index)
    ensure_columns(system_scores.columns, list(system_scores.columns))

    result = pd.Series(np.nan, index=system_scores.index, dtype=float)
    diagnostics = []
    for held_out_group in sorted(groups.dropna().unique()):
        train_mask = (groups != held_out_group) & groups.notna() & labels.notna() & system_scores.notna().all(axis=1)
        predict_mask = (groups == held_out_group) & groups.notna() & system_scores.notna().all(axis=1)
        training_groups = sorted(str(group) for group in groups.loc[train_mask].dropna().unique())
        row = {
            "held_out_group": str(held_out_group),
            "training_groups": "; ".join(training_groups),
            "n_train": int(train_mask.sum()),
            "n_predicted": int(predict_mask.sum()),
            "old_label_present": bool((labels.loc[train_mask] == old_label).any()),
            "n_training_classes": int(labels.loc[train_mask].nunique()),
        }
        if row["n_train"] < 2 or row["n_training_classes"] < 2 or not row["old_label_present"]:
            diagnostics.append(row)
            continue

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=7),
        )
        model.fit(system_scores.loc[train_mask], labels.loc[train_mask])
        classifier = model.named_steps["logisticregression"]
        classes = list(classifier.classes_)
        if old_label not in classes:
            diagnostics.append(row)
            continue
        old_index = classes.index(old_label)
        if predict_mask.any():
            result.loc[predict_mask] = model.predict_proba(system_scores.loc[predict_mask])[:, old_index]
        diagnostics.append(row)

    return result, pd.DataFrame(diagnostics)


def _graphical_lasso_covariance(complete: pd.DataFrame, alpha: float) -> pd.DataFrame:
    import warnings

    from sklearn.covariance import GraphicalLasso
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.preprocessing import StandardScaler

    fitted = None
    scaler = StandardScaler()
    scaled = scaler.fit_transform(complete.to_numpy(dtype=float))
    for candidate_alpha in [alpha, alpha * 10, alpha * 100]:
        candidate = GraphicalLasso(alpha=candidate_alpha, max_iter=1000)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                candidate.fit(scaled)
            fitted = candidate
            break
        except FloatingPointError:
            continue
    if fitted is None:
        raise ValueError("Graphical lasso covariance estimation failed")
    scale = np.diag(scaler.scale_)
    covariance = scale @ fitted.covariance_ @ scale
    return pd.DataFrame(covariance, index=complete.columns, columns=complete.columns)


def _zero_mean_gaussian_loglik(values: pd.DataFrame, covariance: pd.DataFrame) -> pd.Series:
    covariance_array = covariance.to_numpy(dtype=float)
    sign, logdet = np.linalg.slogdet(covariance_array)
    if sign <= 0:
        raise ValueError("Covariance matrix must be positive definite after regularization")

    inverse = np.linalg.pinv(covariance_array)
    result = pd.Series(np.nan, index=values.index, dtype=float)
    complete_mask = values.notna().all(axis=1)
    complete_values = values.loc[complete_mask].to_numpy(dtype=float)
    quadratic = np.einsum("ij,jk,ik->i", complete_values, inverse, complete_values)
    n_features = covariance_array.shape[0]
    result.loc[complete_mask] = -0.5 * (n_features * np.log(2 * np.pi) + logdet + quadratic)
    return result


def _ensure_covariance_labels(covariance: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    if list(covariance.index) == list(range(len(columns))):
        covariance = covariance.copy()
        covariance.index = columns
    return covariance
