"""Statistical summaries and model comparison utilities."""

import pandas as pd


def standardize(series: pd.Series) -> pd.Series:
    """Return a z-standardized version of a numeric series."""
    return (series - series.mean()) / series.std(ddof=0)
