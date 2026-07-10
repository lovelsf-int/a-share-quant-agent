from __future__ import annotations

import numpy as np
import pandas as pd


def recency_sample_weight(
    frame: pd.DataFrame,
    *,
    date_col: str = "date",
    half_life_days: float | None = None,
    min_weight: float = 0.05,
) -> np.ndarray | None:
    """Return exponentially decayed sample weights by row date.

    A-share regimes change quickly. This helper lets training keep all history
    while giving more influence to recent rows when a half-life is configured.
    """

    if half_life_days is None:
        return None
    if half_life_days <= 0:
        raise ValueError("half_life_days must be positive when provided")
    if not 0.0 <= min_weight <= 1.0:
        raise ValueError("min_weight must be between 0 and 1")
    if date_col not in frame.columns:
        raise ValueError(f"Missing date column for recency weights: {date_col}")

    dates = pd.to_datetime(frame[date_col], errors="coerce")
    if dates.isna().any():
        raise ValueError("Cannot build recency weights with unparseable dates")

    age_days = (dates.max() - dates).dt.days.astype(float)
    weights = np.power(0.5, age_days / float(half_life_days))
    return np.clip(weights, float(min_weight), 1.0).to_numpy(dtype=float)
