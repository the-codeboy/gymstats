"""Seasonal fallback used before the first model is trained."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from .. import data as gym_data
from ..config import Settings


def baseline_predictions(settings: Settings, gym: gym_data.GymSeries, target_day: date, origin: datetime) -> pd.DataFrame:
    profile = gym_data.seasonal_profile(gym.target, target_day)
    frame = profile.copy()
    frame.index.name = "timestamp"
    frame = frame[frame.index > origin]
    median = frame["median"].to_numpy(dtype=float)
    q10 = frame["q10"].to_numpy(dtype=float)
    q90 = frame["q90"].to_numpy(dtype=float)
    # Fall back to last week's observed values where the profile is missing.
    last_week = gym.target.reindex(frame.index - timedelta(days=7)).to_numpy(dtype=float)
    median = np.where(np.isfinite(median), median, last_week)
    q10 = np.where(np.isfinite(q10), q10, median)
    q90 = np.where(np.isfinite(q90), q90, median)
    median = np.clip(np.nan_to_num(median, nan=0.0), 0, settings.max_capacity)
    q10 = np.clip(np.nan_to_num(q10, nan=median), 0, settings.max_capacity)
    q90 = np.clip(np.nan_to_num(q90, nan=median), 0, settings.max_capacity)
    values = np.sort(np.vstack([q10, median, q90]), axis=0)
    return pd.DataFrame({"q10": values[0], "q50": values[1], "q90": values[2]}, index=frame.index)
