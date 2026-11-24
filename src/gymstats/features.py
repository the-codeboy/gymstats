"""Feature construction for the occupancy model.

The feature builder is deliberately strict about time: everything in the
"target" group is known from the calendar or from a weather forecast; every
"origin" group is computed only from observations at or before the forecast
origin.  Lag features are masked when ``target - lag > origin``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from . import calendar as rwth_calendar
from . import data as gym_data
from . import weather as weather_data
from .config import Settings

LAG_DAYS = (1, 2, 3, 7, 14, 21, 28)
HISTORY_DAYS = 35

CALENDAR_FEATURES = [
    "in_lecture",
    "lecture_week",
    "days_from_lecture_start",
    "days_to_lecture_end",
    "exam_phase",
    "semester_break",
    "christmas_break",
    "pentecost_week",
    "public_holiday",
    "day_before_holiday",
    "day_after_holiday",
    "bridge_day",
    "carnival",
    "new_year_week",
    "gym_closed",
    "is_open",
    "minutes_since_open",
    "minutes_to_close",
    "hours_since_open",
    "hours_to_close",
]

TIME_FEATURES = [
    "tod_sin1",
    "tod_cos1",
    "tod_sin2",
    "tod_cos2",
    "tod_sin3",
    "tod_cos3",
    "dow_0",
    "dow_1",
    "dow_2",
    "dow_3",
    "dow_4",
    "dow_5",
    "dow_6",
    "is_weekend",
    "doy_sin",
    "doy_cos",
    "month_sin",
    "month_cos",
]

WEATHER_FEATURES = [
    "temperature_2m",
    "apparent_temperature",
    "precipitation",
    "precipitation_probability",
    "rain",
    "snowfall",
    "cloud_cover",
    "sunshine_duration",
    "wind_speed_10m",
    "temperature_anom_30d",
    "rain_3h",
    "day_temp_max",
    "day_temp_min",
    "day_precip",
    "day_sunshine",
    "severe_weather",
    "is_raining",
    "is_snowing",
    "weather_missing",
]

BASELINE_FEATURES = [
    "baseline",
    "baseline_ratio",
    "baseline_q10",
    "baseline_q90",
    "baseline_spread",
]

LAG_FEATURES = [
    *(f"lag{lag}d" for lag in LAG_DAYS),
    *(f"lag{lag}d_smooth" for lag in LAG_DAYS),
    "last4w_med",
    "last4w_mean",
    "last4w_median_ratio",
    "lag7d_delta",
]

ORIGIN_FEATURES = [
    "last",
    "mean30",
    "mean60",
    "mean120",
    "delta30",
    "ratio30",
    "ratio60",
    "day_ratio",
    "day_max_so_far",
    "last_obs_gap_min",
    "origin_tod",
    "horizon_min",
    "horizon_h",
    "horizon_sqrt",
    "lead_days",
    "is_same_day",
    "origin_hour",
]

FEATURE_COLUMNS = (
    TIME_FEATURES
    + CALENDAR_FEATURES
    + WEATHER_FEATURES
    + BASELINE_FEATURES
    + LAG_FEATURES
    + ORIGIN_FEATURES
)


@dataclass
class FeatureContext:
    settings: Settings
    gym: gym_data.GymSeries
    index: pd.DatetimeIndex
    calendar: pd.DataFrame
    weather: pd.DataFrame
    profiles: dict[date, pd.DataFrame]
    s10: pd.Series
    s10_raw: pd.Series
    full: pd.DataFrame

    def day_frame(self, day: date) -> pd.DataFrame:
        start = datetime(day.year, day.month, day.day)
        end = start + timedelta(days=1)
        frame = self.full.loc[start:end].copy()
        frame["y"] = self.s10_raw.reindex(frame.index)
        return frame


def _time_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    minutes = index.hour * 60 + index.minute
    tod = minutes / 1440.0
    dow = index.day_of_week
    doy = index.day_of_year
    month = index.month
    out = pd.DataFrame(index=index)
    for harmonic in (1, 2, 3):
        out[f"tod_sin{harmonic}"] = np.sin(2 * np.pi * tod * harmonic)
        out[f"tod_cos{harmonic}"] = np.cos(2 * np.pi * tod * harmonic)
    for d in range(7):
        out[f"dow_{d}"] = (dow == d).astype(float)
    out["is_weekend"] = (dow >= 5).astype(float)
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    out["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    return out


def _lookup(series: pd.Series, index: pd.DatetimeIndex, offset: timedelta) -> pd.Series:
    values = series.reindex(index - offset)
    values.index = index
    return values


def build_feature_index(first_day: date, last_day: date) -> pd.DatetimeIndex:
    parts = []
    day = first_day
    while day <= last_day:
        parts.append(
            pd.date_range(
                datetime(day.year, day.month, day.day, gym_data.DAY_START),
                datetime(day.year, day.month, day.day) + timedelta(days=1),
                freq=f"{gym_data.TRAIN_BIN_MINUTES}min",
                inclusive="left",
            )
        )
        day += timedelta(days=1)
    return parts[0].append(parts[1:]) if len(parts) > 1 else parts[0]


def build_context(
    settings: Settings,
    gym: gym_data.GymSeries,
    first_day: date,
    last_day: date,
    *,
    now: datetime | None = None,
) -> FeatureContext:
    index = build_feature_index(first_day, last_day)
    weather = weather_data.weather_frame(settings, index, now=now)
    calendar = rwth_calendar.calendar_frame(index)
    time_features = _time_features(index)

    profiles: dict[date, pd.DataFrame] = {}
    day = first_day
    while day <= last_day:
        profiles[day] = gym_data.seasonal_profile(gym.target, day)
        day += timedelta(days=1)

    baseline = pd.concat(profiles.values()).sort_index()
    baseline = baseline[~baseline.index.duplicated(keep="last")].reindex(index)

    s10 = gym.target_filled.reindex(gym.target_filled.index.union(index)).sort_index()
    s10_raw = gym.target
    smooth = s10.rolling(3, center=True, min_periods=1).mean()

    full = time_features
    if len(weather):
        full = full.join(weather, how="left")
    if len(calendar):
        full = full.join(calendar, how="left")
    for column in WEATHER_FEATURES:
        if column not in full:
            full[column] = np.nan
    for column in CALENDAR_FEATURES:
        if column not in full:
            full[column] = np.nan
    full["baseline"] = baseline["median"]
    full["baseline_q10"] = baseline["q10"]
    full["baseline_q90"] = baseline["q90"]
    full["baseline_ratio"] = full["baseline"] / 100.0
    full["baseline_spread"] = full["baseline_q90"] - full["baseline_q10"]

    for lag_days in LAG_DAYS:
        lag = _lookup(s10, index, timedelta(days=lag_days))
        smooth_lag = _lookup(smooth, index, timedelta(days=lag_days))
        full[f"lag{lag_days}d"] = lag
        full[f"lag{lag_days}d_smooth"] = smooth_lag

    four = np.vstack([full[f"lag{lag}d"].to_numpy() for lag in (7, 14, 21, 28)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with np.errstate(all="ignore"):
            full["last4w_med"] = np.nanmedian(four, axis=0)
            full["last4w_mean"] = np.nanmean(four, axis=0)
    full["last4w_median_ratio"] = full["last4w_med"] / np.maximum(full["baseline"], 5)
    full["lag7d_delta"] = full["lag7d"] - full["baseline"]
    return FeatureContext(
        settings=settings,
        gym=gym,
        index=index,
        calendar=calendar,
        weather=weather,
        profiles=profiles,
        s10=s10,
        s10_raw=s10_raw,
        full=full,
    )


def _nanmean(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else np.nan


def origin_features(ctx: FeatureContext, day: date, origin: datetime) -> dict[str, float]:
    profile = ctx.profiles.get(day)
    baseline = profile["median"] if profile is not None else pd.Series(dtype=float)
    hist = ctx.s10.loc[origin - timedelta(hours=3):origin]
    observed = hist.dropna()
    last = float(observed.iloc[-1]) if len(observed) else np.nan
    mean30 = _nanmean(observed.tail(3).to_numpy())
    mean60 = _nanmean(observed.tail(6).to_numpy())
    mean120 = _nanmean(observed.tail(12).to_numpy())
    base30 = _nanmean(baseline.loc[origin - timedelta(minutes=30):origin].to_numpy())
    base60 = _nanmean(baseline.loc[origin - timedelta(minutes=60):origin].to_numpy())
    day_start = datetime(day.year, day.month, day.day, gym_data.DAY_START)
    raw_today = ctx.s10_raw.loc[day_start:origin]
    base_today = baseline.loc[day_start:origin]
    mask = raw_today.notna() & base_today.notna()
    if mask.any():
        ratios = raw_today[mask].to_numpy() / np.maximum(base_today[mask].to_numpy(), 5)
        day_ratio = float(np.clip(np.nanmean(ratios), 0.35, 2.5))
    else:
        day_ratio = 1.0
    last_obs_time = ctx.s10_raw.loc[:origin].last_valid_index()
    gap = (origin - last_obs_time).total_seconds() / 60 if last_obs_time is not None else 999.0
    origin_tod = (origin - datetime(day.year, day.month, day.day)).total_seconds() / 86400
    return {
        "last": last,
        "mean30": mean30,
        "mean60": mean60,
        "mean120": mean120,
        "delta30": last - mean30 if np.isfinite(last) and np.isfinite(mean30) else np.nan,
        "ratio30": mean30 / max(base30, 5) if np.isfinite(mean30) and np.isfinite(base30) else np.nan,
        "ratio60": mean60 / max(base60, 5) if np.isfinite(mean60) and np.isfinite(base60) else np.nan,
        "day_ratio": day_ratio,
        "day_max_so_far": float(raw_today.max()) if raw_today.notna().any() else np.nan,
        "last_obs_gap_min": float(gap),
        "origin_tod": origin_tod,
        "origin_hour": float(origin.hour + origin.minute / 60),
    }


def _attach_origin(frame: pd.DataFrame, origin_values: dict[str, float], origin: datetime) -> pd.DataFrame:
    frame = frame.copy()
    for key, value in origin_values.items():
        if key in frame:
            frame[key] = value
        else:
            frame[key] = value
    horizon = (frame.index - origin).total_seconds() / 60
    frame["horizon_min"] = horizon
    frame["horizon_h"] = horizon / 60
    frame["horizon_sqrt"] = np.sqrt(np.maximum(horizon, 0))
    frame["lead_days"] = (frame.index.normalize() - pd.Timestamp(origin).normalize()).days
    frame["is_same_day"] = (frame["lead_days"] == 0).astype(float)
    return frame


def build_training_frame(
    ctx: FeatureContext,
    days: list[date],
    *,
    origins: tuple[int, ...] = (7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21),
    horizon_min: int = 360,
) -> pd.DataFrame:
    chunks = []
    last_day = max(days) if days else ctx.gym.last_day
    for day in days:
        frame = ctx.day_frame(day)
        if frame.empty:
            continue
        base_origin = None
        for hour in origins:
            origin = datetime(day.year, day.month, day.day, hour)
            origin_values = origin_features(ctx, day, origin)
            rows = frame.loc[frame.index > origin].copy()
            if rows.empty:
                continue
            rows = rows[(rows.index - origin).total_seconds() / 60 <= horizon_min]
            if rows.empty:
                continue
            rows = _attach_origin(rows, origin_values, origin)
            rows["origin"] = origin
            rows["day"] = day
            rows = rows[rows["y"].notna()]
            if rows.empty:
                continue
            age_days = max(0, (last_day - day).days)
            rows["weight"] = float(np.exp(-age_days / 365.0))
            chunks.append(rows)
    if not chunks:
        columns = [*FEATURE_COLUMNS, "y", "weight", "origin", "day"]
        return pd.DataFrame(columns=columns)
    result = pd.concat(chunks, axis=0)
    result = result.replace([np.inf, -np.inf], np.nan)
    return result


def build_prediction_frame(
    ctx: FeatureContext,
    target_day: date,
    origin: datetime,
) -> pd.DataFrame:
    frame = ctx.day_frame(target_day)
    if frame.empty:
        return frame
    origin_values = origin_features(ctx, target_day, origin)
    rows = frame.loc[frame.index > origin].copy()
    if rows.empty:
        return rows
    rows = _attach_origin(rows, origin_values, origin)
    # Mask any lag whose source timestamp would be after the forecast origin.
    for lag_days in LAG_DAYS:
        source = rows.index - pd.Timedelta(days=lag_days)
        missing = source > pd.Timestamp(origin)
        rows.loc[missing, f"lag{lag_days}d"] = np.nan
        rows.loc[missing, f"lag{lag_days}d_smooth"] = np.nan
    rows["origin"] = origin
    rows["day"] = target_day
    return rows


def feature_matrix(frame: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    columns = list(columns) if columns is not None else list(FEATURE_COLUMNS)
    out = pd.DataFrame(index=frame.index)
    for column in columns:
        out[column] = pd.to_numeric(frame[column], errors="coerce") if column in frame else np.nan
    return out.astype("float64")


def training_days(ctx: FeatureContext, *, max_days: int | None = None) -> list[date]:
    days = sorted(ctx.profiles)
    if max_days:
        days = days[-max_days:]
    # The first eight weeks have no seasonal baseline; exclude them.
    return [d for d in days if np.isfinite(ctx.profiles[d]["median"].to_numpy(dtype=float)).any()]
