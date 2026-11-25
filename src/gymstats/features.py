"""Feature construction for the occupancy model.

The feature builder is deliberately strict about time:

* target-time features (calendar, time harmonics, weather forecast) are known
  at the forecast origin;
* origin/nowcast features use observations at or before the origin only;
* same-slot lags are only kept when ``target - lag > origin``.  The mask is
  applied per row, after the origin is attached, and the derived lag aggregates
  are recomputed from the masked values.

Training can use multiple origins per target day (same day plus previous days).
Weather is attached per origin with the archived previous-run forecast for that
lead, so a row never sees the weather that was observed after its origin.
"""

from __future__ import annotations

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
MAX_HORIZON_MIN = 7 * 24 * 60

CALENDAR_FEATURES = [
    "in_lecture",
    "lecture_week",
    "days_from_lecture_start",
    "days_to_lecture_end",
    "days_since_lecture_end",
    "days_to_next_lecture",
    "exam_phase",
    "exam_window",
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

WEATHER_FEATURES = list(weather_data.WEATHER_FEATURE_COLUMNS)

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
    "mean15",
    "mean30",
    "mean60",
    "mean120",
    "mean45",
    "delta30",
    "delta60",
    "ratio30",
    "ratio60",
    "ratio120",
    "obs_60",
    "day_ratio",
    "day_mean_so_far",
    "day_max_so_far",
    "origin_day_ratio",
    "origin_day_max",
    "origin_day_mean",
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

GROUP_COLUMNS: dict[str, tuple[str, ...]] = {
    "time": tuple(TIME_FEATURES),
    "calendar": tuple(CALENDAR_FEATURES),
    "weather": tuple(WEATHER_FEATURES),
    "baseline": tuple(BASELINE_FEATURES),
    "lag": tuple(LAG_FEATURES),
    "origin": tuple(ORIGIN_FEATURES),
}


@dataclass(frozen=True)
class OriginRule:
    lead_days: int
    hours: tuple[int, ...]
    stride_min: int = 10


#: Origins used for a multi-horizon production model.  Same-day origins cover
#: intraday nowcasting, previous-day origins teach evening-to-full-day and
#: day-ahead forecasts, and the older origins cover the 3-day horizon.
FULL_ORIGIN_RULES: tuple[OriginRule, ...] = (
    OriginRule(0, (7, 11, 15, 19), 10),
    OriginRule(1, (7, 19), 30),
    OriginRule(2, (7,), 30),
    OriginRule(3, (7,), 60),
    OriginRule(6, (7,), 120),
)
QUICK_ORIGIN_RULES: tuple[OriginRule, ...] = (
    OriginRule(0, (8, 12, 16, 20), 20),
    OriginRule(1, (8, 20), 60),
    OriginRule(2, (8,), 60),
    OriginRule(6, (7,), 120),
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
    weather_mode: str = "production"
    lead_weather: dict[int, pd.DataFrame] | None = None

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
    weather_mode: str = "production",
    profile_days: set[date] | None = None,
) -> FeatureContext:
    """Build the shared calendar/baseline/lag context.

    ``weather_mode`` is ``production`` (observed up to ``now``, forecast after
    it), ``observed`` (reanalysis proxy for an ablation) or ``lead`` (weather is
    attached per training origin from the previous-runs archive).

    ``profile_days`` limits the expensive eight-week seasonal profiles to the
    days whose baseline is actually used.  Prediction only needs the target and
    origin day; training leaves it unset and profiles every day.
    """
    index = build_feature_index(first_day, last_day)
    if weather_mode == "lead":
        weather = pd.DataFrame(index=index)
        lead_weather = (
            weather_data.lead_weather_frames(settings, index) if settings.weather_enabled else {}
        )
    else:
        weather = weather_data.weather_frame(settings, index, now=now, source=weather_mode)
        lead_weather = {}
    calendar = rwth_calendar.calendar_frame(index)
    time_features = _time_features(index)

    profiles: dict[date, pd.DataFrame] = {}
    days_to_profile = sorted(profile_days) if profile_days is not None else []
    if profile_days is None:
        day = first_day
        while day <= last_day:
            days_to_profile.append(day)
            day += timedelta(days=1)
    for day in days_to_profile:
        profiles[day] = gym_data.seasonal_profile(gym.target, day)

    baseline = (
        pd.concat(profiles.values()).sort_index()
        if profiles
        else pd.DataFrame(index=index, columns=["q10", "median", "q90"], dtype=float)
    )
    baseline = baseline[~baseline.index.duplicated(keep="last")].reindex(index)

    # Lags come from the full observation series, not from the (possibly
    # compact) target index.  Raw values only: interpolation could borrow a
    # value from after the forecast origin at a gap edge.
    s10 = gym.target.reindex(index)
    s10_raw = gym.target
    smooth = s10_raw.rolling(2, min_periods=1).mean()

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
        lag = _lookup(s10_raw, index, timedelta(days=lag_days))
        smooth_lag = _lookup(smooth, index, timedelta(days=lag_days))
        full[f"lag{lag_days}d"] = lag
        full[f"lag{lag_days}d_smooth"] = smooth_lag

    _recompute_lag_aggregates(full)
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
        weather_mode=weather_mode,
        lead_weather=lead_weather,
    )


def _nanmean(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else np.nan


def _profile_ratio(
    raw: pd.Series,
    profile: pd.DataFrame | None,
    start: datetime,
    origin: datetime,
) -> tuple[float, float, float]:
    """Mean/max/ratio of observations from ``start`` to ``origin`` vs profile."""
    if profile is None or len(profile) == 0:
        return np.nan, np.nan, 1.0
    observed = raw.loc[start:origin]
    baseline = profile["median"].loc[start:origin]
    observed = observed.dropna()
    if observed.empty:
        return np.nan, np.nan, 1.0
    values = observed.to_numpy(dtype=float)
    baseline_values = baseline.reindex(observed.index).to_numpy(dtype=float)
    finite = np.isfinite(baseline_values)
    if finite.any():
        ratios = values[finite] / np.maximum(baseline_values[finite], 5.0)
        ratio = float(np.clip(np.nanmean(ratios), 0.25, 3.0))
    else:
        ratio = 1.0
    return float(values.mean()), float(values.max()), ratio


def origin_features(ctx: FeatureContext, day: date, origin: datetime) -> dict[str, float]:
    """Nowcast features from observations at or before ``origin`` only."""
    origin_day = origin.date()
    target_start = datetime(day.year, day.month, day.day)
    origin_start = datetime(origin.year, origin.month, origin.day)
    hist = ctx.s10_raw.loc[origin - timedelta(hours=3):origin]
    observed = hist.dropna()
    last = float(observed.iloc[-1]) if len(observed) else np.nan
    mean15 = _nanmean(observed.tail(2).to_numpy())
    mean30 = _nanmean(observed.tail(3).to_numpy())
    mean45 = _nanmean(observed.tail(5).to_numpy())
    mean60 = _nanmean(observed.tail(6).to_numpy())
    mean120 = _nanmean(observed.tail(12).to_numpy())
    obs_60 = float(len(observed.tail(6)))
    last_obs_time = ctx.s10_raw.loc[origin - timedelta(hours=24):origin].last_valid_index()
    gap = (origin - last_obs_time).total_seconds() / 60 if last_obs_time is not None else 999.0
    origin_tod = (origin - origin_start).total_seconds() / 86400

    origin_day_mean, origin_day_max, origin_day_ratio = _profile_ratio(
        ctx.s10_raw, ctx.profiles.get(origin_day), origin_start, origin
    )
    if origin_day == day:
        day_mean, day_max, day_ratio = _profile_ratio(
            ctx.s10_raw, ctx.profiles.get(day), target_start, origin
        )
    else:
        # A previous-day origin has no information about the target day yet.
        day_mean, day_max, day_ratio = np.nan, np.nan, 1.0

    base30 = _nanmean(ctx.profiles.get(day, pd.DataFrame())["median"].loc[
        origin - timedelta(minutes=30):origin
    ].to_numpy()) if day in ctx.profiles else np.nan
    base60 = _nanmean(ctx.profiles.get(day, pd.DataFrame())["median"].loc[
        origin - timedelta(minutes=60):origin
    ].to_numpy()) if day in ctx.profiles else np.nan
    base120 = _nanmean(ctx.profiles.get(day, pd.DataFrame())["median"].loc[
        origin - timedelta(minutes=120):origin
    ].to_numpy()) if day in ctx.profiles else np.nan
    return {
        "last": last,
        "mean15": mean15,
        "mean30": mean30,
        "mean45": mean45,
        "mean60": mean60,
        "mean120": mean120,
        "delta30": last - mean30 if np.isfinite(last) and np.isfinite(mean30) else np.nan,
        "delta60": mean30 - mean60 if np.isfinite(mean30) and np.isfinite(mean60) else np.nan,
        "ratio30": mean30 / max(base30, 5.0) if np.isfinite(mean30) and np.isfinite(base30) else np.nan,
        "ratio60": mean60 / max(base60, 5.0) if np.isfinite(mean60) and np.isfinite(base60) else np.nan,
        "ratio120": mean120 / max(base120, 5.0) if np.isfinite(mean120) and np.isfinite(base120) else np.nan,
        "obs_60": obs_60,
        "day_ratio": day_ratio,
        "day_mean_so_far": day_mean,
        "day_max_so_far": day_max,
        "origin_day_ratio": origin_day_ratio,
        "origin_day_max": origin_day_max,
        "origin_day_mean": origin_day_mean,
        "last_obs_gap_min": float(gap),
        "origin_tod": origin_tod,
        "origin_hour": float(origin.hour + origin.minute / 60),
    }


def _attach_origin(frame: pd.DataFrame, origin_values: dict[str, float], origin: datetime) -> pd.DataFrame:
    frame = frame.copy()
    for key, value in origin_values.items():
        frame[key] = value
    horizon = (frame.index - origin).total_seconds() / 60
    frame["horizon_min"] = horizon
    frame["horizon_h"] = horizon / 60
    frame["horizon_sqrt"] = np.sqrt(np.maximum(horizon, 0))
    frame["lead_days"] = (frame.index.normalize() - pd.Timestamp(origin).normalize()).days
    frame["is_same_day"] = (frame["lead_days"] == 0).astype(float)
    return frame


def _attach_weather(
    frame: pd.DataFrame,
    ctx: FeatureContext,
    *,
    origin: datetime,
    target_day: date,
) -> pd.DataFrame:
    """Attach target-time weather that was available at ``origin``."""
    frame = frame.copy()
    if len(frame) == 0 or not ctx.settings.weather_enabled:
        for column in WEATHER_FEATURES:
            frame[column] = np.nan
        frame["weather_missing"] = 1.0
        frame["weather_daily_missing"] = 1.0
        return frame
    if ctx.weather_mode != "lead":
        for column in WEATHER_FEATURES:
            frame[column] = ctx.full[column].reindex(frame.index) if column in ctx.full else np.nan
        return frame

    # A forecast with lead L is issued L * 24h before the valid time.  Choose
    # the smallest lead that was issued at or before the origin for *this row*;
    # using the calendar-day difference would silently use a run issued later
    # in the day for target rows late in the day.
    horizon_hours = (frame.index - pd.Timestamp(origin)).total_seconds() / 3600.0
    leads = np.ceil(np.maximum(horizon_hours, 0.0) / 24.0).astype(int)
    leads = np.clip(leads, 1, max(weather_data.LEAD_DAYS))
    frame["weather_lead_days"] = leads.astype(float)
    available = sorted((ctx.lead_weather or {}).keys())
    for column in WEATHER_FEATURES:
        values = np.full(len(frame), np.nan)
        for lead in np.unique(leads):
            mask = leads == lead
            source_lead = next((candidate for candidate in available if candidate >= lead), None)
            source = (ctx.lead_weather or {}).get(source_lead) if source_lead is not None else None
            if source is not None and column in source:
                values[mask] = source[column].reindex(frame.index[mask]).to_numpy(dtype=float)
        frame[column] = values
    frame["weather_missing"] = frame["temperature_2m"].isna().astype(float)
    frame["weather_daily_missing"] = frame["day_temp_max"].isna().astype(float)
    return frame


def _recompute_lag_aggregates(frame: pd.DataFrame) -> None:
    columns = [f"lag{lag}d" for lag in (7, 14, 21, 28)]
    if not all(column in frame for column in columns):
        return
    values = frame[columns]
    counts = values.notna().sum(axis=1).to_numpy()
    med = values.median(axis=1, skipna=True).to_numpy(dtype=float)
    mean = values.mean(axis=1, skipna=True).to_numpy(dtype=float)
    med = np.where(counts >= 2, med, np.nan)
    mean = np.where(counts >= 2, mean, np.nan)
    frame["last4w_med"] = med
    frame["last4w_mean"] = mean
    frame["last4w_median_ratio"] = med / np.maximum(frame["baseline"].to_numpy(dtype=float), 5.0)
    lag7 = frame["lag7d"].to_numpy(dtype=float) if "lag7d" in frame else np.full(len(frame), np.nan)
    frame["lag7d_delta"] = lag7 - frame["baseline"].to_numpy(dtype=float)


def mask_lags(frame: pd.DataFrame, origin: datetime) -> pd.DataFrame:
    """Apply the strict same-slot lag mask for one origin.

    A lag is masked when its source is after the origin:
    ``target - lag > origin``.  Equality is allowed because the value at the
    origin itself is known at forecast time; anything later is future data.
    """
    frame = frame.copy()
    origin_ts = pd.Timestamp(origin)
    for lag_days in LAG_DAYS:
        source = frame.index - timedelta(days=lag_days)
        mask = source > origin_ts
        lag_column = f"lag{lag_days}d"
        smooth_column = f"{lag_column}_smooth"
        if lag_column in frame:
            frame.loc[mask, lag_column] = np.nan
        if smooth_column in frame:
            frame.loc[mask, smooth_column] = np.nan
    _recompute_lag_aggregates(frame)
    return frame


def _rules_for(origins: tuple[int, ...] | None, quick: bool) -> tuple[OriginRule, ...]:
    if origins is not None:
        return (OriginRule(0, tuple(origins), 10),)
    return QUICK_ORIGIN_RULES if quick else FULL_ORIGIN_RULES


def build_training_frame(
    ctx: FeatureContext,
    days: list[date],
    *,
    origins: tuple[int, ...] | None = None,
    horizon_min: int | None = MAX_HORIZON_MIN,
    rules: tuple[OriginRule, ...] | None = None,
    quick: bool = False,
) -> pd.DataFrame:
    """Build a rectangular training frame over target days and origins.

    The default is a multi-origin schedule (same day plus 1-3 days ahead) so
    the model learns the full production horizon, not just the next six hours.
    """
    chunks = []
    rules = rules or _rules_for(origins, quick)
    last_day = max(days) if days else ctx.gym.last_day
    for day in days:
        frame = ctx.day_frame(day)
        if frame.empty:
            continue
        for rule in rules:
            origin_day = day - timedelta(days=rule.lead_days)
            for hour in rule.hours:
                origin = datetime(origin_day.year, origin_day.month, origin_day.day, hour)
                rows = frame.loc[frame.index > origin].copy()
                if rows.empty:
                    continue
                if horizon_min is not None:
                    rows = rows[(rows.index - origin).total_seconds() / 60 <= horizon_min]
                if rows.empty:
                    continue
                if rule.stride_min > gym_data.TRAIN_BIN_MINUTES:
                    rows = rows[(rows.index.minute % rule.stride_min) == 0]
                if rows.empty:
                    continue
                rows = _attach_origin(rows, origin_features(ctx, day, origin), origin)
                rows = _attach_weather(rows, ctx, origin=origin, target_day=day)
                rows = mask_lags(rows, origin)
                rows["origin"] = origin
                rows["day"] = day
                rows = rows[rows["y"].notna()]
                if rows.empty:
                    continue
                age_days = max(0, (last_day - day).days)
                rows["weight"] = recency_weights(np.array([age_days]))[0]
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
    if ctx.weather_mode != "lead":
        # Production/observed context already carries the aligned weather.
        for column in WEATHER_FEATURES:
            rows[column] = ctx.full[column].reindex(rows.index) if column in ctx.full else np.nan
    else:
        rows = _attach_weather(rows, ctx, origin=origin, target_day=target_day)
    rows = mask_lags(rows, origin)
    rows["origin"] = origin
    rows["day"] = target_day
    return rows


def feature_matrix(frame: pd.DataFrame, columns: tuple[str, ...] | list[str] | None = None) -> pd.DataFrame:
    columns = tuple(columns or FEATURE_COLUMNS)
    data = {
        column: pd.to_numeric(frame[column], errors="coerce") if column in frame else np.nan
        for column in columns
    }
    return pd.DataFrame(data, index=frame.index, dtype="float64")


def select_active_features(
    frame: pd.DataFrame,
    columns: tuple[str, ...] | list[str] | None = None,
    *,
    min_non_null: int = 10,
    min_unique: int = 2,
) -> tuple[str, ...]:
    """Drop columns that are absent, all-NaN or constant on the training data.

    HistGradientBoosting cannot bin an all-NaN column in current scikit-learn
    versions, and constant columns add no signal.  Selecting on the training
    block only keeps the test block honest.
    """
    active: list[str] = []
    for column in columns or FEATURE_COLUMNS:
        if column not in frame:
            continue
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        if len(values) < min_non_null:
            continue
        if values.nunique() < min_unique:
            continue
        active.append(column)
    return tuple(active)


def training_days(ctx: FeatureContext, *, max_days: int | None = None) -> list[date]:
    days = sorted(ctx.profiles)
    if max_days:
        days = days[-max_days:]
    # The first eight weeks have no seasonal baseline; exclude them.
    return [d for d in days if np.isfinite(ctx.profiles[d]["median"].to_numpy(dtype=float)).any()]


def recency_weights(
    age_days: np.ndarray | pd.Series,
    *,
    half_life_days: float = 365.0,
    floor: float = 0.05,
) -> np.ndarray:
    values = np.asarray(age_days, dtype=float)
    return np.maximum(np.power(0.5, np.maximum(values, 0.0) / half_life_days), floor)


def set_recency_weights(frame: pd.DataFrame, reference_day: date) -> pd.DataFrame:
    """Recency weights relative to a fold/cutoff date (in place on a copy)."""
    frame = frame.copy()
    if "day" not in frame:
        return frame
    age = np.array([max(0, (reference_day - d).days) for d in frame["day"]])
    frame["weight"] = recency_weights(age)
    return frame
