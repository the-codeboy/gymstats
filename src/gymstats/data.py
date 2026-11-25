"""Loading and cleaning the observation time series."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import calendar as rwth_calendar
from . import db
from .config import Settings

BIN_MINUTES = 5
TRAIN_BIN_MINUTES = 10
DAY_START = 6
DAY_END = 24
BINS_PER_DAY_5 = 24 * 60 // BIN_MINUTES
BINS_PER_DAY_10 = 24 * 60 // TRAIN_BIN_MINUTES


@dataclass(frozen=True)
class GymSeries:
    raw: pd.Series  # 5-minute means, NaN where no observation
    filled: pd.Series  # short gaps interpolated, 5-minute grid
    target: pd.Series  # 10-minute means used for modelling
    target_filled: pd.Series  # short gaps interpolated, 10-minute grid
    first_day: date
    last_day: date

    def slots(self, day: date, *, start_hour: int = DAY_START) -> pd.DatetimeIndex:
        start = datetime(day.year, day.month, day.day, start_hour)
        end = datetime(day.year, day.month, day.day) + timedelta(days=1)
        return pd.date_range(start, end, freq=f"{TRAIN_BIN_MINUTES}min", inclusive="left")

    def target_slots(self, day: date, *, start_hour: int = DAY_START) -> pd.Series:
        return self.target.reindex(self.slots(day, start_hour=start_hour))


def _clean_rows(rows: list[tuple[datetime, int]], capacity: int) -> pd.Series:
    if not rows:
        return pd.Series(dtype="float64")
    frame = pd.DataFrame(rows, columns=["timestamp", "people"])
    frame = frame.drop_duplicates("timestamp", keep="last")
    frame["people"] = pd.to_numeric(frame["people"], errors="coerce").clip(0, capacity)
    series = frame.set_index("timestamp")["people"].sort_index()
    return series.resample(f"{BIN_MINUTES}min").mean()


def load_series(
    settings: Settings,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
) -> GymSeries:
    rows = db.fetch_all_observations(settings.db_path, start=start)
    raw = _clean_rows(rows, settings.max_capacity)
    if raw.empty:
        return GymSeries(
            raw=pd.Series(dtype="float64"),
            filled=pd.Series(dtype="float64"),
            target=pd.Series(dtype="float64"),
            target_filled=pd.Series(dtype="float64"),
            first_day=date.today(),
            last_day=date.today(),
        )
    first = raw.index.min().normalize()
    last = raw.index.max().normalize() + timedelta(days=1)
    grid = pd.date_range(first, last, freq=f"{BIN_MINUTES}min", inclusive="left")
    raw = raw.reindex(grid)
    filled = raw.interpolate(limit=3, limit_area="inside")  # up to 15 minutes
    target = raw.resample(f"{TRAIN_BIN_MINUTES}min").mean()
    target_filled = filled.resample(f"{TRAIN_BIN_MINUTES}min").mean().interpolate(limit=2, limit_area="inside")
    if end is not None:
        cutoff = datetime(end.year, end.month, end.day)
        raw = raw.loc[:cutoff]
        filled = filled.loc[:cutoff]
        target = target.loc[:cutoff]
        target_filled = target_filled.loc[:cutoff]
    return GymSeries(
        raw=raw,
        filled=filled,
        target=target,
        target_filled=target_filled,
        first_day=first.date(),
        last_day=(last - timedelta(days=1)).date(),
    )


def load_day(settings: Settings, day: date) -> pd.Series:
    """Observed 5-minute means for one local day (no interpolation)."""
    start = datetime(day.year, day.month, day.day)
    end = start + timedelta(days=1)
    rows = db.fetch_observations(settings.db_path, start, end)
    series = _clean_rows(rows, settings.max_capacity)
    if series.empty:
        return series
    index = pd.date_range(start, end, freq=f"{BIN_MINUTES}min", inclusive="left")
    return series.reindex(index)


def day_observed_slots(series: pd.Series, day: date, *, start_hour: int = DAY_START) -> pd.Series:
    start = datetime(day.year, day.month, day.day, start_hour)
    end = datetime(day.year, day.month, day.day) + timedelta(days=1)
    index = pd.date_range(start, end, freq=f"{TRAIN_BIN_MINUTES}min", inclusive="left")
    return series.reindex(index)


def seasonal_profile(
    series: pd.Series,
    day: date,
    *,
    weeks: int = 8,
    start_hour: int = DAY_START,
    min_coverage: float = 0.25,
) -> pd.DataFrame:
    """Robust same-weekday profile from the previous ``weeks`` weeks.

    Returns a DataFrame indexed by the 10-minute slots of ``day`` with
    ``q10``, ``median`` and ``q90``.  Weekday medians are used rather than
    means so single events and OCR errors do not move the baseline.
    """
    index = pd.date_range(
        datetime(day.year, day.month, day.day, start_hour),
        datetime(day.year, day.month, day.day) + timedelta(days=1),
        freq=f"{TRAIN_BIN_MINUTES}min",
        inclusive="left",
    )
    matrix = []
    for week in range(1, weeks + 1):
        prior = day - timedelta(days=7 * week)
        prior_index = pd.date_range(
            datetime(prior.year, prior.month, prior.day, start_hour),
            datetime(prior.year, prior.month, prior.day) + timedelta(days=1),
            freq=f"{TRAIN_BIN_MINUTES}min",
            inclusive="left",
        )
        values = series.reindex(prior_index).to_numpy(dtype=float)
        matrix.append(values)
    matrix = np.vstack(matrix) if matrix else np.empty((0, len(index)))
    coverage = np.isfinite(matrix).mean(axis=0) if matrix.size else np.zeros(len(index))
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        q10 = np.nanpercentile(matrix, 10, axis=0) if matrix.size else np.full(len(index), np.nan)
        median = np.nanmedian(matrix, axis=0) if matrix.size else np.full(len(index), np.nan)
        q90 = np.nanpercentile(matrix, 90, axis=0) if matrix.size else np.full(len(index), np.nan)
    missing = coverage < min_coverage
    median[missing] = np.nan
    q10[missing] = np.nan
    q90[missing] = np.nan
    # A small rolling median removes OCR spikes and keeps the profile smooth.
    median = pd.Series(median).rolling(3, center=True, min_periods=1).median().to_numpy()
    q10 = pd.Series(q10).rolling(3, center=True, min_periods=1).median().to_numpy()
    q90 = pd.Series(q90).rolling(3, center=True, min_periods=1).median().to_numpy()
    return pd.DataFrame({"q10": q10, "median": median, "q90": q90}, index=index)


def percentile_of_current(
    series: pd.Series,
    day: date,
    moment: datetime,
    current: float,
    *,
    weeks: int = 8,
) -> float | None:
    """Percentile of ``current`` among the same weekday/time in recent weeks."""
    slot = moment.replace(minute=(moment.minute // TRAIN_BIN_MINUTES) * TRAIN_BIN_MINUTES, second=0, microsecond=0)
    values = []
    for week in range(1, weeks + 1):
        prior = slot - timedelta(days=7 * week)
        value = series.get(prior)
        if value is not None and np.isfinite(value):
            values.append(float(value))
    if len(values) < 3:
        return None
    return float(sum(v <= current for v in values) / len(values) * 100)


def summarize_day(values: pd.Series, *, capacity: int = 200) -> dict[str, object]:
    observed = values.dropna()
    if observed.empty:
        return {
            "observed": 0,
            "peak": None,
            "peak_at": None,
            "average": None,
            "quietest": None,
            "quietest_at": None,
            "coverage": 0.0,
        }
    peak_at = observed.idxmax()
    day = observed.index[0].date()
    open_hour, close_hour = rwth_calendar.opening_hours_for(day)
    minutes = observed.index.hour * 60 + observed.index.minute
    open_values = observed[(minutes >= open_hour * 60) & (minutes < close_hour * 60)]
    # Opening and closing are trivially quiet; the useful low is inside the
    # first and last hour of the day.
    quiet_values = observed[
        (minutes >= open_hour * 60 + 60) & (minutes < close_hour * 60 - 60)
    ]
    quiet_source = quiet_values if not quiet_values.empty else open_values
    if quiet_source.empty:
        quiet_source = observed
    quietest = quiet_source.min()
    quietest_at = quiet_source.idxmin()
    return {
        "observed": int(observed.size),
        "peak": float(observed.max()),
        "peak_at": peak_at.strftime("%H:%M"),
        "average": float(observed.mean()),
        "quietest": float(quietest),
        "quietest_at": quietest_at.strftime("%H:%M"),
        "coverage": float(observed.size / max(1, len(values))),
    }


def verdict(percentile: float | None, current: float) -> str:
    if percentile is None:
        return "typical"
    if current <= 1:
        return "closed"
    if percentile < 25:
        return "quieter"
    if percentile > 75:
        return "busier"
    return "typical"


def track_series_path(series: pd.Series, tz: ZoneInfo | None = None) -> list[list[float | None]]:
    """Compact [epoch_ms, value] pairs with nulls preserved for chart gaps."""
    tz = tz or ZoneInfo("Europe/Berlin")
    out: list[list[float | None]] = []
    for timestamp, value in series.items():
        epoch = int(timestamp.replace(tzinfo=tz).timestamp() * 1000)
        out.append([epoch, None if not np.isfinite(value) else round(float(value), 1)])
    return out


def epoch_ms(timestamp: datetime, tz: ZoneInfo | None = None) -> int:
    tz = tz or ZoneInfo("Europe/Berlin")
    return int(timestamp.replace(tzinfo=tz).timestamp() * 1000)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))
