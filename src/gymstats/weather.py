"""Open-Meteo weather ingestion and features.

Two datasets are stored:

* ``observed``: ERA5/ERA5-Land reanalysis from the archive API. It has a ~5 day
  publication lag.
* ``forecast``: the operational forecast, including a few past days so the
  recent archive gap can be filled.

For training we use observed values as a stand-in for forecast-time weather;
this is an upper bound and is called out in the model report.  For production
predictions the observed history is used up to "now" and the forecast after it.
"""

from __future__ import annotations

import logging
import time
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import requests

from . import db
from .config import Settings

log = logging.getLogger(__name__)

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ATTRIBUTION = "Weather data by Open-Meteo.com (CC BY 4.0), ERA5 by Copernicus"

HOURLY_VARS = [
    "temperature_2m",
    "apparent_temperature",
    "precipitation",
    "rain",
    "snowfall",
    "cloud_cover",
    "sunshine_duration",
    "wind_speed_10m",
    "weather_code",
]
FORECAST_ONLY_VARS = ["precipitation_probability"]
DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "sunshine_duration",
    "weather_code",
]


class WeatherError(RuntimeError):
    pass


def _get_json(url: str, params: dict[str, Any], attempts: int = 3) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            response = requests.get(
                url,
                params=params,
                timeout=30,
                headers={"User-Agent": "gymstats/0.2 (+https://gymstats.the-codeboy.com)"},
            )
            response.raise_for_status()
            return response.json()
        except Exception as exc:  # pragma: no cover - network path
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
    raise WeatherError(f"weather request failed: {last_error}")


def _parse_local(value: str) -> datetime:
    # Open-Meteo returns local wall time when timezone is supplied.
    return datetime.fromisoformat(value[:19])


def _zip_hourly(payload: dict[str, Any]) -> list[dict[str, Any]]:
    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    rows: list[dict[str, Any]] = []
    fetched_at = datetime.now().strftime(db.DB_TIMESTAMP_FORMAT)
    for i, raw_time in enumerate(times):
        row: dict[str, Any] = {"timestamp": db.format_timestamp(_parse_local(raw_time)), "fetched_at": fetched_at}
        for column in (*HOURLY_VARS, *FORECAST_ONLY_VARS):
            values = hourly.get(column)
            value = values[i] if values is not None and i < len(values) else None
            if column in db.WEATHER_COLUMNS:
                row[column] = None if value is None else float(value)
        rows.append(row)
    return rows


def _zip_daily(payload: dict[str, Any]) -> list[dict[str, Any]]:
    daily = payload.get("daily") or {}
    days = daily.get("time") or []
    rows: list[dict[str, Any]] = []
    fetched_at = datetime.now().strftime(db.DB_TIMESTAMP_FORMAT)
    for i, raw_day in enumerate(days):
        row: dict[str, Any] = {"date": raw_day[:10], "fetched_at": fetched_at}
        for column in DAILY_VARS:
            values = daily.get(column)
            value = values[i] if values is not None and i < len(values) else None
            if column in db.DAILY_WEATHER_COLUMNS:
                row[column] = None if value is None else float(value)
        rows.append(row)
    return rows


def _request_range(settings: Settings, start: date, end: date, *, forecast: bool) -> tuple[list[dict], list[dict]]:
    params: dict[str, Any] = {
        "latitude": settings.weather_lat,
        "longitude": settings.weather_lon,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(HOURLY_VARS + (FORECAST_ONLY_VARS if forecast else [])),
        "daily": ",".join(DAILY_VARS),
        "timezone": "Europe/Berlin",
        "wind_speed_unit": "kmh",
    }
    payload = _get_json(FORECAST_URL if forecast else ARCHIVE_URL, params)
    return _zip_hourly(payload), _zip_daily(payload)


def sync_archive(settings: Settings, start: date | None = None, end: date | None = None) -> dict[str, int]:
    today = datetime.now(settings.tz).date()
    if end is None:
        end = today - timedelta(days=settings.weather_archive_lag_days)
    if start is None:
        first, _ = db.observation_range(settings.db_path)
        start = first.date() if first else today - timedelta(days=365)
    if start > end:
        return {"hourly": 0, "daily": 0}

    total_h = total_d = 0
    cursor = start
    while cursor <= end:
        chunk_end = min(end, cursor + timedelta(days=180))
        hourly, daily = _request_range(settings, cursor, chunk_end, forecast=False)
        total_h += db.upsert_weather(settings.db_path, hourly, "observed")
        total_d += db.upsert_daily_weather(settings.db_path, daily, "observed")
        cursor = chunk_end + timedelta(days=1)
    db.set_meta(settings.db_path, "weather_observed_synced", datetime.now(settings.tz).isoformat())
    log.info("stored %d hourly and %d daily observed weather rows", total_h, total_d)
    return {"hourly": total_h, "daily": total_d}


def sync_forecast(settings: Settings, past_days: int = 7, forecast_days: int = 10) -> dict[str, int]:
    today = datetime.now(settings.tz).date()
    start = today - timedelta(days=past_days)
    end = today + timedelta(days=forecast_days)
    params: dict[str, Any] = {
        "latitude": settings.weather_lat,
        "longitude": settings.weather_lon,
        "hourly": ",".join(HOURLY_VARS + FORECAST_ONLY_VARS),
        "daily": ",".join(DAILY_VARS),
        "timezone": "Europe/Berlin",
        "wind_speed_unit": "kmh",
        "past_days": past_days,
        "forecast_days": forecast_days,
        "models": "icon_seamless",
    }
    payload = _get_json(FORECAST_URL, params)
    hourly = _zip_hourly(payload)
    daily = _zip_daily(payload)
    hourly = [r for r in hourly if start.isoformat() <= r["timestamp"][:10] <= end.isoformat()]
    daily = [r for r in daily if start.isoformat() <= r["date"] <= end.isoformat()]
    h = db.upsert_weather(settings.db_path, hourly, "forecast")
    d = db.upsert_daily_weather(settings.db_path, daily, "forecast")
    db.set_meta(settings.db_path, "weather_forecast_synced", datetime.now(settings.tz).isoformat())
    log.info("stored %d hourly and %d daily forecast weather rows", h, d)
    return {"hourly": h, "daily": d}


def sync(settings: Settings, *, backfill: bool = False) -> dict[str, int]:
    if backfill:
        result = sync_archive(settings)
    else:
        first, _ = db.observation_range(settings.db_path)
        last_observed = db.get_meta(settings.db_path, "weather_observed_synced")
        if last_observed:
            start = datetime.fromisoformat(last_observed).date() - timedelta(days=1)
        else:
            start = (first.date() if first else datetime.now(settings.tz).date() - timedelta(days=365))
        result = sync_archive(settings, start=start)
    result.update({f"forecast_{k}": v for k, v in sync_forecast(settings).items()})
    return result


def _hourly_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame = frame.drop_duplicates("timestamp", keep="last").set_index("timestamp").sort_index()
    for column in db.WEATHER_COLUMNS:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def _daily_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    frame["date"] = pd.to_datetime(frame["date"]).dt.date
    frame = frame.drop_duplicates("date", keep="last").set_index("date")
    for column in db.DAILY_WEATHER_COLUMNS:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def weather_frame(
    settings: Settings,
    index: pd.DatetimeIndex,
    *,
    now: datetime | None = None,
) -> pd.DataFrame:
    """Weather features aligned to an arbitrary local DatetimeIndex.

    Observed reanalysis wins for timestamps at or before ``now``; forecasts are
    used for the future and as a fallback for the recent archive lag.
    """
    if len(index) == 0 or not settings.weather_enabled:
        return pd.DataFrame(index=index)
    now = (now or datetime.now(settings.tz)).replace(tzinfo=None)
    start = index.min().normalize() - pd.Timedelta(days=45)
    end = index.max().normalize() + pd.Timedelta(days=2)
    rows = db.fetch_weather(settings.db_path, start.to_pydatetime(), end.to_pydatetime())
    daily_rows = db.fetch_daily_weather(settings.db_path, start.date(), end.date())
    if not rows:
        return pd.DataFrame(index=index)

    observed = _hourly_frame([r for r in rows if r["kind"] == "observed"])
    forecast = _hourly_frame([r for r in rows if r["kind"] == "forecast"])
    combined = forecast.copy() if len(forecast) else pd.DataFrame()
    if len(observed):
        # Observed rows overwrite forecasts for the overlapping past, while
        # forecast rows still fill the archive's recent gap.
        if combined.empty:
            combined = observed.copy()
        else:
            combined = combined.reindex(combined.index.union(observed.index)).sort_index()
            combined.loc[observed.index, observed.columns] = observed
    if combined.empty:
        return pd.DataFrame(index=index)

    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    numeric = [c for c in db.WEATHER_COLUMNS if c in combined.columns]
    # Forward-fill the hourly source onto the requested cadence.  Do not
    # interpolate after reindexing onto labels that already exist in the source
    # (that leaves explicit NaNs behind); fill first, then smooth short gaps.
    frame = combined.reindex(index, method="ffill", tolerance=pd.Timedelta("3h"))
    frame = frame.reindex(columns=numeric).copy()
    step = 20.0
    if len(index) > 2:
        step = max(1.0, float(pd.Series(index).diff().dt.total_seconds().median() / 60.0))
    limit = max(1, int(round(60.0 / step)))
    frame[numeric] = frame[numeric].interpolate(method="time", limit=limit, limit_area="inside")
    frame["weather_missing"] = frame["temperature_2m"].isna().astype(float)

    # Daily features. Prefer observed values, then forecast.
    daily = pd.DataFrame()
    if daily_rows:
        obs_daily = _daily_frame([r for r in daily_rows if r["kind"] == "observed"])
        fc_daily = _daily_frame([r for r in daily_rows if r["kind"] == "forecast"])
        daily = fc_daily.copy()
        if len(obs_daily):
            daily = obs_daily.combine_first(daily) if len(daily) else obs_daily.copy()
    if len(daily):
        daily = daily.sort_index()
        daily_means = (daily["temperature_2m_max"] + daily["temperature_2m_min"]) / 2
        daily["temp_mean_30d"] = daily_means.rolling(30, min_periods=10).mean().shift(1)
        daily["temp_anom_30d"] = daily_means - daily["temp_mean_30d"]
        day_index = pd.Index(frame.index.date)
        daily_columns = {
            "temperature_2m_max": "day_temp_max",
            "temperature_2m_min": "day_temp_min",
            "precipitation_sum": "day_precip",
            "sunshine_duration": "day_sunshine",
            "temp_anom_30d": "temperature_anom_30d",
        }
        for source, target in daily_columns.items():
            if source in daily:
                frame[target] = day_index.map(daily[source])
    for column in ("day_temp_max", "day_temp_min", "day_precip", "day_sunshine", "temperature_anom_30d"):
        if column not in frame:
            frame[column] = np.nan

    # Hourly-derived features: 3 hour rain, storm/snow indicators.
    if len(combined):
        hourly = combined[numeric].copy()
        rain3 = hourly["precipitation"].fillna(0).rolling(3, min_periods=1).sum()
        frame["rain_3h"] = rain3.reindex(index, method="ffill", tolerance=pd.Timedelta("3h")).to_numpy()
    frame["severe_weather"] = (
        (frame.get("snowfall", pd.Series(0, index=index)).fillna(0) > 0)
        | (frame.get("wind_speed_10m", pd.Series(0, index=index)).fillna(0) >= 45)
        | (frame.get("weather_code", pd.Series(0, index=index)).fillna(0) >= 95)
    ).astype(float)
    frame["is_raining"] = (frame["rain_3h"].fillna(0) > 0.1).astype(float)
    frame["is_snowing"] = (frame.get("snowfall", pd.Series(0, index=index)).fillna(0) > 0).astype(float)
    return frame
