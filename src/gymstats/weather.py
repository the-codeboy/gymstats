"""Open-Meteo weather ingestion and aligned features.

Three datasets are stored:

* ``observed``: ERA5/ERA5-Land reanalysis from the archive API.  It has a
  publication lag of roughly five days.
* ``forecast``: the operational forecast (including a few past days), used for
  production predictions and for filling the recent archive gap.
* ``lead``: archived forecasts from the previous-runs endpoint, keyed by the
  forecast lead in days.  This is what makes a backtest lead-time honest: the
  weather attached to a prediction is the value that was available *before* the
  forecast origin, not the value that was observed afterwards.

Production alignment is strict: observed reanalysis is only used at or before
the prediction origin.  Values after the origin come from the operational
forecast.  If the archive is lagging, forecast rows fill the gap up to the
origin, which is a nowcast proxy but never a future observation.
"""

from __future__ import annotations

import json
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
PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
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

LEAD_DAYS = tuple(range(1, 8))

#: Bound one API response before parsing it.  The archive is fetched in
#: 180-day chunks, so a year of hourly data is the largest legitimate payload.
MAX_WEATHER_BYTES = 8 * 1024 * 1024
MAX_HOURLY_ROWS = 24 * 366
MAX_DAILY_ROWS = 366

#: Columns produced by :func:`weather_frame` and consumed by the model.
WEATHER_FEATURE_COLUMNS = [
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
    "day_weather_code",
    "weather_code_group",
    "severe_weather",
    "is_raining",
    "is_snowing",
    "weather_missing",
    "weather_daily_missing",
]

_LEAD_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS weather_lead (
    valid_at TEXT NOT NULL,
    lead_days INTEGER NOT NULL,
    {", ".join(f"{c} REAL" for c in db.WEATHER_COLUMNS)},
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (valid_at, lead_days)
);
CREATE INDEX IF NOT EXISTS ix_weather_lead_valid ON weather_lead(valid_at);

CREATE TABLE IF NOT EXISTS weather_lead_daily (
    date TEXT NOT NULL,
    lead_days INTEGER NOT NULL,
    {", ".join(f"{c} REAL" for c in db.DAILY_WEATHER_COLUMNS)},
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (date, lead_days)
);
"""


class WeatherError(RuntimeError):
    pass


def _get_json(url: str, params: dict[str, Any], attempts: int = 3) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(attempts):
        response = None
        try:
            response = requests.get(
                url,
                params=params,
                timeout=45,
                headers={"User-Agent": "gymstats/0.2 (+https://gymstats.the-codeboy.com)"},
                stream=True,
            )
            try:
                response.raise_for_status()
                declared = response.headers.get("Content-Length")
                if declared:
                    try:
                        declared_size = int(declared)
                    except ValueError:
                        declared_size = None
                    if declared_size is not None and declared_size > MAX_WEATHER_BYTES:
                        raise WeatherError("weather response is too large")
                chunks: list[bytes] = []
                total = 0
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > MAX_WEATHER_BYTES:
                        raise WeatherError("weather response is too large")
                    chunks.append(chunk)
            finally:
                response.close()
            payload = json.loads(b"".join(chunks))
            if not isinstance(payload, dict):
                raise WeatherError("weather payload is not an object")
            return payload
        except Exception as exc:  # pragma: no cover - network path
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
    raise WeatherError(f"weather request failed: {last_error}") from last_error


def _checked_section(payload: dict[str, Any], key: str, max_rows: int) -> dict[str, Any]:
    """Validate the shape and size of an hourly/daily API section."""
    if not isinstance(payload, dict):
        raise WeatherError("weather payload is not an object")
    section = payload.get(key)
    if section is None:
        return {}
    if not isinstance(section, dict):
        raise WeatherError(f"weather {key} payload is not an object")
    times = section.get("time") or []
    if not isinstance(times, list) or len(times) > max_rows:
        raise WeatherError(f"invalid weather {key} time series")
    if not all(isinstance(value, str) for value in times):
        raise WeatherError(f"invalid weather {key} timestamps")
    for name, values in section.items():
        if name == "time" or values is None:
            continue
        if not isinstance(values, list) or len(values) > max_rows:
            raise WeatherError(f"invalid weather {key}.{name} series")
    return section


def _parse_local(value: str) -> datetime:
    # Open-Meteo returns local wall time when timezone is supplied.
    return datetime.fromisoformat(value[:19])


def _zip_hourly(payload: dict[str, Any]) -> list[dict[str, Any]]:
    hourly = _checked_section(payload, "hourly", MAX_HOURLY_ROWS)
    times = hourly.get("time") or []
    rows: list[dict[str, Any]] = []
    fetched_at = datetime.now().strftime(db.DB_TIMESTAMP_FORMAT)
    for i, raw_time in enumerate(times):
        row: dict[str, Any] = {
            "timestamp": db.format_timestamp(_parse_local(raw_time)),
            "fetched_at": fetched_at,
        }
        for column in (*HOURLY_VARS, *FORECAST_ONLY_VARS):
            values = hourly.get(column)
            value = values[i] if values is not None and i < len(values) else None
            if column in db.WEATHER_COLUMNS:
                row[column] = None if value is None else float(value)
        rows.append(row)
    return rows


def _zip_daily(payload: dict[str, Any]) -> list[dict[str, Any]]:
    daily = _checked_section(payload, "daily", MAX_DAILY_ROWS)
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


def _ensure_lead_schema(path: str | Any) -> None:
    with db.connect(path, write=True) as conn:
        conn.executescript(_LEAD_SCHEMA)
        conn.commit()


def _lead_tail_date(path: str | Any) -> date | None:
    _ensure_lead_schema(path)
    with db.connect(path) as conn:
        row = conn.execute("SELECT MAX(valid_at) AS hi FROM weather_lead").fetchone()
    return _parse_local(row["hi"]).date() if row and row["hi"] else None


def _previous_params(settings: Settings, start: date, end: date) -> dict[str, Any]:
    hourly: list[str] = []
    for lead in LEAD_DAYS:
        for column in (*HOURLY_VARS, *FORECAST_ONLY_VARS):
            hourly.append(f"{column}_previous_day{lead}")
    return {
        "latitude": settings.weather_lat,
        "longitude": settings.weather_lon,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(hourly),
        "timezone": "Europe/Berlin",
        "wind_speed_unit": "kmh",
    }


def _zip_lead_payload(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split a previous-runs payload into hourly rows per (valid_at, lead)."""
    fetched_at = datetime.now().strftime(db.DB_TIMESTAMP_FORMAT)
    hourly_rows: list[dict[str, Any]] = []
    by_day: dict[tuple[str, int], dict[str, list[float | None]]] = {}
    hourly = _checked_section(payload, "hourly", MAX_HOURLY_ROWS)
    times = hourly.get("time") or []
    for lead in LEAD_DAYS:
        prefix = f"_previous_day{lead}"
        for i, raw_time in enumerate(times):
            row: dict[str, Any] = {
                "valid_at": db.format_timestamp(_parse_local(raw_time)),
                "lead_days": lead,
                "fetched_at": fetched_at,
            }
            for column in (*HOURLY_VARS, *FORECAST_ONLY_VARS):
                values = hourly.get(f"{column}{prefix}")
                value = values[i] if values is not None and i < len(values) else None
                row[column] = None if value is None else float(value)
            hourly_rows.append(row)
            day_key = (row["valid_at"][:10], lead)
            bucket = by_day.setdefault(day_key, {c: [] for c in HOURLY_VARS})
            for column in HOURLY_VARS:
                bucket[column].append(row[column])

    daily_rows: list[dict[str, Any]] = []
    for (day, lead), bucket in sorted(by_day.items()):
        temps = _finite(bucket["temperature_2m"])
        precip = _finite(bucket["precipitation"])
        rain = _finite(bucket["rain"])
        sunshine = _finite(bucket["sunshine_duration"])
        codes = _finite(bucket["weather_code"])
        daily_rows.append(
            {
                "date": day,
                "lead_days": lead,
                "fetched_at": fetched_at,
                "temperature_2m_max": max(temps) if temps else None,
                "temperature_2m_min": min(temps) if temps else None,
                "precipitation_sum": float(sum(precip)) if precip else (float(sum(rain)) if rain else None),
                "sunshine_duration": float(sum(sunshine)) if sunshine else None,
                "weather_code": max(codes) if codes else None,
            }
        )
    return hourly_rows, daily_rows


def _finite(values: list[float | None]) -> list[float]:
    return [float(v) for v in values if v is not None and np.isfinite(v)]


def _upsert_lead(path: str | Any, hourly_rows: list[dict[str, Any]], daily_rows: list[dict[str, Any]]) -> tuple[int, int]:
    _ensure_lead_schema(path)
    if hourly_rows:
        columns = ("valid_at", "lead_days", *db.WEATHER_COLUMNS, "fetched_at")
        updates = ", ".join(f"{c}=excluded.{c}" for c in (*db.WEATHER_COLUMNS, "fetched_at"))
        sql = (
            f"INSERT INTO weather_lead ({', '.join(columns)}) "
            f"VALUES ({', '.join('?' for _ in columns)}) "
            f"ON CONFLICT(valid_at, lead_days) DO UPDATE SET {updates}"
        )
        values = [
            (row["valid_at"], row["lead_days"], *(row.get(c) for c in db.WEATHER_COLUMNS), row["fetched_at"])
            for row in hourly_rows
        ]
        with db.connect(path, write=True) as conn:
            conn.executemany(sql, values)
            conn.commit()
    if daily_rows:
        columns = ("date", "lead_days", "temperature_2m_max", "temperature_2m_min", "precipitation_sum", "sunshine_duration", "weather_code", "fetched_at")
        updates = ", ".join(f"{c}=excluded.{c}" for c in columns[2:])
        sql = (
            f"INSERT INTO weather_lead_daily ({', '.join(columns)}) "
            f"VALUES ({', '.join('?' for _ in columns)}) "
            f"ON CONFLICT(date, lead_days) DO UPDATE SET {updates}"
        )
        values = [
            (
                row["date"],
                row["lead_days"],
                row.get("temperature_2m_max"),
                row.get("temperature_2m_min"),
                row.get("precipitation_sum"),
                row.get("sunshine_duration"),
                row.get("weather_code"),
                row["fetched_at"],
            )
            for row in daily_rows
        ]
        with db.connect(path, write=True) as conn:
            conn.executemany(sql, values)
            conn.commit()
    return len(hourly_rows), len(daily_rows)


def sync_previous_runs(
    settings: Settings,
    *,
    start: date | None = None,
    end: date | None = None,
    backfill: bool = False,
    chunk_days: int = 60,
) -> dict[str, int]:
    """Fetch lead-honest archived forecasts (previous-runs API).

    ``previous_dayN`` is the forecast for a valid time issued ``N`` days
    earlier, which is exactly what a prediction with lead ``N`` may use.
    """
    today = datetime.now(settings.tz).date()
    end = min(end or today, today)
    if start is None:
        tail = None if backfill else _lead_tail_date(settings.db_path)
        if tail is not None:
            start = tail - timedelta(days=10)
        else:
            first, _ = db.observation_range(settings.db_path)
            start = first.date() if first else today - timedelta(days=365)
    if start > end:
        return {"hourly": 0, "daily": 0}

    total_h = total_d = 0
    cursor = start
    while cursor <= end:
        chunk_end = min(end, cursor + timedelta(days=chunk_days - 1))
        payload = _get_json(PREVIOUS_RUNS_URL, _previous_params(settings, cursor, chunk_end))
        hourly, daily = _zip_lead_payload(payload)
        h, d = _upsert_lead(settings.db_path, hourly, daily)
        total_h += h
        total_d += d
        log.info("stored %d lead-hourly and %d lead-daily rows for %s..%s", h, d, cursor, chunk_end)
        cursor = chunk_end + timedelta(days=1)
    db.set_meta(settings.db_path, "weather_lead_synced", datetime.now(settings.tz).isoformat())
    return {"hourly": total_h, "daily": total_d}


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
    result.update({f"lead_{k}": v for k, v in sync_previous_runs(settings, backfill=backfill).items()})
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


def _combine_hourly(
    observed: pd.DataFrame,
    forecast: pd.DataFrame,
    now: datetime | None,
) -> pd.DataFrame:
    """Observed wins before ``now``; forecast is used after it and for gaps."""
    if now is not None and len(observed):
        observed = observed.loc[observed.index <= now]
    pieces = []
    if len(observed):
        pieces.append(observed)
    if len(forecast):
        pieces.append(forecast)
    if not pieces:
        return pd.DataFrame()
    combined = pd.concat(pieces, axis=0)
    # observed was appended first, so keep="last" would keep forecast.  Instead
    # resolve explicitly: observed values take precedence on their timestamps.
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    if len(observed):
        for column in observed.columns:
            if column not in combined:
                continue
            combined.loc[observed.index, column] = observed[column].to_numpy()
    return combined


def _combine_daily(observed: pd.DataFrame, forecast: pd.DataFrame, now: datetime | None) -> pd.DataFrame:
    # Daily observed values are final aggregates for the whole day.  In
    # production they may not be used for today or the future, even if the
    # archive happens to contain them.
    if now is not None and len(observed):
        observed = observed.loc[[d for d in observed.index if d < now.date()]]
    if not len(observed):
        return forecast.copy() if len(forecast) else pd.DataFrame()
    if not len(forecast):
        return observed.copy()
    combined = forecast.copy()
    combined = combined.reindex(combined.index.union(observed.index)).sort_index()
    for column in observed.columns:
        if column in combined:
            combined.loc[observed.index, column] = observed[column].to_numpy()
    return combined


def _weather_code_group(values: pd.Series) -> pd.Series:
    code = values.fillna(-1)
    group = pd.Series(1.0, index=values.index)
    group[code == 0] = 0.0
    group[(code == 45) | (code == 48)] = 2.0
    group[((code >= 51) & (code <= 57))] = 3.0
    group[((code >= 61) & (code <= 67)) | ((code >= 80) & (code <= 82))] = 4.0
    group[((code >= 71) & (code <= 77)) | (code == 85) | (code == 86)] = 5.0
    group[code >= 95] = 6.0
    group[~np.isfinite(code)] = np.nan
    return group


def _build_weather_frame(
    hourly: pd.DataFrame,
    daily: pd.DataFrame,
    index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Align hourly/daily weather onto ``index`` and derive model features."""
    if len(index) == 0:
        return pd.DataFrame(index=index)
    out = pd.DataFrame(index=index)
    numeric = [c for c in db.WEATHER_COLUMNS if c in hourly.columns]
    if len(hourly) and numeric:
        hourly = hourly[numeric].sort_index()
        # Sample the hourly grid at the requested cadence without inventing
        # values across a large data gap.
        frame = hourly.reindex(index, method="ffill", tolerance=pd.Timedelta(3, unit="h"))
        step = 10.0
        if len(index) > 2:
            step = max(1.0, float(pd.Series(index).diff().dt.total_seconds().median() / 60.0))
        limit = max(1, int(round(60.0 / step)))
        frame[numeric] = frame[numeric].interpolate(method="time", limit=limit, limit_area="inside")
        out = frame
    for column in (
        "temperature_2m",
        "apparent_temperature",
        "precipitation",
        "precipitation_probability",
        "rain",
        "snowfall",
        "cloud_cover",
        "sunshine_duration",
        "wind_speed_10m",
        "weather_code",
    ):
        if column not in out:
            out[column] = np.nan

    # Daily aggregates.  Observed daily values must already be cut at ``now``
    # by the caller; they are never used for a future target day.
    if len(daily):
        daily = daily.sort_index()
        means = (daily["temperature_2m_max"] + daily["temperature_2m_min"]) / 2.0
        daily = daily.copy()
        daily["temp_mean_30d"] = means.rolling(30, min_periods=10).mean().shift(1)
        daily["temp_anom_30d"] = means - daily["temp_mean_30d"]
        day_index = pd.Index(index.date)
        daily_columns = {
            "temperature_2m_max": "day_temp_max",
            "temperature_2m_min": "day_temp_min",
            "precipitation_sum": "day_precip",
            "sunshine_duration": "day_sunshine",
            "weather_code": "day_weather_code",
            "temp_anom_30d": "temperature_anom_30d",
        }
        for source, target in daily_columns.items():
            if source in daily:
                out[target] = day_index.map(daily[source])
    for column in (
        "day_temp_max",
        "day_temp_min",
        "day_precip",
        "day_sunshine",
        "day_weather_code",
        "temperature_anom_30d",
    ):
        if column not in out:
            out[column] = np.nan

    # Hourly-derived indicators.  ``rain_3h`` is a trailing sum, so it only
    # looks at the target hour and the two hours before it.
    if len(hourly):
        precipitation = hourly["precipitation"].fillna(0.0)
        rain3 = precipitation.rolling(3, min_periods=1).sum()
        out["rain_3h"] = rain3.reindex(index, method="ffill", tolerance=pd.Timedelta(3, unit="h")).to_numpy()
    else:
        out["rain_3h"] = np.nan
    out["weather_code_group"] = _weather_code_group(out["weather_code"])
    out["severe_weather"] = (
        (out["snowfall"].fillna(0.0) > 0)
        | (out["wind_speed_10m"].fillna(0.0) >= 45)
        | (out["weather_code"].fillna(0.0) >= 95)
        | (out["precipitation"].fillna(0.0) >= 5)
    ).astype(float)
    out["is_raining"] = (out["rain_3h"].fillna(0.0) > 0.1).astype(float)
    out["is_snowing"] = (out["snowfall"].fillna(0.0) > 0).astype(float)
    out["weather_missing"] = out["temperature_2m"].isna().astype(float)
    out["weather_daily_missing"] = out["day_temp_max"].isna().astype(float)
    for column in WEATHER_FEATURE_COLUMNS:
        if column not in out:
            out[column] = np.nan
    return out


def weather_frame(
    settings: Settings,
    index: pd.DatetimeIndex,
    *,
    now: datetime | None = None,
    source: str = "production",
) -> pd.DataFrame:
    """Weather features aligned to a local ``DatetimeIndex``.

    ``source="production"`` (default) uses observed values only up to ``now``
    and forecasts after it.  ``source="observed"`` is an offline/evaluation
    proxy that uses reanalysis everywhere; it is only meant for ablations and
    must not be used for an honest production score.
    """
    if len(index) == 0 or not settings.weather_enabled:
        return pd.DataFrame(index=index)
    now = (now or datetime.now(settings.tz)).replace(tzinfo=None)
    start = index.min().normalize() - timedelta(days=45)
    end = index.max().normalize() + timedelta(days=2)
    rows = db.fetch_weather(settings.db_path, start.to_pydatetime(), end.to_pydatetime())
    daily_rows = db.fetch_daily_weather(settings.db_path, start.date(), end.date())
    if not rows and not daily_rows:
        return pd.DataFrame(index=index)

    observed = _hourly_frame([r for r in rows if r["kind"] == "observed"])
    forecast = _hourly_frame([r for r in rows if r["kind"] == "forecast"])
    if source == "observed":
        combined = _combine_hourly(observed, forecast, None)
    else:
        combined = _combine_hourly(observed, forecast, now)

    obs_daily = _daily_frame([r for r in daily_rows if r["kind"] == "observed"])
    fc_daily = _daily_frame([r for r in daily_rows if r["kind"] == "forecast"])
    if source == "observed":
        daily = _combine_daily(obs_daily, fc_daily, None)
    else:
        daily = _combine_daily(obs_daily, fc_daily, now)
    if combined.empty and daily.empty:
        return pd.DataFrame(index=index)
    return _build_weather_frame(combined, daily, index)


def lead_weather_frame(
    settings: Settings,
    index: pd.DatetimeIndex,
    lead_days: int,
) -> pd.DataFrame:
    """Weather as forecast ``lead_days`` before each valid timestamp."""
    if len(index) == 0 or not settings.weather_enabled:
        return pd.DataFrame(index=index)
    lead_days = int(min(max(lead_days, 1), max(LEAD_DAYS)))
    start = index.min().normalize() - timedelta(days=45)
    end = index.max().normalize() + timedelta(days=2)
    _ensure_lead_schema(settings.db_path)
    with db.connect(settings.db_path) as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM weather_lead WHERE valid_at >= ? AND valid_at < ? AND lead_days = ? ORDER BY valid_at",
                (db.format_timestamp(start.to_pydatetime()), db.format_timestamp(end.to_pydatetime()), lead_days),
            ).fetchall()
        ]
        daily_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM weather_lead_daily WHERE date >= ? AND date <= ? AND lead_days = ? ORDER BY date",
                (start.date().isoformat(), end.date().isoformat(), lead_days),
            ).fetchall()
        ]
    if not rows and not daily_rows:
        return pd.DataFrame(index=index)
    hourly = pd.DataFrame(rows)
    hourly["timestamp"] = pd.to_datetime(hourly["valid_at"])
    hourly = hourly.drop(columns=["valid_at", "lead_days"]).set_index("timestamp").sort_index()
    for column in db.WEATHER_COLUMNS:
        if column in hourly:
            hourly[column] = pd.to_numeric(hourly[column], errors="coerce")
    daily = pd.DataFrame()
    if daily_rows:
        daily = pd.DataFrame(daily_rows)
        daily["date"] = pd.to_datetime(daily["date"]).dt.date
        daily = daily.drop(columns=["lead_days"]).set_index("date").sort_index()
        for column in db.DAILY_WEATHER_COLUMNS:
            if column in daily:
                daily[column] = pd.to_numeric(daily[column], errors="coerce")
    return _build_weather_frame(hourly, daily, index)


def lead_weather_frames(
    settings: Settings,
    index: pd.DatetimeIndex,
    *,
    leads: tuple[int, ...] = LEAD_DAYS,
) -> dict[int, pd.DataFrame]:
    """Load lead-honest weather frames once for reuse across training rows."""
    frames: dict[int, pd.DataFrame] = {}
    for lead in leads:
        frame = lead_weather_frame(settings, index, lead)
        if not frame.empty:
            frames[lead] = frame
    return frames


