"""Weather parsing, alignment and lead-time leak guards (no network)."""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd
import pytest

from gymstats import db, weather
from gymstats.config import Settings

from .conftest import daily_weather_rows, weather_rows


def test_zip_hourly_and_daily_parsing():
    payload = {
        "hourly": {
            "time": ["2026-01-10T10:00", "2026-01-10T11:00"],
            "temperature_2m": [4.5, 5.5],
            "precipitation": [0.1, None],
            "weather_code": [61, 3],
        },
        "daily": {
            "time": ["2026-01-10"],
            "temperature_2m_max": [7.0],
            "temperature_2m_min": [1.0],
            "precipitation_sum": [2.0],
            "sunshine_duration": [3600.0],
            "weather_code": [61],
        },
    }
    hourly = weather._zip_hourly(payload)
    assert len(hourly) == 2
    assert hourly[0]["timestamp"] == "2026-01-10 10:00:00"
    assert hourly[0]["temperature_2m"] == 4.5
    assert hourly[1]["precipitation"] is None
    daily = weather._zip_daily(payload)
    assert daily[0]["date"] == "2026-01-10"
    assert daily[0]["temperature_2m_max"] == 7.0


def test_previous_runs_payload_is_split_by_lead_and_aggregated():
    times = [f"2026-01-10T{hour:02d}:00" for hour in range(24)]
    temps = [float(hour) for hour in range(24)]
    payload = {
        "hourly": {
            "time": times,
            "temperature_2m_previous_day1": temps,
            "precipitation_previous_day1": [1.0] * 24,
            "sunshine_duration_previous_day1": [60.0] * 24,
            "precipitation_probability_previous_day1": [None] * 24,
            "temperature_2m_previous_day2": [value + 10 for value in temps],
        }
    }
    hourly, daily = weather._zip_lead_payload(payload)
    lead1 = [row for row in hourly if row["lead_days"] == 1]
    lead2 = [row for row in hourly if row["lead_days"] == 2]
    assert len(lead1) == 24
    assert lead1[0]["temperature_2m"] == 0.0
    assert lead2[0]["temperature_2m"] == 10.0
    day1 = [row for row in daily if row["lead_days"] == 1][0]
    assert day1["temperature_2m_max"] == 23.0
    assert day1["temperature_2m_min"] == 0.0
    assert day1["precipitation_sum"] == 24.0
    assert day1["sunshine_duration"] == 1440.0


def test_weather_payload_shape_and_row_count_are_validated():
    with pytest.raises(weather.WeatherError):
        weather._zip_hourly({"hourly": ["not", "a", "dict"]})
    with pytest.raises(weather.WeatherError):
        weather._zip_daily({"daily": "not a dict"})
    with pytest.raises(weather.WeatherError):
        weather._zip_hourly({"hourly": {"time": "2026-01-10T10:00"}})
    too_many = [f"2026-01-10T{index % 24:02d}:00" for index in range(weather.MAX_HOURLY_ROWS + 1)]
    with pytest.raises(weather.WeatherError):
        weather._zip_hourly({"hourly": {"time": too_many}})
    too_many_days = [f"2026-01-{index % 28 + 1:02d}" for index in range(weather.MAX_DAILY_ROWS + 1)]
    with pytest.raises(weather.WeatherError):
        weather._zip_daily({"daily": {"time": too_many_days}})


def test_get_json_bounds_response_size_and_requires_object(monkeypatch):
    class Response:
        status_code = 200
        headers: dict[str, str] = {}

        def __init__(self, chunks):
            self.chunks = chunks
            self.closed = False

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=1):
            yield from self.chunks

        def close(self):
            self.closed = True

    calls = []

    def fake_get(url, **kwargs):
        calls.append(kwargs)
        return responses[0]

    monkeypatch.setattr(weather.requests, "get", fake_get)
    monkeypatch.setattr(weather.time, "sleep", lambda _: None)

    responses = [Response([b"x" * (weather.MAX_WEATHER_BYTES + 1)])]
    with pytest.raises(weather.WeatherError, match="too large"):
        weather._get_json(weather.ARCHIVE_URL, {}, attempts=1)
    assert responses[0].closed
    assert calls[0]["stream"] is True

    responses = [Response([b"[]"])]
    with pytest.raises(weather.WeatherError, match="not an object"):
        weather._get_json(weather.ARCHIVE_URL, {}, attempts=1)


def _seed_hourly(settings: Settings, *, observed_temps: dict[datetime, float], forecast_temps: dict[datetime, float]):
    db.upsert_weather(
        settings.db_path,
        weather_rows(list(observed_temps), temperature=0.0),
        "observed",
    )
    for moment, value in observed_temps.items():
        with db.connect(settings.db_path, write=True) as conn:
            conn.execute(
                "UPDATE weather SET temperature_2m=? WHERE timestamp=? AND kind='observed'",
                (value, db.format_timestamp(moment)),
            )
            conn.commit()
    db.upsert_weather(
        settings.db_path,
        weather_rows(list(forecast_temps), temperature=0.0),
        "forecast",
    )
    for moment, value in forecast_temps.items():
        with db.connect(settings.db_path, write=True) as conn:
            conn.execute(
                "UPDATE weather SET temperature_2m=? WHERE timestamp=? AND kind='forecast'",
                (value, db.format_timestamp(moment)),
            )
            conn.commit()


def test_production_weather_never_uses_future_observed(settings):
    settings = Settings(
        home=settings.home,
        db_path=settings.db_path,
        var_dir=settings.var_dir,
        weather_enabled=True,
    )
    day = date(2026, 1, 10)
    observed = {
        datetime(2026, 1, 10, 10): 10.0,
        datetime(2026, 1, 10, 12): 99.0,  # after the origin: must not be used
    }
    forecast = {
        datetime(2026, 1, 10, 10): 11.0,
        datetime(2026, 1, 10, 11): 11.5,
        datetime(2026, 1, 10, 12): 5.0,
    }
    _seed_hourly(settings, observed_temps=observed, forecast_temps=forecast)
    db.upsert_daily_weather(settings.db_path, daily_weather_rows([day], maximum=99.0), "observed")
    db.upsert_daily_weather(settings.db_path, daily_weather_rows([day], maximum=6.0), "forecast")

    index = pd.DatetimeIndex(
        [datetime(2026, 1, 10, 10), datetime(2026, 1, 10, 11), datetime(2026, 1, 10, 12)]
    )
    frame = weather.weather_frame(settings, index, now=datetime(2026, 1, 10, 11))
    assert frame.loc[index[0], "temperature_2m"] == pytest.approx(10.0)
    assert frame.loc[index[1], "temperature_2m"] == pytest.approx(11.5)
    assert frame.loc[index[2], "temperature_2m"] == pytest.approx(5.0)
    # Daily observed aggregate for today is final and must not leak either.
    assert frame.loc[index[2], "day_temp_max"] == pytest.approx(6.0)
    assert frame["weather_missing"].sum() == 0


def test_observed_proxy_is_explicitly_optimistic(settings):
    settings = Settings(
        home=settings.home,
        db_path=settings.db_path,
        var_dir=settings.var_dir,
        weather_enabled=True,
    )
    day = date(2026, 1, 10)
    _seed_hourly(
        settings,
        observed_temps={datetime(2026, 1, 10, 12): 99.0},
        forecast_temps={datetime(2026, 1, 10, 12): 5.0},
    )
    db.upsert_daily_weather(settings.db_path, daily_weather_rows([day], maximum=99.0), "observed")
    db.upsert_daily_weather(settings.db_path, daily_weather_rows([day], maximum=6.0), "forecast")
    index = pd.DatetimeIndex([datetime(2026, 1, 10, 12)])
    proxy = weather.weather_frame(settings, index, now=datetime(2026, 1, 10, 11), source="observed")
    production = weather.weather_frame(settings, index, now=datetime(2026, 1, 10, 11))
    assert proxy.loc[index[0], "temperature_2m"] == pytest.approx(99.0)
    assert proxy.loc[index[0], "day_temp_max"] == pytest.approx(99.0)
    assert production.loc[index[0], "temperature_2m"] == pytest.approx(5.0)
    assert production.loc[index[0], "day_temp_max"] == pytest.approx(6.0)


def test_recent_archive_gap_is_filled_from_forecast(settings):
    settings = Settings(
        home=settings.home,
        db_path=settings.db_path,
        var_dir=settings.var_dir,
        weather_enabled=True,
    )
    # Observed archive ends two days ago; forecast covers the gap and future.
    observed_day = date(2026, 1, 8)
    gap_day = date(2026, 1, 9)
    _seed_hourly(
        settings,
        observed_temps={datetime(2026, 1, 8, 12): 1.0},
        forecast_temps={datetime(2026, 1, 9, 12): 7.0, datetime(2026, 1, 10, 12): 8.0},
    )
    db.upsert_daily_weather(settings.db_path, daily_weather_rows([observed_day], maximum=2.0), "observed")
    db.upsert_daily_weather(
        settings.db_path, daily_weather_rows([gap_day, date(2026, 1, 10)], maximum=9.0), "forecast"
    )
    index = pd.DatetimeIndex([datetime(2026, 1, 8, 12), datetime(2026, 1, 9, 12), datetime(2026, 1, 10, 12)])
    frame = weather.weather_frame(settings, index, now=datetime(2026, 1, 10, 6))
    assert frame["temperature_2m"].tolist() == pytest.approx([1.0, 7.0, 8.0])
    assert frame["weather_missing"].sum() == 0


def test_lead_weather_uses_previous_run_not_observed_or_forecast(settings):
    settings = Settings(
        home=settings.home,
        db_path=settings.db_path,
        var_dir=settings.var_dir,
        weather_enabled=True,
    )
    hour = datetime(2026, 1, 10, 12)
    _seed_hourly(settings, observed_temps={hour: 99.0}, forecast_temps={hour: 88.0})
    lead_rows = []
    daily_rows = []
    for lead in weather.LEAD_DAYS:
        row = {
            "valid_at": db.format_timestamp(hour),
            "lead_days": lead,
            "fetched_at": db.format_timestamp(datetime.now()),
            "temperature_2m": float(lead),
            "precipitation_probability": None,
            "weather_code": 1.0,
        }
        lead_rows.append(row)
        daily_rows.append(
            {
                "date": hour.date().isoformat(),
                "lead_days": lead,
                "fetched_at": db.format_timestamp(datetime.now()),
                "temperature_2m_max": float(lead + 10),
                "temperature_2m_min": float(lead),
                "precipitation_sum": 0.0,
                "sunshine_duration": 0.0,
                "weather_code": 1.0,
            }
        )
    weather._upsert_lead(settings.db_path, lead_rows, daily_rows)
    index = pd.DatetimeIndex([hour])
    for lead in (1, 3, 7):
        frame = weather.lead_weather_frame(settings, index, lead)
        assert frame.loc[hour, "temperature_2m"] == pytest.approx(float(lead))
        assert frame.loc[hour, "day_temp_max"] == pytest.approx(float(lead + 10))


def test_weather_missing_flag(settings):
    settings = Settings(
        home=settings.home,
        db_path=settings.db_path,
        var_dir=settings.var_dir,
        weather_enabled=True,
    )
    index = pd.DatetimeIndex([datetime(2026, 1, 10, 12)])
    frame = weather.weather_frame(settings, index, now=datetime(2026, 1, 10, 11))
    assert frame.empty or frame.loc[index[0], "weather_missing"] == 1.0


def test_sync_archive_with_mocked_http(settings, monkeypatch):
    payload = {
        "hourly": {
            "time": ["2026-01-10T10:00", "2026-01-10T11:00"],
            "temperature_2m": [4.5, 5.5],
            "precipitation": [0.0, 0.2],
        },
        "daily": {
            "time": ["2026-01-10"],
            "temperature_2m_max": [7.0],
            "temperature_2m_min": [1.0],
            "precipitation_sum": [0.2],
            "sunshine_duration": [60.0],
            "weather_code": [3.0],
        },
    }
    calls = []

    def fake_get_json(url, params, attempts=3):
        calls.append((url, params))
        return payload

    monkeypatch.setattr(weather, "_get_json", fake_get_json)
    result = weather.sync_archive(settings, start=date(2026, 1, 10), end=date(2026, 1, 10))
    assert result == {"hourly": 2, "daily": 1}
    rows = db.fetch_weather(
        settings.db_path, datetime(2026, 1, 10), datetime(2026, 1, 11), kind="observed"
    )
    assert len(rows) == 2
    assert calls and calls[0][0] == weather.ARCHIVE_URL


def test_sync_previous_runs_with_mocked_http(settings, monkeypatch):
    settings = Settings(
        home=settings.home,
        db_path=settings.db_path,
        var_dir=settings.var_dir,
        weather_enabled=True,
    )
    times = [f"2026-01-10T{hour:02d}:00" for hour in range(24)]
    payload = {
        "hourly": {
            "time": times,
            "temperature_2m_previous_day1": [float(hour) for hour in range(24)],
            "temperature_2m_previous_day2": [float(hour + 10) for hour in range(24)],
        }
    }

    def fake_get_json(url, params, attempts=3):
        assert url == weather.PREVIOUS_RUNS_URL
        return payload

    monkeypatch.setattr(weather, "_get_json", fake_get_json)
    result = weather.sync_previous_runs(settings, start=date(2026, 1, 10), end=date(2026, 1, 10))
    assert result["hourly"] == 24 * len(weather.LEAD_DAYS)
    frame = weather.lead_weather_frame(
        settings, pd.DatetimeIndex([datetime(2026, 1, 10, 12)]), 2
    )
    assert frame.loc[datetime(2026, 1, 10, 12), "temperature_2m"] == pytest.approx(22.0)
    assert frame.loc[datetime(2026, 1, 10, 12), "day_temp_max"] == pytest.approx(33.0)
