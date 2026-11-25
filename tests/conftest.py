"""Shared fixtures: temporary databases and synthetic observations."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

import numpy as np
import pytest

from gymstats import db
from gymstats.config import Settings


@pytest.fixture()
def settings(tmp_path):
    settings = Settings(
        home=tmp_path,
        db_path=tmp_path / "test.db",
        var_dir=tmp_path / "var",
        weather_enabled=False,
    )
    settings.ensure_dirs()
    db.init_db(settings.db_path)
    return settings


def synthetic_people(moment: datetime) -> int:
    """A smooth weekly/intraday pattern with a little deterministic noise."""
    hour = moment.hour + moment.minute / 60
    weekday = moment.weekday()
    if weekday >= 5:
        open_hour, close_hour = 10.0, 22.0
        scale = 0.75
    else:
        open_hour, close_hour = 7.0, 23.0
        scale = 1.0
    if hour < open_hour or hour >= close_hour:
        return 0
    lunch = 45 * np.exp(-((hour - 12.2) ** 2) / 2.0)
    evening = 95 * np.exp(-((hour - 18.3) ** 2) / 3.0)
    base = 10 + scale * (lunch + evening)
    noise = 3.0 * np.sin(moment.toordinal() * 0.7 + hour)
    return int(max(0, round(base + noise)))


def seed_observations(
    settings: Settings,
    *,
    days: int = 140,
    end: date | None = None,
    step_minutes: int = 5,
    start_hour: int = 0,
    end_hour: int = 24,
) -> tuple[date, date]:
    end = end or datetime.now(settings.tz).date()
    first = end - timedelta(days=days - 1)
    rows: list[tuple[datetime, int]] = []
    day = first
    while day <= end:
        moment = datetime.combine(day, time(start_hour))
        stop = datetime.combine(day, time(0)) + timedelta(hours=end_hour)
        while moment < stop:
            rows.append((moment, synthetic_people(moment)))
            moment += timedelta(minutes=step_minutes)
        day += timedelta(days=1)
    db.insert_observations(settings.db_path, rows)
    return first, end


def weather_rows(
    times: list[datetime],
    *,
    temperature: float | None,
    precipitation: float = 0.0,
) -> list[dict]:
    return [
        {
            "timestamp": db.format_timestamp(moment),
            "fetched_at": db.format_timestamp(datetime.now()),
            "temperature_2m": temperature,
            "apparent_temperature": temperature,
            "precipitation": precipitation,
            "precipitation_probability": None,
            "rain": precipitation,
            "snowfall": 0.0,
            "cloud_cover": 50.0,
            "sunshine_duration": 0.0,
            "wind_speed_10m": 10.0,
            "weather_code": 1.0,
        }
        for moment in times
    ]


def daily_weather_rows(days: list[date], *, maximum: float, minimum: float = 0.0) -> list[dict]:
    return [
        {
            "date": day.isoformat(),
            "fetched_at": db.format_timestamp(datetime.now()),
            "temperature_2m_max": maximum,
            "temperature_2m_min": minimum,
            "precipitation_sum": 0.0,
            "sunshine_duration": 100.0,
            "weather_code": 1.0,
        }
        for day in days
    ]
