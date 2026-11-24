"""Build the JSON payload for one day: observations, statistics and forecast."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from .. import data as gym_data
from .. import db
from .. import calendar as rwth_calendar
from ..config import Settings
from ..forecast.service import ForecastService
from .cache import ForecastCache

WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
WEEKDAYS_SHORT = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


@dataclass
class _ActualEntry:
    series: pd.Series
    loaded_at: float
    watermark: int


class DayService:
    def __init__(self, settings: Settings, forecast_service: ForecastService, forecast_cache: ForecastCache):
        self.settings = settings
        self.forecast_service = forecast_service
        self.forecast_cache = forecast_cache
        self._actual_cache: dict[tuple[date, int], _ActualEntry] = {}
        self._lock = threading.Lock()

    def _watermark(self) -> int:
        return int(db.watermark(self.settings.db_path)["max_rowid"])

    def _actual(self, day: date) -> pd.Series:
        watermark = self._watermark()
        now = datetime.now(self.settings.tz)
        ttl = 30 if day == now.date() else 3600
        key = (day, watermark)
        with self._lock:
            entry = self._actual_cache.get(key)
            if entry and time.monotonic() - entry.loaded_at < ttl:
                return entry.series
            series = gym_data.load_day(self.settings, day)
            self._actual_cache[key] = _ActualEntry(series=series, loaded_at=time.monotonic(), watermark=watermark)
            if len(self._actual_cache) > 96:
                oldest = sorted(self._actual_cache.items(), key=lambda item: item[1].loaded_at)[:32]
                for old_key, _ in oldest:
                    self._actual_cache.pop(old_key, None)
            return series

    def _range(self) -> tuple[date | None, date | None]:
        first, last = db.observation_range(self.settings.db_path)
        return (first.date() if first else None, last.date() if last else None)

    def get(self, day: date, *, now: datetime | None = None) -> dict[str, Any] | None:
        now = now or datetime.now(self.settings.tz)
        first_day, last_day = self._range()
        if first_day is None or last_day is None:
            return None
        horizon = last_day + timedelta(days=self.settings.forecast_days_ahead)
        if day < first_day or day > horizon:
            return None
        series = self._actual(day)
        actual = gym_data.track_series_path(series, self.settings.tz)
        stats = gym_data.summarize_day(series, capacity=self.settings.max_capacity)
        today = now.date()
        is_today = day == today
        is_future = day > today
        observed = series.dropna()
        last_value = float(observed.iloc[-1]) if len(observed) else None
        last_at = observed.index[-1] if len(observed) else None
        current = None
        if is_today and last_value is not None:
            recent = self.forecast_service.series_store.get(now.replace(tzinfo=None))
            open_hour, close_hour = rwth_calendar.opening_hours_for(day)
            minute_of_day = last_at.hour * 60 + last_at.minute
            is_open = open_hour * 60 <= minute_of_day < close_hour * 60
            percentile = (
                gym_data.percentile_of_current(recent.target, day, last_at.to_pydatetime(), last_value)
                if is_open
                else None
            )
            current = {
                "people": round(last_value, 1),
                "at": last_at.strftime("%H:%M"),
                "percentile": None if percentile is None else round(percentile),
                "verdict": "closed" if not is_open else gym_data.verdict(percentile, last_value),
                "stale": (now.replace(tzinfo=None) - last_at.to_pydatetime()).total_seconds() > 600,
            }
        last_week = None
        if day >= first_day + timedelta(days=7):
            previous = self._actual(day - timedelta(days=7))
            last_week = gym_data.summarize_day(previous, capacity=self.settings.max_capacity)

        forecast = None
        forecast_meta = None
        if is_today or is_future:
            if is_today:
                self.forecast_cache.note_request(day, now)
            cached = self.forecast_cache.get(day, now, allow_stale=True)
            if cached and cached.get("points"):
                forecast = cached["points"]
                forecast_meta = {
                    "generated_at": cached["generated_at"],
                    "model_version": cached["model_version"],
                    "kind": cached["kind"],
                    "origin": cached["origin"],
                }
        best_time = self._best_time(forecast, now, is_today)
        week = self._week(day, now, first_day, last_day, horizon)

        latest, latest_value = db.latest_observation(self.settings.db_path)
        window_start = datetime(day.year, day.month, day.day, 6).replace(tzinfo=self.settings.tz)
        window_end = datetime(day.year, day.month, day.day).replace(tzinfo=self.settings.tz) + timedelta(days=1)
        payload = {
            "date": day.isoformat(),
            "weekday": WEEKDAYS[day.weekday()],
            "weekday_short": WEEKDAYS_SHORT[day.weekday()],
            "is_today": is_today,
            "is_future": is_future,
            "window": {"start": int(window_start.timestamp() * 1000), "end": int(window_end.timestamp() * 1000)},
            "now": int(now.timestamp() * 1000),
            "actual": actual,
            "forecast": forecast or [],
            "forecast_meta": forecast_meta,
            "current": current,
            "stats": stats,
            "last_week": last_week,
            "best_time": best_time,
            "week": week,
            "range": {
                "first": first_day.isoformat(),
                "last": last_day.isoformat(),
                "forecast_through": horizon.isoformat(),
            },
            "updated_at": latest.isoformat(timespec="minutes") if latest else None,
            "latest_value": latest_value,
            "source": "https://buchung.hsz.rwth-aachen.de/angebote/aktueller_zeitraum/_Auslastung.html",
        }
        return payload

    @staticmethod
    def _best_time(forecast: list[list[float]] | None, now: datetime, is_today: bool) -> dict[str, Any] | None:
        if not forecast:
            return None
        points = forecast
        if is_today:
            cutoff = now.replace(tzinfo=None).timestamp() * 1000
            points = [p for p in forecast if p[0] > cutoff]
        if not points:
            return None
        best = min(points, key=lambda p: p[2])
        peak = max(points, key=lambda p: p[2])
        tz = now.tzinfo
        best_dt = datetime.fromtimestamp(best[0] / 1000, tz)
        peak_dt = datetime.fromtimestamp(peak[0] / 1000, tz)
        return {
            "quiet_at": best_dt.strftime("%H:%M"),
            "quiet_value": round(best[2]),
            "peak_at": peak_dt.strftime("%H:%M"),
            "peak_value": round(peak[2]),
            "window_end": datetime.fromtimestamp(points[-1][0] / 1000, tz).strftime("%H:%M"),
        }

    def _week(self, day: date, now: datetime, first_day: date, last_day: date, horizon: date) -> dict[str, Any]:
        monday = day - timedelta(days=day.weekday())
        days = []
        for offset in range(7):
            d = monday + timedelta(days=offset)
            days.append(
                {
                    "date": d.isoformat(),
                    "weekday": WEEKDAYS_SHORT[d.weekday()],
                    "day": d.day,
                    "selected": d == day,
                    "is_today": d == now.date(),
                    "enabled": first_day <= d <= horizon,
                    "has_data": d <= last_day,
                }
            )
        return {
            "start": monday.isoformat(),
            "end": (monday + timedelta(days=6)).isoformat(),
            "days": days,
            "prev": max(first_day, monday - timedelta(days=7)).isoformat(),
            "next": min(horizon, monday + timedelta(days=7)).isoformat(),
            "can_prev": monday - timedelta(days=7) >= first_day,
            "can_next": monday + timedelta(days=7) <= horizon,
        }
