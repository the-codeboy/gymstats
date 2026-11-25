"""Build the JSON payload for one day: observations, statistics and forecast."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd

from .. import calendar as rwth_calendar
from .. import data as gym_data
from .. import db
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


@dataclass
class _RangeEntry:
    loaded_at: float
    first: date | None
    last: date | None


class DayService:
    def __init__(self, settings: Settings, forecast_service: ForecastService, forecast_cache: ForecastCache):
        self.settings = settings
        self.forecast_service = forecast_service
        self.forecast_cache = forecast_cache
        self._actual_cache: dict[tuple[date, int], _ActualEntry] = {}
        self._range_cache: _RangeEntry | None = None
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
            self._actual_cache[key] = _ActualEntry(
                series=series, loaded_at=time.monotonic(), watermark=watermark
            )
            if len(self._actual_cache) > 128:
                oldest = sorted(self._actual_cache.items(), key=lambda item: item[1].loaded_at)[:48]
                for old_key, _ in oldest:
                    self._actual_cache.pop(old_key, None)
            return series

    def _range(self) -> tuple[date | None, date | None]:
        now = time.monotonic()
        with self._lock:
            cached = self._range_cache
            if cached is not None and now - cached.loaded_at < 5.0:
                return cached.first, cached.last
        first, last = db.observation_range(self.settings.db_path)
        result = (
            first.date() if first else None,
            last.date() if last else None,
        )
        with self._lock:
            self._range_cache = _RangeEntry(loaded_at=now, first=result[0], last=result[1])
        return result

    def get(self, day: date, *, now: datetime | None = None) -> dict[str, Any] | None:
        now = now or datetime.now(self.settings.tz)
        first_day, last_day = self._range()
        if first_day is None or last_day is None:
            return None
        today = now.date()
        # Forecasts are available for today and the next N days.  The upper
        # bound must not depend on the newest observation: when the scraper is
        # down for a day, tomorrow's week view must still be navigable.
        forecast_horizon = today + timedelta(days=self.settings.forecast_days_ahead)
        horizon = max(forecast_horizon, last_day)
        if day < first_day or day > horizon:
            return None
        series = self._actual(day)
        actual = gym_data.track_series_path(series, self.settings.tz)
        stats = gym_data.summarize_day(series, capacity=self.settings.max_capacity)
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
        forecast = None
        forecast_meta = None
        if is_today or is_future:
            self.forecast_cache.note_request(day, now)
            cached = self.forecast_cache.get(day, now, allow_stale=True)
            if cached and cached.get("points"):
                forecast = cached["points"]
                forecast_meta = {
                    "generated_at": cached.get("generated_at"),
                    "model_version": cached.get("model_version", "baseline"),
                    "kind": cached.get("kind", "baseline"),
                    "origin": cached.get("origin"),
                }
        best_window = self._best_window(forecast, now, is_today, day)
        week = self._week(day, now, first_day, last_day, horizon)

        latest, latest_value = db.latest_observation(self.settings.db_path)
        window_start = datetime(day.year, day.month, day.day, gym_data.DAY_START).replace(
            tzinfo=self.settings.tz
        )
        window_end = datetime(day.year, day.month, day.day).replace(tzinfo=self.settings.tz) + timedelta(
            days=1
        )
        payload = {
            "date": day.isoformat(),
            "weekday": WEEKDAYS[day.weekday()],
            "weekday_short": WEEKDAYS_SHORT[day.weekday()],
            "is_today": is_today,
            "is_future": is_future,
            "window": {
                "start": int(window_start.timestamp() * 1000),
                "end": int(window_end.timestamp() * 1000),
            },
            "now": int(now.timestamp() * 1000),
            "actual": actual,
            "forecast": forecast or [],
            "forecast_meta": forecast_meta,
            "current": current,
            "stats": stats,
            "best_window": best_window,
            "week": week,
            "range": {
                "first": first_day.isoformat(),
                "last": last_day.isoformat(),
                "forecast_through": forecast_horizon.isoformat(),
            },
            "updated_at": latest.isoformat(timespec="minutes") if latest else None,
            "latest_value": latest_value,
            "source": "https://buchung.hsz.rwth-aachen.de/angebote/aktueller_zeitraum/_Auslastung.html",
        }
        return payload

    @staticmethod
    def _best_window(
        forecast: list[list[float]] | None, now: datetime, is_today: bool, day: date
    ) -> dict[str, Any] | None:
        if not forecast or not is_today:
            return None
        open_hour, close_hour = rwth_calendar.opening_hours_for(day)
        tz = now.tzinfo
        open_min = open_hour * 60
        close_min = close_hour * 60
        cutoff = now.replace(tzinfo=None).timestamp() * 1000
        points = []
        for point in forecast:
            if point[0] <= cutoff:
                continue
            moment = datetime.fromtimestamp(point[0] / 1000, tz)
            minute = moment.hour * 60 + moment.minute
            if open_min <= minute < close_min:
                points.append((point[0], point[2], moment))
        if len(points) < 3:
            return None
        # Recommend a contiguous two-hour window with the lowest average
        # forecast. Only fall back to a shorter window when less than two
        # hours remain before closing.
        best: dict[str, Any] | None = None
        best_score = float("inf")
        if len(points) >= 12:
            for start in range(len(points) - 12 + 1):
                window = points[start : start + 12]
                score = sum(item[1] for item in window) / len(window)
                if score < best_score:
                    best_score = score
                    best = {
                        "from": window[0][2].strftime("%H:%M"),
                        "to": window[-1][2].strftime("%H:%M"),
                        "average": round(score),
                        "start": window[0][0],
                        "end": window[-1][0],
                    }
        else:
            score = sum(item[1] for item in points) / len(points)
            best = {
                "from": points[0][2].strftime("%H:%M"),
                "to": points[-1][2].strftime("%H:%M"),
                "average": round(score),
                "start": points[0][0],
                "end": points[-1][0],
            }
        return best

    def _week(
        self,
        day: date,
        now: datetime,
        first_day: date,
        last_day: date,
        horizon: date,
    ) -> dict[str, Any]:
        monday = day - timedelta(days=day.weekday())
        days = []
        for offset in range(7):
            current = monday + timedelta(days=offset)
            days.append(
                {
                    "date": current.isoformat(),
                    "weekday": WEEKDAYS_SHORT[current.weekday()],
                    "day": current.day,
                    "selected": current == day,
                    "is_today": current == now.date(),
                    "enabled": first_day <= current <= horizon,
                    "has_data": first_day <= current <= last_day,
                }
            )
        previous_day = day - timedelta(days=1)
        next_day = day + timedelta(days=1)
        return {
            "start": monday.isoformat(),
            "end": (monday + timedelta(days=6)).isoformat(),
            "days": days,
            "prev": max(first_day, previous_day).isoformat(),
            "next": min(horizon, next_day).isoformat(),
            "can_prev": previous_day >= first_day,
            "can_next": next_day <= horizon,
        }
