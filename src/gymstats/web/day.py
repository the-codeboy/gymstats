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

HISTORY_DAYS = 30
SCRAPE_STALE_SECONDS = 10 * 60
FORECAST_BLEND_MINUTES = 15


def scrape_status(settings: Settings, now: datetime) -> tuple[datetime | None, str | None, bool]:
    """Last successful scrape, its error, and whether the data is stale."""
    raw_last = db.get_meta(settings.db_path, "last_scraped")
    last: datetime | None = None
    if raw_last:
        try:
            last = datetime.fromisoformat(raw_last)
        except ValueError:
            last = None
        if last is not None:
            if last.tzinfo is not None:
                last = last.astimezone(settings.tz).replace(tzinfo=None)
            last = last.replace(microsecond=0)
    error = (db.get_meta(settings.db_path, "last_scrape_error") or "").strip() or None
    if error is not None or last is None:
        stale = True
    else:
        local_now = now.astimezone(settings.tz).replace(tzinfo=None) if now.tzinfo else now
        stale = (local_now - last).total_seconds() > SCRAPE_STALE_SECONDS
    return last, error, stale


def _forecast_peak(forecast: list[list[float]] | None) -> float | None:
    values = [
        float(point[2])
        for point in forecast or []
        if len(point) > 2 and point[2] is not None
    ]
    return max(values) if values else None


def _blend_forecast(
    forecast: list[list[float]] | None,
    anchor_at: datetime | None,
    anchor_value: float | None,
) -> list[list[float]] | None:
    """Pull a stale today forecast back to the latest observation.

    The forecast cache can be older than the latest reading.  Starting at the
    observation and decaying the correction over a short window keeps the line
    connected without throwing away the rest of the forecast.
    """
    if not forecast or anchor_at is None or anchor_value is None:
        return forecast
    anchor_ms = gym_data.epoch_ms(anchor_at)
    future = [point for point in forecast if point and point[0] >= anchor_ms]
    first = next(
        (point for point in future if len(point) > 2 and point[2] is not None),
        None,
    )
    if first is None:
        return forecast
    offset = float(anchor_value) - float(first[2])
    anchor = float(anchor_value)
    window_ms = FORECAST_BLEND_MINUTES * 60_000
    blended: list[list[float]] = [[anchor_ms, anchor, anchor, anchor]]
    for point in future:
        epoch = float(point[0])
        if epoch <= anchor_ms:
            continue
        weight = max(0.0, 1.0 - (epoch - anchor_ms) / window_ms)
        values: list[float | None] = [point[0]]
        for index in (1, 2, 3):
            raw = point[index] if len(point) > index else None
            values.append(None if raw is None else float(raw) + offset * weight)
        blended.append(values)  # type: ignore[arg-type]
    return blended


def _chart_scale(
    values: list[float], peaks: dict[date, float], floor: float | None = None
) -> int:
    if not peaks:
        peak = floor or 0.0
    else:
        peak = max(peaks.values())
        ranked = sorted(peaks.values())
        if len(ranked) >= 3 and ranked[-1] >= ranked[-2] * 1.35 and ranked[-1] - ranked[-2] >= 40:
            peak = min(peak, float(pd.Series(values).quantile(0.95)))
        if floor is not None:
            peak = max(peak, floor)
    for step in (100, 150, 200, 300):
        if peak <= step:
            return step
    return 300


@dataclass
class _ActualEntry:
    series: pd.Series
    loaded_at: float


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
            self._actual_cache[key] = _ActualEntry(series=series, loaded_at=time.monotonic())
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
        history_floor = today - timedelta(days=HISTORY_DAYS)
        first_day = max(first_day, history_floor)
        # Forecasts are available for today and the next N days.  The upper
        # bound must not depend on the newest observation: when the scraper is
        # down for a day, tomorrow's week view must still be navigable.
        forecast_horizon = today + timedelta(days=self.settings.forecast_days_ahead)
        horizon = max(forecast_horizon, last_day)
        if day < first_day or day > horizon:
            return None
        series = self._actual(day)
        actual = gym_data.track_series_path(series, self.settings.tz)
        stats = gym_data.summarize_day(series)
        is_today = day == today
        is_future = day > today
        is_closed = day in rwth_calendar.GYM_CLOSURES
        last_scraped, scrape_error, scrape_stale = scrape_status(self.settings, now)
        observed = series.dropna()
        last_value = float(observed.iloc[-1]) if len(observed) else None
        last_at = observed.index[-1] if len(observed) else None
        current = None
        if is_today and last_value is not None:
            open_hour, close_hour = rwth_calendar.opening_hours_for(day)
            minute_of_day = last_at.hour * 60 + last_at.minute
            is_open = open_hour * 60 <= minute_of_day < close_hour * 60
            current = {
                "people": round(last_value, 1),
                "at": last_at.strftime("%H:%M"),
                "verdict": "closed" if not is_open else "typical",
                "checked_at": last_scraped.strftime("%H:%M") if last_scraped else None,
                "stale": scrape_stale,
            }
        forecast = None
        forecast_meta = None
        if is_today or is_future:
            self.forecast_cache.note_request(day)
            cached = self.forecast_cache.get(day, now, allow_stale=True)
            if cached and cached.get("points"):
                forecast = cached["points"]
                forecast_meta = {
                    "generated_at": cached.get("generated_at"),
                    "model_version": cached.get("model_version", "baseline"),
                    "kind": cached.get("kind", "baseline"),
                    "origin": cached.get("origin"),
                }
        if is_today and forecast and last_value is not None and last_at is not None:
            forecast = _blend_forecast(forecast, last_at, last_value)
        best_windows = {} if day < today else self._best_windows(series, forecast, now, is_today, day)
        week = self._week(day, now, first_day, last_day, horizon)
        selected_peak = None
        if is_future or stats.get("peak") is None:
            selected_peak = _forecast_peak(forecast)
        if selected_peak is None and stats.get("peak") is not None:
            selected_peak = float(stats["peak"])
        week["scale"] = self._week_scale(week, day, forecast, selected_peak=selected_peak)
        strip = self._strip(day, now, first_day, last_day, horizon)

        latest, latest_value = db.latest_observation(self.settings.db_path)
        window_start = datetime(day.year, day.month, day.day, gym_data.DAY_START).replace(
            tzinfo=self.settings.tz
        )
        window_end = datetime(day.year, day.month, day.day).replace(tzinfo=self.settings.tz) + timedelta(
            days=1
        )
        week_hours = [
            rwth_calendar.opening_hours_for(date.fromisoformat(item["date"]))
            for item in week["days"]
        ]
        week_open = min(hours[0] for hours in week_hours)
        week_close = max(hours[1] for hours in week_hours)
        day_open, day_close = rwth_calendar.opening_hours_for(day)
        chart_start = datetime(day.year, day.month, day.day, int(week_open), tzinfo=self.settings.tz)
        chart_end = datetime(day.year, day.month, day.day, int(week_close), tzinfo=self.settings.tz)
        open_at = datetime(day.year, day.month, day.day, int(day_open), tzinfo=self.settings.tz)
        close_at = datetime(day.year, day.month, day.day, int(day_close), tzinfo=self.settings.tz)
        payload = {
            "date": day.isoformat(),
            "weekday": WEEKDAYS[day.weekday()],
            "weekday_short": WEEKDAYS_SHORT[day.weekday()],
            "is_today": is_today,
            "is_future": is_future,
            "is_closed": is_closed,
            "window": {
                "start": int(window_start.timestamp() * 1000),
                "end": int(window_end.timestamp() * 1000),
            },
            "chart": {
                "start": int(chart_start.timestamp() * 1000),
                "end": int(chart_end.timestamp() * 1000),
                "open": int(open_at.timestamp() * 1000),
                "close": int(close_at.timestamp() * 1000),
            },
            "now": int(now.timestamp() * 1000),
            "actual": actual,
            "forecast": forecast or [],
            "forecast_meta": forecast_meta,
            "current": current,
            "capacity": self.settings.max_capacity,
            "stats": stats,
            "best_windows": best_windows,
            "week": week,
            "strip": strip,
            "range": {
                "first": first_day.isoformat(),
                "last": last_day.isoformat(),
                "forecast_through": forecast_horizon.isoformat(),
            },
            "updated_at": latest.isoformat(timespec="minutes") if latest else None,
            "latest_value": latest_value,
            "last_scraped": last_scraped.isoformat(timespec="seconds") if last_scraped else None,
            "scrape_error": bool(scrape_error),
            "source": "https://buchung.hsz.rwth-aachen.de/angebote/aktueller_zeitraum/_Auslastung.html",
        }
        return payload

    def _best_windows(
        self,
        series: pd.Series,
        forecast: list[list[float]] | None,
        now: datetime,
        is_today: bool,
        day: date,
    ) -> dict[str, dict[str, Any]]:
        if day in rwth_calendar.GYM_CLOSURES:
            return {}
        open_hour, close_hour = rwth_calendar.opening_hours_for(day)
        open_min = open_hour * 60
        close_min = close_hour * 60
        start_min = open_min + 60
        end_min = close_min - 60
        if end_min <= start_min:
            return {}
        periods = {
            "morning": (start_min, min(12 * 60, end_min)),
            "noon": (max(12 * 60, start_min), min(16 * 60, end_min)),
            "evening": (max(16 * 60, start_min), end_min),
        }
        tz = now.tzinfo
        cutoff = int(now.timestamp() * 1000)
        actual_points = []
        for timestamp, value in series.dropna().items():
            epoch = gym_data.epoch_ms(timestamp, tz)
            actual_points.append((epoch, float(value), timestamp.hour * 60 + timestamp.minute, timestamp))
        forecast_points = []
        for point in forecast or []:
            if is_today and point[0] <= cutoff:
                continue
            moment = datetime.fromtimestamp(point[0] / 1000, tz)
            forecast_points.append((point[0], point[2], moment.hour * 60 + moment.minute, moment))

        profile_points = []
        if is_today:
            # When today's morning is already over and the live archive is
            # sparse, use the same-weekday profile so the three-row layout and
            # the "would have been best" hint stay useful.
            try:
                recent = self.forecast_service.series_store.get(now.replace(tzinfo=None))
                profile = gym_data.seasonal_profile(recent.target, day)
                for timestamp, value in profile["median"].dropna().items():
                    epoch = gym_data.epoch_ms(timestamp, tz)
                    profile_points.append(
                        (epoch, float(value), timestamp.hour * 60 + timestamp.minute, timestamp)
                    )
            except Exception:
                profile_points = []

        def pick(candidates: list[tuple], size: int) -> dict[str, Any] | None:
            if len(candidates) < 3:
                return None
            if len(candidates) < size:
                window = candidates
            else:
                window = candidates[:size]
                best_score = sum(item[1] for item in window) / size
                for index in range(1, len(candidates) - size + 1):
                    trial = candidates[index : index + size]
                    score = sum(item[1] for item in trial) / size
                    if score < best_score:
                        best_score = score
                        window = trial
            score = sum(item[1] for item in window) / len(window)
            # Round out to quarter-hour boundaries so the suggested period is
            # easy to act on and always covers at least the sampled hour.
            start_epoch = (window[0][0] // 900_000) * 900_000
            end_epoch = ((window[-1][0] + 899_999) // 900_000) * 900_000
            close_dt = datetime(day.year, day.month, day.day, int(close_hour)).replace(tzinfo=tz)
            end_epoch = min(end_epoch, int(close_dt.timestamp() * 1000))
            if end_epoch - start_epoch < 3_600_000:
                step = 3_600_000 - (end_epoch - start_epoch)
                end_epoch = min(end_epoch + step, int(close_dt.timestamp() * 1000))
            if end_epoch - start_epoch < 3_600_000:
                return None
            start_moment = datetime.fromtimestamp(start_epoch / 1000, tz)
            end_moment = datetime.fromtimestamp(end_epoch / 1000, tz)
            return {
                "from": start_moment.strftime("%H:%M"),
                "to": end_moment.strftime("%H:%M"),
                "average": round(score),
                "start": start_epoch,
                "end": end_epoch,
                "past": bool(not forecast or (is_today and window[-1][0] <= cutoff)),
            }

        windows: dict[str, dict[str, Any]] = {}
        for key, (low, high) in periods.items():
            if high <= low:
                continue
            future = [item for item in forecast_points if low <= item[2] < high]
            observed = [item for item in actual_points if low <= item[2] < high]
            if is_today:
                observed = [item for item in observed if item[0] <= cutoff]
            chosen = pick(future, 6) or pick(observed, 12)
            if chosen is None and is_today:
                chosen = pick(
                    [item for item in profile_points if low <= item[2] < high],
                    6,
                )
                if chosen is not None:
                    chosen["past"] = True
            if chosen is not None:
                # An observed window is historical even when today is selected.
                if chosen["end"] <= cutoff or day < now.date():
                    chosen["past"] = True
                windows[key] = chosen
        return windows

    def _week_scale(
        self,
        week: dict[str, Any],
        selected: date,
        forecast: list[list[float]] | None,
        selected_peak: float | None = None,
    ) -> int:
        """One chart scale for the visible week, with fixed steps.

        Daily peaks set the scale.  A single freak peak is capped at the
        week's 95th percentile so it clips instead of flattening every other
        day in the chart.  The selected day is never clipped: its displayed
        peak is a floor after the outlier cap.
        """
        start = datetime.fromisoformat(week["start"])
        end = datetime.fromisoformat(week["end"]) + timedelta(days=1)
        rows = db.fetch_observations(self.settings.db_path, start, end)
        values = [float(value) for _, value in rows]
        peaks: dict[date, float] = {}
        for moment, value in rows:
            peaks[moment.date()] = max(peaks.get(moment.date(), 0.0), float(value))
        for point in forecast or []:
            value = float(point[2]) if len(point) > 2 and point[2] is not None else None
            if value is None:
                continue
            values.append(value)
            peaks[selected] = max(peaks.get(selected, 0.0), value)
        floor = selected_peak if selected_peak is not None else peaks.get(selected)
        return _chart_scale(values, peaks, floor=floor)

    def _strip(
        self,
        day: date,
        now: datetime,
        first_day: date,
        last_day: date,
        horizon: date,
    ) -> list[dict[str, Any]]:
        """One continuous date range for the horizontally scrolling mobile strip."""
        days = []
        current = first_day
        while current <= horizon:
            days.append(
                {
                    "date": current.isoformat(),
                    "weekday": WEEKDAYS_SHORT[current.weekday()],
                    "weekday_index": current.weekday(),
                    "day": current.day,
                    "selected": current == day,
                    "is_today": current == now.date(),
                    "enabled": first_day <= current <= horizon,
                    "has_data": first_day <= current <= last_day,
                }
            )
            current += timedelta(days=1)
        return days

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
                    "weekday_index": current.weekday(),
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
            "has_today": any(item["is_today"] for item in days),
            "prev": max(first_day, previous_day).isoformat(),
            "next": min(horizon, next_day).isoformat(),
            "can_prev": previous_day >= first_day,
            "can_next": next_day <= horizon,
        }
