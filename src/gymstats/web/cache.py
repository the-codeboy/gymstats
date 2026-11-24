"""Forecast cache with the refresh policy requested for the live site.

During the day a forecast is refreshed at most once per hour when the site is
idle, and every five minutes while somebody has requested the page in the last
five minutes.  Requests are served from the cache immediately; stale entries are
refreshed by a background thread rather than blocking the response.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from ..config import Settings
from ..forecast.service import ForecastService

log = logging.getLogger(__name__)


@dataclass
class CacheEntry:
    payload: dict[str, Any]
    computed_monotonic: float
    computed_at: str
    model_version: str
    date: str


def forecast_ttl(
    now: datetime,
    last_request_monotonic: float | None,
    *,
    active_seconds: int = 300,
    idle_seconds: int = 3600,
    night_seconds: int = 6 * 3600,
    day_start: int = 6,
    day_end: int = 23,
) -> int:
    if not (day_start <= now.hour < day_end):
        return night_seconds
    if last_request_monotonic is not None and (time.monotonic() - last_request_monotonic) <= active_seconds:
        return active_seconds
    return idle_seconds


class ForecastCache:
    def __init__(self, settings: Settings, service: ForecastService):
        self.settings = settings
        self.service = service
        self._entries: dict[str, CacheEntry] = {}
        self._requests: dict[str, float] = {}
        self._lock = threading.RLock()
        self._computing: set[str] = set()
        self._dir = settings.cache_dir / "forecast"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._load_disk()

    def _path(self, day: date) -> Path:
        return self._dir / f"{day.isoformat()}.json"

    def _load_disk(self) -> None:
        for path in self._dir.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                payload = data["payload"]
                entry = CacheEntry(
                    payload=payload,
                    computed_monotonic=0.0,
                    computed_at=data.get("computed_at", ""),
                    model_version=data.get("model_version", ""),
                    date=data.get("date", ""),
                )
                self._entries[entry.date] = entry
            except Exception:
                log.debug("could not read forecast cache %s", path, exc_info=True)

    def note_request(self, day: date, now: datetime) -> None:
        with self._lock:
            self._requests[day.isoformat()] = time.monotonic()

    def ttl_for(self, day: date, now: datetime) -> int:
        with self._lock:
            last = self._requests.get(day.isoformat())
        return forecast_ttl(
            now,
            last,
            active_seconds=self.settings.forecast_active_seconds,
            idle_seconds=self.settings.forecast_idle_seconds,
            night_seconds=self.settings.forecast_night_seconds,
        )

    def is_fresh(self, entry: CacheEntry | None, day: date, now: datetime) -> bool:
        if entry is None:
            return False
        if entry.model_version != self.service.model_version:
            return False
        age = time.monotonic() - entry.computed_monotonic
        # Entries restored from disk have no monotonic age; their wall-clock
        # timestamp is used instead.
        if entry.computed_monotonic == 0.0 and entry.computed_at:
            try:
                generated = datetime.fromisoformat(entry.computed_at)
                age = (now - generated).total_seconds()
            except Exception:
                age = float("inf")
        return age < self.ttl_for(day, now)

    def get(self, day: date, now: datetime, *, allow_stale: bool = True) -> dict[str, Any] | None:
        key = day.isoformat()
        with self._lock:
            entry = self._entries.get(key)
            if self.is_fresh(entry, day, now):
                return entry.payload
            if entry is not None and allow_stale:
                self._spawn_refresh(day, now)
                return entry.payload
        return self.refresh(day, now)

    def refresh(self, day: date, now: datetime | None = None) -> dict[str, Any] | None:
        now = now or datetime.now(self.settings.tz)
        key = day.isoformat()
        with self._lock:
            if key in self._computing:
                entry = self._entries.get(key)
                return entry.payload if entry else None
            self._computing.add(key)
        try:
            payload = self.service.predict_day(day, now)
            if payload is None:
                return None
            payload = dict(payload)
            entry = CacheEntry(
                payload=payload,
                computed_monotonic=time.monotonic(),
                computed_at=datetime.now(self.settings.tz).isoformat(timespec="seconds"),
                model_version=payload.get("model_version", "baseline"),
                date=key,
            )
            with self._lock:
                self._entries[key] = entry
            self._write_disk(entry)
            return payload
        except Exception:
            log.exception("forecast refresh failed for %s", day)
            return None
        finally:
            with self._lock:
                self._computing.discard(key)

    def _spawn_refresh(self, day: date, now: datetime) -> None:
        thread = threading.Thread(target=self.refresh, args=(day, now), daemon=True, name=f"forecast-{day}")
        thread.start()

    def _write_disk(self, entry: CacheEntry) -> None:
        path = self._path(date.fromisoformat(entry.date))
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(
                {
                    "date": entry.date,
                    "model_version": entry.model_version,
                    "computed_at": entry.computed_at,
                    "payload": entry.payload,
                },
                separators=(",", ":"),
                default=str,
            ),
            encoding="utf-8",
        )
        tmp.replace(path)

    def health(self) -> dict[str, Any]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "computing": sorted(self._computing),
                "last_requests": dict(self._requests),
            }


class ForecastScheduler:
    """Small background loop that keeps today's forecast warm."""

    def __init__(self, cache: ForecastCache, settings: Settings, *, interval: float = 20.0):
        self.cache = cache
        self.settings = settings
        self.interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_tick: str | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, name="forecast-scheduler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self.tick()
            except Exception:
                log.exception("forecast scheduler tick failed")

    def tick(self) -> None:
        now = datetime.now(self.settings.tz)
        today = now.date()
        with self.cache._lock:
            entry = self.cache._entries.get(today.isoformat())
        if not self.cache.is_fresh(entry, today, now):
            self._last_tick = now.isoformat(timespec="seconds")
            self.cache.refresh(today, now)
