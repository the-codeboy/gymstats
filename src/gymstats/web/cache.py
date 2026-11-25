"""Forecast cache with the refresh policy used by the live site.

Policy
------
During the day (06:00-23:00 local time) a forecast is refreshed at most once
per hour while the site is idle.  As soon as somebody requested a day in the
last five minutes, refreshes are allowed every five minutes.  At night the
entry is kept for six hours.

Requests are always served from the in-memory cache immediately.  A stale
entry is revalidated in a background thread (stale-while-revalidate).  The
first request for a completely missing entry waits only for a short, bounded
period; the page is never held hostage by model training or a slow prediction.

Disk entries are written atomically and are tagged with the model version and
the database watermark.  An artifact produced by an older model is never
served, even when its TTL has not expired yet.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from .. import db
from ..config import Settings
from ..forecast.service import ForecastService

log = logging.getLogger(__name__)

SCHEMA_VERSION = 2

try:  # pragma: no cover - the import itself is exercised on Linux
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]


def forecast_ttl(
    now: datetime,
    last_request_monotonic: float | None,
    *,
    active_seconds: int = 300,
    idle_seconds: int = 3600,
    night_seconds: int = 6 * 3600,
    day_start: int = 6,
    day_end: int = 23,
    monotonic: float | None = None,
) -> int:
    """Return the cache TTL in seconds for a request at ``now``.

    ``now`` is local time.  ``last_request_monotonic`` is a value from
    :func:`time.monotonic`; tests can pass ``monotonic`` explicitly instead of
    sleeping.
    """
    if not (day_start <= now.hour < day_end):
        return int(night_seconds)
    current = time.monotonic() if monotonic is None else monotonic
    if last_request_monotonic is not None and (current - last_request_monotonic) <= active_seconds:
        return int(active_seconds)
    return int(idle_seconds)


def _as_local(value: datetime, tz: Any) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=tz)
    return value


def _parse_timestamp(raw: object, tz: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw:
        return None
    try:
        value = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return _as_local(value, tz)


def _seconds_since(now: datetime, then: datetime) -> float:
    """Difference in seconds that also works for naive/aware mixtures."""
    if then.tzinfo is not None and now.tzinfo is None:
        then = then.replace(tzinfo=None)
    elif then.tzinfo is None and now.tzinfo is not None:
        then = then.replace(tzinfo=now.tzinfo)
    return (now - then).total_seconds()


@dataclass
class CacheEntry:
    payload: dict[str, Any]
    computed_at: datetime
    model_version: str
    date: str
    watermark: int = 0
    # Monotonic age is only meaningful inside the process that computed the
    # entry.  Entries read from disk use ``computed_at`` instead.
    computed_monotonic: float = 0.0

    def age_seconds(self, now: datetime, monotonic: float) -> float:
        if self.computed_monotonic > 0:
            return monotonic - self.computed_monotonic
        return _seconds_since(now, self.computed_at)


class ForecastCache:
    """Thread- and process-safe cache for per-day forecast payloads."""

    def __init__(
        self,
        settings: Settings,
        service: ForecastService,
        *,
        cold_wait: float | None = None,
        retry_cooldown: float = 30.0,
        monotonic: Callable[[], float] | None = None,
        wall_clock: Callable[[], datetime] | None = None,
    ):
        self.settings = settings
        self.service = service
        self.cold_wait = (
            float(cold_wait)
            if cold_wait is not None
            else float(getattr(settings, "forecast_cold_wait_seconds", 0.35))
        )
        self.retry_cooldown = float(retry_cooldown)
        self._monotonic = monotonic or time.monotonic
        self._wall_clock = wall_clock or (lambda: datetime.now(self.settings.tz))
        self._entries: dict[str, CacheEntry] = {}
        self._requests: dict[str, float] = {}
        self._last_request: float | None = None
        self._lock = threading.RLock()
        self._computing: set[str] = set()
        self._threads: set[threading.Thread] = set()
        self._events: dict[str, threading.Event] = {}
        self._last_attempt: dict[str, float] = {}
        self._last_error: dict[str, str] = {}
        self._watermark_cache: tuple[float, int] | None = None
        self._refresh_count = 0
        self._dir = settings.cache_dir / "forecast"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._load_disk()

    # ------------------------------------------------------------------ paths

    def _path(self, day: date) -> Path:
        return self._dir / f"{day.isoformat()}.json"

    def _lock_path(self, day: date) -> Path:
        return self._dir / f"{day.isoformat()}.lock"

    # -------------------------------------------------------------- disk I/O

    def _read_disk(self, day: date) -> CacheEntry | None:
        path = self._path(day)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except Exception:
            log.debug("could not read forecast cache %s", path, exc_info=True)
            return None
        if not isinstance(data, dict) or data.get("date") != day.isoformat():
            return None
        payload = data.get("payload")
        if not isinstance(payload, dict):
            return None
        computed_at = _parse_timestamp(data.get("computed_at"), self.settings.tz)
        if computed_at is None:
            return None
        try:
            watermark = int(data.get("watermark") or 0)
        except (TypeError, ValueError):
            watermark = 0
        model_version = str(data.get("model_version") or payload.get("model_version") or "baseline")
        return CacheEntry(
            payload=payload,
            computed_at=computed_at,
            model_version=model_version,
            date=day.isoformat(),
            watermark=watermark,
        )

    def _load_disk(self) -> None:
        for path in self._dir.glob("*.json"):
            try:
                day = date.fromisoformat(path.stem)
            except ValueError:
                continue
            entry = self._read_disk(day)
            if entry is not None:
                self._entries[entry.date] = entry

    def _write_disk(self, entry: CacheEntry) -> None:
        path = self._path(date.fromisoformat(entry.date))
        payload = {
            "schema": SCHEMA_VERSION,
            "date": entry.date,
            "model_version": entry.model_version,
            "watermark": entry.watermark,
            "computed_at": entry.computed_at.isoformat(timespec="seconds"),
            "payload": entry.payload,
        }
        fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, separators=(",", ":"), default=str)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, path)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(temp_name)
            raise

    @contextlib.contextmanager
    def _disk_lock(self, day: date):
        """Best-effort advisory lock shared by processes.

        The lock is released automatically when the process dies.  On
        platforms without ``fcntl`` the in-process lock is still effective.
        """
        if fcntl is None:  # pragma: no cover - non-POSIX fallback
            yield True
            return
        path = self._lock_path(day)
        handle = None
        acquired = False
        try:
            handle = path.open("a+")
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
            except (BlockingIOError, OSError):
                acquired = False
            yield acquired
        finally:
            if handle is not None:
                if acquired:
                    with contextlib.suppress(OSError):
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                handle.close()

    # ------------------------------------------------------------ versioning

    def _current_model_version(self) -> str | None:
        try:
            return str(self.service.model_version)
        except Exception:
            log.exception("could not read the forecast model version")
            return None

    def _current_watermark(self) -> int:
        now = self._monotonic()
        cached = self._watermark_cache
        if cached is not None and now - cached[0] < 1.0:
            return cached[1]
        try:
            value = int(db.watermark(self.settings.db_path)["max_rowid"])
        except Exception:
            value = 0
        self._watermark_cache = (now, value)
        return value

    # --------------------------------------------------------------- requests

    def note_request(self, day: date, now: datetime | None = None) -> None:
        current = self._monotonic()
        with self._lock:
            self._last_request = current
            self._requests[day.isoformat()] = current

    def _last_request_for(self, day: date) -> float | None:
        with self._lock:
            values = [value for value in (self._last_request, self._requests.get(day.isoformat())) if value is not None]
        return max(values) if values else None

    def ttl_for(self, day: date, now: datetime) -> int:
        return forecast_ttl(
            now,
            self._last_request_for(day),
            active_seconds=self.settings.forecast_active_seconds,
            idle_seconds=self.settings.forecast_idle_seconds,
            night_seconds=self.settings.forecast_night_seconds,
            day_start=self.settings.day_start_hour,
            day_end=self.settings.day_end_hour,
            monotonic=self._monotonic(),
        )

    def _is_fresh(
        self,
        entry: CacheEntry | None,
        day: date,
        now: datetime,
        *,
        model_version: str | None,
        watermark: int,
    ) -> bool:
        if entry is None or entry.model_version != model_version:
            return False
        if entry.date != day.isoformat():
            return False
        # A replaced/truncated database is a hard invalidation.  A growing
        # database is handled by the policy TTL, so a new observation cannot
        # turn into a refresh storm while the site is idle.
        if entry.watermark and watermark < entry.watermark:
            return False
        age = entry.age_seconds(now, self._monotonic())
        if age < 0:
            # Wall-clock changes (or a disk entry from the future) should not
            # make us recompute in a loop.
            return True
        return age < self.ttl_for(day, now)

    def is_fresh(self, entry: CacheEntry | None, day: date, now: datetime) -> bool:
        return self._is_fresh(
            entry,
            day,
            now,
            model_version=self._current_model_version(),
            watermark=self._current_watermark(),
        )

    # ------------------------------------------------------------- lookup API

    def peek(self, day: date) -> CacheEntry | None:
        """Return the in-memory/disk entry without triggering a refresh."""
        key = day.isoformat()
        with self._lock:
            entry = self._entries.get(key)
        if entry is not None:
            return entry
        entry = self._read_disk(day)
        if entry is not None:
            with self._lock:
                self._entries[key] = entry
        return entry

    def get(
        self,
        day: date,
        now: datetime | None = None,
        *,
        allow_stale: bool = True,
        wait: float | None = None,
    ) -> dict[str, Any] | None:
        now = now or self._wall_clock()
        key = day.isoformat()
        model_version = self._current_model_version()
        watermark = self._current_watermark()
        entry = self.peek(day)

        if entry is not None and self._is_fresh(
            entry, day, now, model_version=model_version, watermark=watermark
        ):
            return entry.payload

        # Serve a same-version stale entry immediately and revalidate behind
        # the request.  Entries from another model version are never served.
        if (
            entry is not None
            and allow_stale
            and entry.model_version == model_version
            and not (entry.watermark and watermark < entry.watermark)
        ):
            self._spawn_refresh(day, now)
            return entry.payload

        # Cold start: start the computation and wait only for a bounded time.
        self._spawn_refresh(day, now)
        deadline = self._monotonic() + (self.cold_wait if wait is None else float(wait))
        event = self._event_for(key)
        while True:
            entry = self.peek(day)
            if (
                entry is not None
                and entry.model_version == model_version
                and not (entry.watermark and watermark < entry.watermark)
            ):
                return entry.payload
            remaining = deadline - self._monotonic()
            if remaining <= 0:
                return None
            if event is not None:
                event.wait(min(remaining, 0.05))
            else:
                time.sleep(min(remaining, 0.01))
            event = self._event_for(key)
            if event is None and not self._is_computing(key):
                # The background computation finished (successfully or not).
                entry = self.peek(day)
                if (
                    entry is not None
                    and entry.model_version == model_version
                    and not (entry.watermark and watermark < entry.watermark)
                ):
                    return entry.payload
                return None

    # ----------------------------------------------------------- computation

    def _event_for(self, key: str) -> threading.Event | None:
        with self._lock:
            return self._events.get(key)

    def _is_computing(self, key: str) -> bool:
        with self._lock:
            return key in self._computing

    def _begin_compute(self, key: str) -> tuple[bool, threading.Event | None]:
        now = self._monotonic()
        with self._lock:
            if key in self._computing:
                return False, self._events.get(key)
            # Only failed attempts are rate limited.  A stale entry must be
            # revalidatable immediately after a successful computation.
            last_failure = self._last_attempt.get(key)
            if last_failure is not None and now - last_failure < self.retry_cooldown:
                return False, self._events.get(key)
            event = threading.Event()
            self._computing.add(key)
            self._events[key] = event
            return True, event

    def _finish_compute(self, key: str, event: threading.Event) -> None:
        with self._lock:
            self._computing.discard(key)
            if self._events.get(key) is event:
                self._events.pop(key, None)
        event.set()

    def _wait_for_disk(self, day: date, timeout: float) -> CacheEntry | None:
        deadline = self._monotonic() + max(0.0, timeout)
        while True:
            entry = self._read_disk(day)
            if entry is not None:
                with self._lock:
                    self._entries[day.isoformat()] = entry
                return entry
            if self._monotonic() >= deadline:
                return None
            time.sleep(0.025)

    def _compute(self, day: date, now: datetime, event: threading.Event) -> dict[str, Any] | None:
        key = day.isoformat()
        try:
            with self._disk_lock(day) as acquired:
                if not acquired:
                    # Another process is computing.  It will write the same
                    # atomic artifact; wait briefly instead of duplicating the
                    # model prediction.
                    entry = self._wait_for_disk(day, self.cold_wait)
                    return entry.payload if entry is not None else None

                # A different process may have finished between our lookup and
                # acquiring the lock.  Reuse a fresh artifact if there is one.
                existing = self._read_disk(day)
                model_version = self._current_model_version()
                watermark = self._current_watermark()
                if existing is not None and self._is_fresh(
                    existing, day, now, model_version=model_version, watermark=watermark
                ):
                    with self._lock:
                        self._entries[key] = existing
                    return existing.payload

                payload = self.service.predict_day(day, now)
                if payload is None:
                    with self._lock:
                        self._last_error[key] = "prediction returned no payload"
                        self._last_attempt[key] = self._monotonic()
                    return None
                payload = dict(payload)
                entry = CacheEntry(
                    payload=payload,
                    computed_at=now,
                    model_version=str(payload.get("model_version") or model_version or "baseline"),
                    date=key,
                    watermark=watermark,
                    computed_monotonic=self._monotonic(),
                )
                self._write_disk(entry)
                with self._lock:
                    self._entries[key] = entry
                    self._last_error.pop(key, None)
                    self._last_attempt.pop(key, None)
                    self._refresh_count += 1
                return payload
        except Exception:
            log.exception("forecast refresh failed for %s", day)
            with self._lock:
                self._last_error[key] = "refresh failed"
                self._last_attempt[key] = self._monotonic()
            return None
        finally:
            self._finish_compute(key, event)

    def _run_worker(self, day: date, now: datetime, event: threading.Event) -> None:
        try:
            self._compute(day, now, event)
        finally:
            with self._lock:
                self._threads.discard(threading.current_thread())

    def _spawn_refresh(self, day: date, now: datetime) -> None:
        key = day.isoformat()
        started, event = self._begin_compute(key)
        if not started or event is None:
            return
        thread = threading.Thread(
            target=self._run_worker,
            args=(day, now, event),
            daemon=True,
            name=f"forecast-{key}",
        )
        with self._lock:
            self._threads.add(thread)
        thread.start()

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """Wait for background refreshes to finish (used by tests/shutdown)."""
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            with self._lock:
                threads = [thread for thread in self._threads if thread.is_alive()]
                computing = bool(self._computing)
            if not threads and not computing:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            for thread in threads:
                thread.join(timeout=min(0.05, remaining))

    def refresh(self, day: date, now: datetime | None = None, *, wait: bool = True) -> dict[str, Any] | None:
        """Force a computation.

        If another thread/process is already computing this day, optionally
        wait for its result instead of starting a duplicate prediction.
        """
        now = now or self._wall_clock()
        key = day.isoformat()
        started, event = self._begin_compute(key)
        if not started:
            if event is not None and wait:
                event.wait(self.cold_wait)
            entry = self.peek(day)
            return entry.payload if entry is not None else None
        assert event is not None
        return self._compute(day, now, event)

    def invalidate(self, day: date | None = None) -> None:
        with self._lock:
            if day is None:
                self._entries.clear()
            else:
                self._entries.pop(day.isoformat(), None)
        if day is not None:
            with contextlib.suppress(OSError):
                self._path(day).unlink()

    # ------------------------------------------------------------------ health

    def health(self) -> dict[str, Any]:
        now = self._wall_clock()
        mono = self._monotonic()
        with self._lock:
            entries = {
                key: {
                    "model_version": entry.model_version,
                    "age_seconds": round(entry.age_seconds(now, mono), 3),
                    "computed_at": entry.computed_at.isoformat(timespec="seconds"),
                }
                for key, entry in self._entries.items()
            }
            requests = {
                key: round(mono - value, 3) for key, value in self._requests.items() if mono - value < 3600
            }
            return {
                "entries": len(self._entries),
                "by_date": entries,
                "computing": sorted(self._computing),
                "workers": len([thread for thread in self._threads if thread.is_alive()]),
                "request_age_seconds": requests,
                "refresh_count": self._refresh_count,
                "errors": dict(self._last_error),
                "cold_wait_seconds": self.cold_wait,
            }


class ForecastScheduler:
    """Small background loop that keeps today's forecast warm.

    The loop only does work when the cache says that the current entry is
    stale according to :func:`forecast_ttl`, so it follows the same idle/active
    policy as requests.
    """

    def __init__(
        self,
        cache: ForecastCache,
        settings: Settings,
        *,
        interval: float | None = None,
    ):
        self.cache = cache
        self.settings = settings
        self.interval = float(
            interval if interval is not None else getattr(settings, "forecast_scheduler_interval", 30.0)
        )
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_tick: str | None = None
        self._last_refresh: str | None = None

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def start(self) -> None:
        if self.running:
            return
        self._thread = threading.Thread(target=self._run, name="forecast-scheduler", daemon=True)
        self._thread.start()

    def stop(self, wait: bool = True) -> None:
        self._stop.set()
        if wait and self._thread is not None:
            self._thread.join(timeout=5.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception:
                log.exception("forecast scheduler tick failed")
            if self._stop.wait(self.interval):
                break

    def tick(self, now: datetime | None = None) -> bool:
        now = now or datetime.now(self.settings.tz)
        today = now.date()
        entry = self.cache.peek(today)
        if self.cache.is_fresh(entry, today, now):
            return False
        self._last_tick = now.isoformat(timespec="seconds")
        self.cache.refresh(today, now)
        self._last_refresh = now.isoformat(timespec="seconds")
        return True
