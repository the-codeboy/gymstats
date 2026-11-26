from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

from gymstats import db
from gymstats.config import Settings
from gymstats.web.cache import CacheEntry, ForecastCache, ForecastScheduler, forecast_ttl


class FakeForecastService:
    def __init__(self, *, version: str = "model-v1", delay: float = 0.0):
        self.model_version = version
        self.delay = delay
        self.calls = 0
        self.concurrent = 0
        self.max_concurrent = 0
        self.fail = False
        self._lock = threading.Lock()

    def predict_day(self, target_day, now=None):
        with self._lock:
            self.calls += 1
            self.concurrent += 1
            self.max_concurrent = max(self.max_concurrent, self.concurrent)
        try:
            if self.delay:
                time.sleep(self.delay)
            if self.fail:
                raise RuntimeError("prediction failed")
            moment = datetime.now().astimezone().replace(microsecond=0)
            return {
                "points": [[int(moment.timestamp() * 1000), 10.0, 20.0, 30.0]],
                "origin": moment.isoformat(timespec="minutes"),
                "target_date": target_day.isoformat(),
                "model_version": self.model_version,
                "kind": "model",
                "generated_at": moment.isoformat(timespec="seconds"),
                "feature_count": 0,
            }
        finally:
            with self._lock:
                self.concurrent -= 1


def make_settings(tmp_path: Path, **overrides) -> Settings:
    values = dict(
        home=tmp_path,
        db_path=tmp_path / "test.db",
        var_dir=tmp_path / "var",
        scheduler_enabled=False,
        weather_enabled=False,
        forecast_cold_wait_seconds=0.5,
        forecast_scheduler_interval=0.05,
    )
    values.update(overrides)
    settings = Settings(**values)
    settings.ensure_dirs()
    db.init_db(settings.db_path)
    return settings


def wait_until(predicate, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_forecast_ttl_policy_exact() -> None:
    daytime = datetime(2026, 11, 24, 12, 0)
    assert forecast_ttl(daytime, None, monotonic=1000.0) == 3600
    assert forecast_ttl(daytime, 900.0, monotonic=1000.0) == 300
    # The active window is inclusive at exactly five minutes.
    assert forecast_ttl(daytime, 700.0, monotonic=1000.0) == 300
    assert forecast_ttl(daytime, 699.0, monotonic=1000.0) == 3600
    # Night wins over a recent request.
    assert forecast_ttl(datetime(2026, 11, 24, 2, 0), 999.0, monotonic=1000.0) == 6 * 3600
    assert forecast_ttl(datetime(2026, 11, 24, 5, 59), None, monotonic=1000.0) == 6 * 3600
    assert forecast_ttl(datetime(2026, 11, 24, 6, 0), None, monotonic=1000.0) == 3600
    assert forecast_ttl(datetime(2026, 11, 24, 22, 59), None, monotonic=1000.0) == 3600
    assert forecast_ttl(datetime(2026, 11, 24, 23, 0), None, monotonic=1000.0) == 6 * 3600


def test_refresh_roundtrip_uses_disk_and_atomic_metadata(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    service = FakeForecastService()
    cache = ForecastCache(settings, service, cold_wait=0.2)
    now = datetime.now(settings.tz)
    payload = cache.refresh(now.date(), now)

    assert payload is not None
    assert payload["model_version"] == "model-v1"
    assert service.calls == 1
    path = settings.cache_dir / "forecast" / f"{now.date().isoformat()}.json"
    data = json.loads(path.read_text())
    assert data["model_version"] == "model-v1"
    assert data["payload"]["points"]
    assert not list(path.parent.glob("*.tmp"))

    # A fresh process can use the disk artifact without recomputing.
    second_service = FakeForecastService()
    second = ForecastCache(settings, second_service, cold_wait=0.2)
    assert second.get(now.date(), now)["points"]
    assert second_service.calls == 0


def test_stale_entry_is_served_immediately_and_revalidated(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    service = FakeForecastService()
    cache = ForecastCache(settings, service, cold_wait=0.2)
    now = datetime.now(settings.tz)
    stale_payload = cache.refresh(now.date(), now)
    assert stale_payload is not None

    service.delay = 0.4
    with cache._lock:
        entry = cache._entries[now.date().isoformat()]
        entry.computed_monotonic = cache._monotonic() - 30_000
        entry.computed_at = now - timedelta(hours=8)
    (settings.cache_dir / "forecast" / f"{now.date().isoformat()}.json").unlink()

    started = time.perf_counter()
    served = cache.get(now.date(), now)
    elapsed = time.perf_counter() - started
    assert served is stale_payload
    assert elapsed < 0.25
    assert wait_until(lambda: service.calls == 2)
    assert wait_until(lambda: cache._entries[now.date().isoformat()].computed_monotonic > entry.computed_monotonic)


def test_model_version_change_never_serves_old_artifact(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    service = FakeForecastService(version="v1")
    cache = ForecastCache(settings, service, cold_wait=0.3)
    now = datetime.now(settings.tz)
    assert cache.refresh(now.date(), now)["model_version"] == "v1"

    service.model_version = "v2"
    assert cache.get(now.date(), now)["model_version"] == "v2"
    assert service.calls == 2

    # Even a slow v2 computation must not fall back to the v1 artifact.
    service.model_version = "v3"
    service.delay = 0.5
    cache.cold_wait = 0.05
    started = time.perf_counter()
    assert cache.get(now.date(), now) is None
    assert time.perf_counter() - started < 0.3
    assert wait_until(lambda: service.calls == 3)
    assert wait_until(
        lambda: cache.peek(now.date()) is not None
        and cache.peek(now.date()).model_version == "v3"
    )
    assert cache.get(now.date(), now)["model_version"] == "v3"


def test_cold_start_is_bounded_but_eventually_warm(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    service = FakeForecastService(delay=0.4)
    cache = ForecastCache(settings, service, cold_wait=0.05)
    now = datetime.now(settings.tz)

    started = time.perf_counter()
    assert cache.get(now.date(), now) is None
    assert time.perf_counter() - started < 0.3
    assert wait_until(lambda: service.calls == 1)
    assert wait_until(lambda: cache.peek(now.date()) is not None)
    assert cache.get(now.date(), now)["model_version"] == "model-v1"


def test_disk_lock_prevents_duplicate_cross_process_computation(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    first = FakeForecastService()
    second = FakeForecastService()
    cache_one = ForecastCache(settings, first, cold_wait=0.05)
    cache_two = ForecastCache(settings, second, cold_wait=0.05)
    now = datetime.now(settings.tz)
    with cache_one._disk_lock(now.date()):
        assert cache_two.refresh(now.date(), now) is None
    assert second.calls == 0
    # Once the other process has written its artifact, the second cache picks
    # it up from disk instead of computing it again.
    cache_one.refresh(now.date(), now)
    assert second.calls == 0
    assert cache_two.get(now.date(), now)["model_version"] == "model-v1"
    assert second.calls == 0


def test_one_computation_at_a_time(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    service = FakeForecastService(delay=0.15)
    cache = ForecastCache(settings, service, cold_wait=1.0)
    now = datetime.now(settings.tz)

    def request(_):
        return cache.get(now.date(), now, wait=2.0)

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(request, range(8)))

    assert service.calls == 1
    assert service.max_concurrent == 1
    assert all(result and result["model_version"] == "model-v1" for result in results)


def test_watermark_rollback_invalidates_and_growth_does_not_storm(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    service = FakeForecastService()
    cache = ForecastCache(settings, service, cold_wait=0.2)
    now = datetime.now(settings.tz)
    cache.refresh(now.date(), now)
    entry = cache.peek(now.date())
    assert entry is not None

    entry.watermark = 100
    cache._watermark_cache = (cache._monotonic(), 0)
    assert not cache.is_fresh(entry, now.date(), now)

    entry.watermark = 1
    cache._watermark_cache = (cache._monotonic(), 2)
    assert cache.is_fresh(entry, now.date(), now)


def test_invalid_disk_entry_is_ignored(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    service = FakeForecastService()
    path = settings.cache_dir / "forecast" / f"{datetime.now(settings.tz).date().isoformat()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json", encoding="utf-8")
    cache = ForecastCache(settings, service, cold_wait=0.3)
    now = datetime.now(settings.tz)
    assert cache.get(now.date(), now)["model_version"] == "model-v1"
    assert service.calls == 1


def test_failed_refresh_is_rate_limited(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    service = FakeForecastService()
    service.fail = True
    cache = ForecastCache(settings, service, cold_wait=0.1, retry_cooldown=60)
    now = datetime.now(settings.tz)
    assert cache.get(now.date(), now) is None
    assert service.calls == 1
    assert cache.get(now.date(), now) is None
    assert service.calls == 1
    assert cache.health()["errors"]


def test_scheduler_respects_policy(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    service = FakeForecastService()
    clock = {"value": 10_000.0}
    base = datetime(2026, 11, 24, 12, 0, tzinfo=settings.tz)

    def wall_clock() -> datetime:
        return base + timedelta(seconds=clock["value"] - 10_000.0)

    cache = ForecastCache(
        settings,
        service,
        cold_wait=0.2,
        monotonic=lambda: clock["value"],
        wall_clock=wall_clock,
    )
    scheduler = ForecastScheduler(cache, settings, interval=0.05)
    now = base
    assert scheduler.tick(now) is True
    assert service.calls == 1
    assert scheduler.tick(now) is False
    assert service.calls == 1

    # Idle policy: an hour is the limit.
    clock["value"] += 3601
    assert scheduler.tick(wall_clock()) is True
    assert service.calls == 2

    # Active policy: a request in the last five minutes allows five-minute
    # refreshes, but not a refresh on every request.
    clock["value"] += 301
    cache.note_request(now.date())
    assert scheduler.tick(wall_clock()) is True
    assert service.calls == 3
    assert scheduler.tick(wall_clock()) is False
    assert service.calls == 3


def test_scheduler_start_stop(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    service = FakeForecastService()
    cache = ForecastCache(settings, service, cold_wait=0.2)
    scheduler = ForecastScheduler(cache, settings, interval=0.02)
    scheduler.start()
    try:
        assert wait_until(lambda: scheduler.running)
        assert wait_until(lambda: service.calls >= 1)
    finally:
        scheduler.stop()
    assert not scheduler.running


def test_future_disk_entry_is_stale_and_recomputed(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    service = FakeForecastService()
    cache = ForecastCache(settings, service, cold_wait=0.2)
    now = datetime.now(settings.tz)
    future = CacheEntry(
        payload={"points": [[0, 1.0, 2.0, 3.0]]},
        computed_at=now + timedelta(hours=2),
        model_version="model-v1",
        date=now.date().isoformat(),
    )
    assert not cache.is_fresh(future, now.date(), now)

    with cache._lock:
        cache._entries[now.date().isoformat()] = future
    assert cache.get(now.date(), now) is not None
    assert wait_until(lambda: service.calls == 1)
    assert wait_until(
        lambda: cache.peek(now.date()) is not None
        and cache.peek(now.date()).computed_at <= now
    )


def test_cache_entry_age_handles_naive_timestamps() -> None:
    entry = CacheEntry(
        payload={},
        computed_at=datetime(2026, 11, 24, 12, 0),
        model_version="v",
        date="2026-11-24",
    )
    assert entry.age_seconds(datetime(2026, 11, 24, 12, 1), 1.0) == 60
