from __future__ import annotations

import gzip
import json
import os
import re
import time as time_module
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from gymstats import calendar as rwth_calendar
from gymstats import data as gym_data
from gymstats import db
from gymstats.config import Settings
from gymstats.web.app import _dumps, create_app
from gymstats.web.day import DayService, _blend_forecast, _chart_scale


def make_settings(tmp_path: Path, **overrides) -> Settings:
    values = dict(
        home=tmp_path,
        db_path=tmp_path / "test.db",
        var_dir=tmp_path / "var",
        scheduler_enabled=False,
        weather_enabled=False,
        forecast_days_ahead=6,
        max_capacity=200,
        forecast_cold_wait_seconds=0.5,
    )
    values.update(overrides)
    settings = Settings(**values)
    settings.ensure_dirs()
    db.init_db(settings.db_path)
    return settings


def seed_database(
    settings: Settings, *, days: int = 35, through: int = 0, recent_reading: bool = True
) -> datetime:
    now = datetime.now(settings.tz)
    today = now.date()
    rows: list[tuple[datetime, int]] = []
    for offset in range(days, -1, -1):
        day = today - timedelta(days=offset)
        if (today - day).days < through:
            continue
        for hour in range(6, 22):
            for minute in (0, 30):
                moment = datetime(day.year, day.month, day.day, hour, minute)
                if day == today and moment > now.replace(tzinfo=None):
                    continue
                value = 18 + (hour - 6) * 5 + day.weekday() * 2
                rows.append((moment, value))
    if recent_reading:
        # Make the synthetic "latest" reading deterministic even when the
        # clock is at a seeded half-hour slot (e.g. 11:00).
        recent = now.replace(tzinfo=None).replace(second=0, microsecond=0)
        bin_start = recent.replace(minute=recent.minute - (recent.minute % 5))
        rows = [row for row in rows if row[0] < bin_start]
        rows.append((recent, 77))
    db.insert_observations(settings.db_path, rows)
    return now


@pytest.fixture(scope="module")
def web(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("web")
    settings = make_settings(tmp_path)
    now = seed_database(settings)
    app = create_app(settings, start_scheduler=False)
    client = app.test_client()
    yield settings, app, client, now
    app.extensions["gymstats"]["cache"].wait_idle(10.0)


def test_chart_scale_uses_fixed_steps_and_caps_outliers() -> None:
    assert _chart_scale([], {}) == 100
    assert _chart_scale([80, 90], {date(2026, 11, 23): 90}) == 100
    assert _chart_scale([120, 160], {date(2026, 11, 23): 120, date(2026, 11, 24): 160}) == 200
    values = [100.0] * 40 + [200.0]
    peaks = {
        date(2026, 11, 23): 100.0,
        date(2026, 11, 24): 100.0,
        date(2026, 11, 25): 200.0,
    }
    assert _chart_scale(values, peaks) == 100


def test_forecast_blend_connects_to_latest_observation() -> None:
    from zoneinfo import ZoneInfo

    tz = ZoneInfo("Europe/Berlin")
    anchor = datetime(2026, 11, 29, 12, 0, tzinfo=tz)

    def point(minutes: int, p10: float, p50: float, p90: float) -> list[float]:
        return [
            gym_data.epoch_ms(anchor + timedelta(minutes=minutes), tz),
            p10,
            p50,
            p90,
        ]

    forecast = [point(5, 90, 100, 110), point(10, 95, 110, 120), point(20, 100, 130, 140)]
    blended = _blend_forecast(forecast, anchor, 80.0)
    assert blended is not None
    assert blended[0] == [gym_data.epoch_ms(anchor, tz), 80.0, 80.0, 80.0]
    assert blended[1][2] == pytest.approx(86.666, abs=0.01)
    assert blended[2][2] == pytest.approx(103.333, abs=0.01)
    assert blended[3][2] == pytest.approx(130.0, abs=0.01)
    assert blended[3][1] == pytest.approx(100.0, abs=0.01)


def test_chart_scale_never_clips_the_selected_peak() -> None:
    values = [100.0] * 40 + [200.0]
    peaks = {
        date(2026, 11, 23): 100.0,
        date(2026, 11, 24): 100.0,
        date(2026, 11, 25): 197.0,
    }
    assert _chart_scale(values, peaks) == 100
    assert _chart_scale(values, peaks, 197) == 200
    assert _chart_scale([], {date(2026, 11, 25): 197.0}, floor=197) == 200


def test_best_window_periods_split_at_16(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    service = DayService(settings, None, None)  # type: ignore[arg-type]
    day = date(2026, 7, 1)
    now = datetime(2026, 7, 1, 12, 0, tzinfo=settings.tz)
    forecast = [
        [
            gym_data.epoch_ms(
                datetime(day.year, day.month, day.day, 16, minute), settings.tz
            ),
            0.0,
            10.0,
            10.0,
        ]
        for minute in range(0, 35, 5)
    ]
    windows = service._best_windows(pd.Series(dtype="float64"), forecast, now, False, day)
    assert "noon" not in windows
    assert windows["evening"]["from"] == "16:00"


def test_best_window_cutoff_does_not_depend_on_process_timezone(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    service = DayService(settings, None, None)  # type: ignore[arg-type]
    day = date(2026, 7, 1)
    now = datetime(2026, 7, 1, 12, 0, tzinfo=settings.tz)
    forecast = [
        [
            gym_data.epoch_ms(
                datetime(day.year, day.month, day.day, 12 + minute // 60, minute % 60),
                settings.tz,
            ),
            0.0,
            10.0 if minute < 60 else 100.0,
            10.0 if minute < 60 else 100.0,
        ]
        for minute in range(0, 240, 5)
    ]

    def run(tz_name: str) -> dict:
        previous = os.environ.get("TZ")
        os.environ["TZ"] = tz_name
        time_module.tzset()
        try:
            return service._best_windows(
                pd.Series(dtype="float64"), forecast, now, True, day
            )
        finally:
            if previous is None:
                os.environ.pop("TZ", None)
            else:
                os.environ["TZ"] = previous
            time_module.tzset()

    berlin = run("Europe/Berlin")
    utc = run("UTC")
    assert berlin == utc
    assert "noon" in berlin


def test_history_is_limited_to_30_calendar_days(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    now = seed_database(settings, days=40)
    app = create_app(settings, start_scheduler=False)
    client = app.test_client()
    try:
        today = now.date()
        floor = today - timedelta(days=30)
        response = client.get(f"/api/day?date={floor.isoformat()}")
        assert response.status_code == 200
        payload = response.get_json()
        assert payload["range"]["first"] == floor.isoformat()
        assert payload["week"]["prev"] == floor.isoformat()
        assert payload["week"]["can_prev"] is False
        for item in payload["week"]["days"]:
            if date.fromisoformat(item["date"]) < floor:
                assert item["enabled"] is False

        older = today - timedelta(days=31)
        assert client.get(f"/api/day?date={older.isoformat()}").status_code == 404
        assert client.get(f"/?date={older.isoformat()}").status_code == 404
    finally:
        app.extensions["gymstats"]["cache"].wait_idle(10.0)


def test_closed_day_payload_flags_the_closure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = make_settings(tmp_path)
    now = seed_database(settings, days=2)
    today = now.date()
    monkeypatch.setattr(rwth_calendar, "GYM_CLOSURES", frozenset({today}))
    app = create_app(settings, start_scheduler=False)
    client = app.test_client()
    try:
        payload = client.get("/api/day").get_json()
        assert payload["is_closed"] is True
        assert payload["best_windows"] == {}
    finally:
        app.extensions["gymstats"]["cache"].wait_idle(10.0)


def test_current_freshness_uses_the_last_successful_scrape(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    now = seed_database(settings, days=3)
    stale_at = (now - timedelta(minutes=11)).replace(tzinfo=None, microsecond=0)
    db.set_meta(settings.db_path, "last_scraped", stale_at.isoformat(timespec="seconds"))
    db.set_meta(settings.db_path, "last_scrape_error", "")
    app = create_app(settings, start_scheduler=False)
    client = app.test_client()
    try:
        payload = client.get("/api/day").get_json()
        assert payload["current"]["checked_at"] == stale_at.strftime("%H:%M")
        assert payload["current"]["stale"] is True
        assert payload["last_scraped"] == stale_at.isoformat(timespec="seconds")
        assert payload["scrape_error"] is False
        assert payload["is_closed"] is False

        fresh_at = (now - timedelta(minutes=5)).replace(tzinfo=None, microsecond=0)
        db.set_meta(settings.db_path, "last_scraped", fresh_at.isoformat(timespec="seconds"))
        payload = client.get("/api/day").get_json()
        assert payload["current"]["checked_at"] == fresh_at.strftime("%H:%M")
        assert payload["current"]["stale"] is False

        db.set_meta(settings.db_path, "last_scrape_error", "RuntimeError: boom")
        payload = client.get("/api/day").get_json()
        assert payload["current"]["stale"] is True
        assert payload["scrape_error"] is True
    finally:
        app.extensions["gymstats"]["cache"].wait_idle(10.0)


def test_health_degrades_when_scraping_is_stale_during_opening_hours(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = make_settings(tmp_path)
    seed_database(settings, days=2)
    now = datetime.now(settings.tz)
    stale_at = (now - timedelta(minutes=11)).replace(tzinfo=None, microsecond=0)
    db.set_meta(settings.db_path, "last_scraped", stale_at.isoformat(timespec="seconds"))
    db.set_meta(settings.db_path, "last_scrape_error", "")
    monkeypatch.setattr(rwth_calendar, "GYM_CLOSURES", frozenset())
    monkeypatch.setattr(rwth_calendar, "opening_hours_for", lambda _day: (0.0, 24.0))
    app = create_app(settings, start_scheduler=False)
    client = app.test_client()
    try:
        response = client.get("/api/health")
        assert response.status_code == 200
        payload = response.get_json()
        assert payload["status"] == "degraded"
        assert payload["stale"] is True
        assert payload["last_scraped"] == stale_at.isoformat(timespec="seconds")
        assert set(payload) == {"status", "time", "stale", "last_scraped"}

        fresh_at = datetime.now(settings.tz).replace(tzinfo=None, microsecond=0)
        db.set_meta(settings.db_path, "last_scraped", fresh_at.isoformat(timespec="seconds"))
        assert client.get("/api/health").get_json()["status"] == "ok"
    finally:
        app.extensions["gymstats"]["cache"].wait_idle(10.0)


def test_api_today_payload_contract(web) -> None:
    settings, _, client, now = web
    response = client.get("/api/day")
    assert response.status_code == 200
    payload = response.get_json()
    for key in (
        "date",
        "weekday",
        "weekday_short",
        "is_today",
        "is_future",
        "is_closed",
        "window",
        "chart",
        "now",
        "actual",
        "forecast",
        "forecast_meta",
        "current",
        "stats",
        "best_windows",
        "week",
        "strip",
        "range",
        "updated_at",
        "latest_value",
        "last_scraped",
        "scrape_error",
        "source",
    ):
        assert key in payload
    assert payload["date"] == now.date().isoformat()
    assert payload["is_today"] is True
    assert payload["is_future"] is False
    assert payload["is_closed"] is False
    assert payload["scrape_error"] is False
    assert payload["current"] is not None
    assert payload["current"]["people"] == 77.0
    assert "checked_at" in payload["current"]
    assert "stale" in payload["current"]
    assert payload["current"]["verdict"] in {"closed", "quieter", "typical", "busier"}
    assert payload["stats"]["observed"] > 0
    start = datetime.fromtimestamp(payload["window"]["start"] / 1000, settings.tz)
    end = datetime.fromtimestamp(payload["window"]["end"] / 1000, settings.tz)
    assert start.hour == 6 and start.minute == 0
    assert end.date() == start.date() + timedelta(days=1)
    assert end.hour == 0 and end.minute == 0
    chart_start = datetime.fromtimestamp(payload["chart"]["start"] / 1000, settings.tz)
    chart_end = datetime.fromtimestamp(payload["chart"]["end"] / 1000, settings.tz)
    assert chart_start.hour == 7
    assert chart_end.hour == 23
    open_hour = datetime.fromtimestamp(payload["chart"]["open"] / 1000, settings.tz)
    close_hour = datetime.fromtimestamp(payload["chart"]["close"] / 1000, settings.tz)
    assert open_hour.hour == (7 if now.date().weekday() < 5 else 10)
    assert close_hour.hour == (23 if now.date().weekday() < 5 else 22)
    assert abs(payload["now"] / 1000 - datetime.now(settings.tz).timestamp()) < 10
    assert payload["week"]["days"][0]["selected"] in {False, True}
    assert len(payload["week"]["days"]) == 7
    assert payload["week"]["scale"] in {100, 150, 200, 300}
    assert payload["week"]["start"] <= payload["date"] <= payload["week"]["end"]
    assert len(payload["strip"]) >= 7
    assert sum(1 for item in payload["strip"] if item["selected"]) == 1
    assert payload["strip"][0]["date"] >= payload["range"]["first"]
    assert payload["range"]["forecast_through"] == (now.date() + timedelta(days=6)).isoformat()


def test_llms_txt_summarises_today(web) -> None:
    settings, _, client, now = web
    response = client.get("/llms.txt")
    assert response.status_code == 200
    assert response.mimetype == "text/plain"
    text = response.get_data(as_text=True)
    assert text.startswith("# Gymstats")
    assert "Current visitors: 77" in text
    assert "Best time to go:" in text
    assert "https://the-codeboy.com/" in text
    assert f"{settings.site_url}/" in text
    assert "English and German" in text
    assert f"Today: {now.date().strftime('%A')}" in text


def test_past_day_payload(web) -> None:
    settings, _, client, now = web
    past = (now.date() - timedelta(days=20)).isoformat()
    response = client.get(f"/api/day?date={past}")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["is_today"] is False
    assert payload["is_future"] is False
    assert payload["current"] is None
    assert payload["forecast"] == []
    assert payload["best_windows"] == {}
    assert payload["stats"]["observed"] > 0
    assert payload["week"]["days"][0]["enabled"] is True


def test_future_day_payload_and_week_navigation(web) -> None:
    _, _, client, now = web
    future_date = now.date() + timedelta(days=2)
    response = client.get(f"/api/day?date={future_date.isoformat()}")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["is_future"] is True
    assert payload["is_today"] is False
    assert payload["current"] is None
    selected = [day for day in payload["week"]["days"] if day["selected"]]
    assert len(selected) == 1
    assert selected[0]["date"] == future_date.isoformat()
    assert selected[0]["enabled"] is True
    assert selected[0]["has_data"] is False
    assert payload["forecast_meta"] is None or payload["forecast_meta"]["kind"] == "baseline"
    assert payload["stats"]["observed"] == 0


def test_future_days_enabled_through_forecast_horizon(web) -> None:
    _, app, client, now = web
    extensions = app.extensions["gymstats"]
    settings = extensions["settings"]
    horizon_date = now.date() + timedelta(days=settings.forecast_days_ahead)
    payload = client.get(f"/api/day?date={horizon_date.isoformat()}").get_json()
    week = payload["week"]
    assert any(day["date"] == horizon_date.isoformat() and day["enabled"] for day in week["days"])
    beyond = now.date() + timedelta(days=settings.forecast_days_ahead + 1)
    assert client.get(f"/api/day?date={beyond.isoformat()}").status_code == 404


def test_stale_database_still_offers_forecast_horizon(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    seed_database(
        settings, days=10, through=2, recent_reading=False
    )  # newest observation is two days old
    app = create_app(settings, start_scheduler=False)
    client = app.test_client()
    try:
        target = datetime.now(settings.tz).date() + timedelta(days=2)
        response = client.get(f"/api/day?date={target.isoformat()}")
        assert response.status_code == 200
        payload = response.get_json()
        assert payload["range"]["forecast_through"] == (
            datetime.now(settings.tz).date() + timedelta(days=6)
        ).isoformat()
        assert any(
            day["date"] == target.isoformat() and day["enabled"]
            for day in payload["week"]["days"]
        )
    finally:
        app.extensions["gymstats"]["cache"].wait_idle(10.0)


def test_api_etag_returns_304(web) -> None:
    _, _, client, _ = web
    first = client.get("/api/day")
    assert first.status_code == 200
    etag = first.headers["ETag"]
    assert etag
    assert first.headers["Cache-Control"].startswith("public, max-age=30")
    second = client.get("/api/day")
    assert second.headers["ETag"] == etag
    third = client.get("/api/day", headers={"If-None-Match": etag})
    assert third.status_code == 304
    assert third.data == b""
    assert third.headers["Cache-Control"].startswith("public, max-age=30")


def test_api_etag_works_with_compressed_variant(web) -> None:
    _, _, client, _ = web
    first = client.get("/api/day", headers={"Accept-Encoding": "gzip"})
    assert first.status_code == 200
    etag = first.headers["ETag"]
    assert ":gzip" in etag
    second = client.get(
        "/api/day", headers={"Accept-Encoding": "gzip", "If-None-Match": etag}
    )
    assert second.status_code == 304


def test_html_etag_and_cache_control(web) -> None:
    _, _, client, _ = web
    first = client.get("/")
    assert first.status_code == 200
    etag = first.headers["ETag"]
    assert first.headers["Content-Language"] == "de"
    assert first.headers["Cache-Control"].startswith("public, max-age=30")
    assert "Cookie" in first.headers["Vary"]

    client.set_cookie("gymstats-lang", "en")
    english = client.get("/")
    assert english.headers["Content-Language"] == "en"
    assert english.headers["ETag"] != etag
    assert '<html lang="en">' in english.get_data(as_text=True)
    client.delete_cookie("gymstats-lang")

    second = client.get("/", headers={"If-None-Match": etag})
    assert second.status_code == 304

    past = (datetime.now().date() - timedelta(days=5)).isoformat()
    past_response = client.get(f"/?date={past}")
    assert past_response.status_code == 200
    assert "max-age=3600" in past_response.headers["Cache-Control"]


def test_language_switch_sets_a_cookie(web) -> None:
    _, _, client, _ = web
    english = client.get("/language/en")
    assert english.status_code == 303
    assert english.headers["Location"].endswith("/")
    assert "gymstats-lang=en" in english.headers["Set-Cookie"]
    assert english.headers["Cache-Control"] == "no-store"

    page = client.get("/")
    assert page.headers["Content-Language"] == "en"

    german = client.get("/language/de?date=2026-11-24")
    assert german.status_code == 303
    assert german.headers["Location"].endswith("/?date=2026-11-24")
    assert "gymstats-lang=de" in german.headers["Set-Cookie"]


def test_gzip_and_security_headers(web) -> None:
    _, _, client, _ = web
    response = client.get("/", headers={"Accept-Encoding": "gzip"})
    assert response.status_code == 200
    assert response.headers.get("Content-Encoding") == "gzip"
    assert len(response.data) < 25_000
    assert b"<!doctype html>" in gzip.decompress(response.data).lower()
    assert "Accept-Encoding" in response.headers["Vary"]

    for header in (
        "X-Content-Type-Options",
        "X-Frame-Options",
        "Referrer-Policy",
        "Permissions-Policy",
        "Content-Security-Policy",
        "Cross-Origin-Opener-Policy",
        "Cross-Origin-Resource-Policy",
    ):
        assert header in response.headers

    api = client.get("/api/day", headers={"Accept-Encoding": "gzip"})
    assert api.headers.get("Content-Encoding") == "gzip"
    assert api.headers["Content-Type"].startswith("application/json")


def test_static_assets_are_immutable(web) -> None:
    _, _, client, _ = web
    response = client.get("/static/style.css")
    assert response.status_code == 200
    assert "immutable" in response.headers["Cache-Control"]
    assert "max-age=31536000" in response.headers["Cache-Control"]


def test_missing_static_asset_is_not_cached(web) -> None:
    _, _, client, _ = web
    response = client.get("/static/nope.js")
    assert response.status_code == 404
    assert response.headers["Cache-Control"] == "no-store"
    assert "immutable" not in response.headers["Cache-Control"]


def test_health_endpoint(web, monkeypatch: pytest.MonkeyPatch) -> None:
    settings, _, client, _ = web
    # Keep this test independent of the wall clock: a scrape error must
    # degrade health even while the gym is closed for the night.
    monkeypatch.setattr(rwth_calendar, "GYM_CLOSURES", frozenset())
    monkeypatch.setattr(rwth_calendar, "opening_hours_for", lambda _day: (0.0, 0.0))
    now = datetime.now(settings.tz).replace(tzinfo=None, microsecond=0)
    db.set_meta(settings.db_path, "last_scraped", now.isoformat(timespec="seconds"))
    db.set_meta(settings.db_path, "last_scrape_error", "")
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.get_json()
    assert set(payload) == {"status", "time", "stale", "last_scraped"}
    assert payload["status"] == "ok"
    assert payload["stale"] is False
    assert payload["last_scraped"] == now.isoformat(timespec="seconds")
    assert response.headers["Cache-Control"] == "no-store"

    db.set_meta(settings.db_path, "last_scrape_error", "RuntimeError: /srv/secret.db")
    degraded = client.get("/api/health")
    assert degraded.status_code == 200
    assert degraded.get_json()["status"] == "degraded"
    body = degraded.get_data(as_text=True)
    assert "secret" not in body
    assert "last_scrape_error" not in body
    db.set_meta(settings.db_path, "last_scrape_error", "")


def test_errors(web) -> None:
    _, _, client, _ = web
    bad = client.get("/api/day?date=not-a-date")
    assert bad.status_code == 400
    assert "error" in bad.get_json()

    missing = client.get("/api/day?date=1990-01-01")
    assert missing.status_code == 404
    assert "error" in missing.get_json()

    html_bad = client.get("/?date=not-a-date")
    assert html_bad.status_code == 400
    assert html_bad.headers["Cache-Control"] == "no-store"

    html_missing = client.get("/nope")
    assert html_missing.status_code == 404
    assert html_missing.headers["Cache-Control"] == "no-store"
    assert html_missing.headers["X-Frame-Options"] == "DENY"


def test_sitemap_robots_manifest(web) -> None:
    _, _, client, _ = web
    sitemap = client.get("/sitemap.xml")
    assert sitemap.status_code == 200
    assert sitemap.mimetype == "application/xml"
    assert b"<urlset" in sitemap.data
    assert client.get("/robots.txt").status_code == 200
    manifest = client.get("/manifest.webmanifest")
    assert manifest.status_code == 200
    assert manifest.get_json()["name"].startswith("Gymstats")


def _directives(header: str) -> dict[str, str]:
    directives = {}
    for part in header.split(";"):
        name, _, value = part.strip().partition(" ")
        directives[name] = value
    return directives


def test_security_policy_directives(web) -> None:
    _, _, client, _ = web
    response = client.get("/")
    directives = _directives(response.headers["Content-Security-Policy"])
    assert directives["default-src"] == "'self'"
    assert directives["script-src"] == "'self' https://umami.jerks.the-codeboy.com"
    assert directives["connect-src"] == "'self' https://umami.jerks.the-codeboy.com"
    assert directives["base-uri"] == "'none'"
    assert directives["object-src"] == "'none'"
    assert directives["frame-src"] == "'none'"
    assert directives["worker-src"] == "'none'"
    assert directives["media-src"] == "'none'"
    assert directives["frame-ancestors"] == "'none'"
    assert "upgrade-insecure-requests" in directives

    permissions = dict(
        part.strip().split("=", 1)
        for part in response.headers["Permissions-Policy"].split(",")
    )
    assert permissions == {
        "camera": "()",
        "microphone": "()",
        "geolocation": "()",
        "payment": "()",
        "usb": "()",
        "serial": "()",
        "hid": "()",
        "interest-cohort": "()",
        "browsing-topics": "()",
    }


def test_upgrade_insecure_requests_requires_https(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, site_url="http://localhost:8081")
    app = create_app(settings, start_scheduler=False)
    response = app.test_client().get("/static/style.css")
    directives = _directives(response.headers["Content-Security-Policy"])
    assert "upgrade-insecure-requests" not in directives
    assert "Strict-Transport-Security" not in response.headers


def test_forged_host_is_rejected_before_redirecting(web) -> None:
    _, app, client, _ = web
    assert set(app.config["TRUSTED_HOSTS"]) == {
        "gymstats.the-codeboy.com",
        "localhost",
        "127.0.0.1",
        "[::1]",
    }
    response = client.get("/en", headers={"Host": "evil.example"})
    assert response.status_code == 400
    assert "evil.example" not in response.headers.get("Location", "")
    assert "evil.example" not in response.get_data(as_text=True)


def test_legacy_language_urls_redirect_to_the_root(web) -> None:
    _, _, client, _ = web
    response = client.get("/en")
    assert response.status_code == 301
    assert response.headers["Location"].endswith("/")
    assert "gymstats-lang=en" in response.headers["Set-Cookie"]
    assert response.headers["Cache-Control"] == "no-store"

    permanent = client.get("/de/?date=2026-11-24")
    assert permanent.status_code == 301
    assert permanent.headers["Location"].endswith("/?date=2026-11-24")
    assert "gymstats-lang=de" in permanent.headers["Set-Cookie"]
    assert permanent.headers["Cache-Control"] == "no-store"


@pytest.mark.parametrize(
    "path",
    [
        "/en//evil.com",
        "/en/%2f%2fevil.com",
        "/en/%2F%2Fevil.com",
        "/en/\\evil.com",
        "/en/%5cevil.com",
    ],
)
def test_error_page_language_link_stays_local(web, path: str) -> None:
    _, _, client, _ = web
    response = client.get(path, follow_redirects=True)
    assert response.status_code == 404
    html = response.get_data(as_text=True)
    assert "evil.com" not in html
    hrefs = re.findall(r'href="([^"]*)"', html)
    assert hrefs
    assert all(not href.startswith("//") for href in hrefs)


def test_umami_tracker_is_loaded_on_the_home_page(web) -> None:
    _, _, client, _ = web
    response = client.get("/")
    html = response.get_data(as_text=True)
    assert 'src="https://umami.jerks.the-codeboy.com/script.js"' in html
    assert 'data-website-id="5104dcd8-5999-4303-b54e-67ce63e9267a"' in html
    assert 'data-domains="gymstats.the-codeboy.com"' in html
    assert "script-src 'self' https://umami.jerks.the-codeboy.com" in response.headers[
        "Content-Security-Policy"
    ]


def test_initial_data_cannot_break_out_of_its_script_tag(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    seed_database(settings, days=2)
    db.set_meta(
        settings.db_path,
        "last_scrape_error",
        "</script><script>alert(1)</script>",
    )
    app = create_app(settings, start_scheduler=False)
    client = app.test_client()
    try:
        response = client.get("/")
        assert response.status_code == 200
        html = response.get_data(as_text=True)
        assert "</script><script>alert(1)</script>" not in html
        match = re.search(
            r'<script id="initial-data" type="application/json">(.*?)</script>',
            html,
            re.DOTALL,
        )
        assert match is not None
        data = json.loads(match.group(1))
        assert data["scrape_error"] is True
        assert client.get("/api/day").get_json()["scrape_error"] is True
    finally:
        app.extensions["gymstats"]["cache"].wait_idle(10.0)


def test_dumps_escapes_script_and_line_separators() -> None:
    value = "</script><script>alert(1)</script>&\u2028\u2029"
    raw = _dumps({"value": value})
    assert "<" not in raw
    assert ">" not in raw
    assert "&" not in raw
    assert "\u2028" not in raw
    assert "\u2029" not in raw
    assert "\\u003c/script\\u003e" in raw
    assert json.loads(raw) == {"value": value}
