"""Flask application factory and HTTP routes."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
from datetime import date, datetime
from typing import Any

from flask import (
    Flask,
    Response,
    abort,
    make_response,
    redirect,
    render_template,
    request,
    url_for,
)
from flask_compress import Compress

from .. import calendar as rwth_calendar
from .. import db
from ..config import Settings, get_settings
from ..forecast.service import ForecastService
from . import seo
from .cache import ForecastCache, ForecastScheduler
from .day import DayService, scrape_status

log = logging.getLogger(__name__)
ASSET_VERSION = os.getenv("GYMSTATS_ASSET_VERSION", "20261125ag")


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def _dumps(value: Any) -> str:
    return json.dumps(_json_safe(value), ensure_ascii=False, separators=(",", ":"), default=str)


def _etag(*parts: Any) -> str:
    digest = hashlib.sha256("\x1f".join(str(part) for part in parts).encode("utf-8")).hexdigest()
    return digest[:32]


def _payload_etag(kind: str, payload: dict[str, Any], *extra: Any) -> str:
    """A stable validator for a payload.

    ``now`` changes on every request and must not bust the cache; the cached
    response may legitimately show a timestamp a few seconds old.  Everything
    that changes the actual content (observations, forecast, stats, week) is
    part of the hash.
    """
    stable = {key: value for key, value in payload.items() if key != "now"}
    return _etag(kind, *extra, _dumps(stable))


def _etag_matches(etag: str) -> bool:
    """Match a raw ETag against ``If-None-Match``.

    ``flask-compress`` appends an algorithm suffix to strong validators
    (``"abc:br"``).  A browser therefore sends the suffixed value back even
    though the application generated ``abc``.
    """
    header = request.if_none_match
    if not header:
        return False
    try:
        candidates = list(header)
    except TypeError:  # pragma: no cover - very old Werkzeug fallback
        candidates = [str(header)]
    for raw in candidates:
        token = str(raw).strip()
        if token == "*":
            return True
        if token.upper().startswith("W/"):
            token = token[2:].strip()
        token = token.strip('"')
        if token == etag or token.split(":", 1)[0] == etag:
            return True
    return False


def _cache_control(payload: dict[str, Any]) -> str:
    if payload.get("is_today"):
        return "public, max-age=30, stale-while-revalidate=30"
    if payload.get("is_future"):
        # Forecasts are useful for longer than a live reading, but should not
        # mask a retrained model for a whole hour.
        return "public, max-age=300, stale-while-revalidate=60"
    return "public, max-age=3600, stale-while-revalidate=300"


def _parse_date(raw: str | None, settings: Settings) -> date:
    if not raw:
        return datetime.now(settings.tz).date()
    try:
        return date.fromisoformat(raw)
    except ValueError:
        abort(400, description="date must be YYYY-MM-DD")


def _not_modified(etag: str, *, cache_control: str, language: str | None = None) -> Response:
    response = make_response("", 304)
    response.set_etag(etag)
    response.headers["Cache-Control"] = cache_control
    if language:
        response.headers["Content-Language"] = language
    return response


def create_app(
    settings: Settings | None = None,
    *,
    start_scheduler: bool | None = None,
    forecast_service: ForecastService | None = None,
) -> Flask:
    settings = settings or get_settings()
    settings.ensure_dirs()
    db.init_db(settings.db_path)
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config.update(
        SEND_FILE_MAX_AGE_DEFAULT=31536000,
        COMPRESS_ALGORITHM=["br", "gzip"],
        COMPRESS_MIN_SIZE=500,
        COMPRESS_MIMETYPES=[
            "text/html",
            "text/css",
            "text/plain",
            "text/xml",
            "application/xml",
            "application/javascript",
            "application/json",
            "application/manifest+json",
            "image/svg+xml",
        ],
    )
    Compress(app)
    service = forecast_service or ForecastService(settings)
    cache = ForecastCache(settings, service)
    day_service = DayService(settings, service, cache)
    scheduler = ForecastScheduler(
        cache, settings, interval=settings.forecast_scheduler_interval
    )
    app.extensions["gymstats"] = {
        "settings": settings,
        "service": service,
        "cache": cache,
        "day_service": day_service,
        "scheduler": scheduler,
    }

    def render_day(lang: str):
        day = _parse_date(request.args.get("date"), settings)
        payload = day_service.get(day)
        if payload is None:
            abort(404, description="no data for this date")
        cache_control = _cache_control(payload)
        language = "de" if lang == "de" else "en"
        etag = _payload_etag("html", payload, lang, ASSET_VERSION)
        if _etag_matches(etag):
            return _not_modified(etag, cache_control=cache_control, language=language)
        copy = seo.copy_for(lang, payload)
        structured = seo.json_ld(lang, payload, settings.site_url, copy=copy)
        canonical = f"{settings.site_url}/" if lang == "de" else f"{settings.site_url}/en/"
        initial_json = _dumps(payload)
        html = render_template(
            "index.html",
            lang=lang,
            copy=copy,
            faq=copy["faq"],
            structured=structured,
            payload=payload,
            canonical=canonical,
            site_url=settings.site_url,
            site_name=seo.SITE_NAME,
            og_image=f"{settings.site_url}/static/og.png?v={ASSET_VERSION}",
            initial_json=initial_json,
            asset_version=ASSET_VERSION,
            source_url=seo.SOURCE_URL,
            gym_url=seo.GYM_URL,
            creator_url=seo.CREATOR_URL,
            current_year=datetime.now(settings.tz).year,
        )
        response = make_response(html)
        response.set_etag(etag)
        response.headers["Cache-Control"] = cache_control
        response.headers["Content-Language"] = language
        return response

    @app.get("/")
    def home():
        return render_day("de")

    @app.get("/en/")
    def home_en():
        return render_day("en")

    @app.get("/de/")
    def home_de():
        return redirect(url_for("home"), code=301)

    @app.get("/api/day")
    def api_day():
        day = _parse_date(request.args.get("date"), settings)
        payload = day_service.get(day)
        if payload is None:
            return {"error": "no data for this date"}, 404
        cache_control = _cache_control(payload)
        etag = _payload_etag("api", payload)
        if _etag_matches(etag):
            return _not_modified(etag, cache_control=cache_control)
        body = _dumps(payload)
        response = make_response(body)
        response.mimetype = "application/json"
        response.set_etag(etag)
        response.headers["Cache-Control"] = cache_control
        return response

    @app.get("/api/health")
    def api_health():
        now = datetime.now(settings.tz)
        try:
            watermark = db.watermark(settings.db_path, include_count=True)
        except Exception:
            log.exception("health check: database unavailable")
            return {"status": "error", "database": "unavailable"}, 500
        last_scraped, scrape_error, stale = scrape_status(settings, now)
        open_hour, close_hour = rwth_calendar.opening_hours_for(now.date())
        hour = now.hour + now.minute / 60
        is_open = (
            now.date() not in rwth_calendar.GYM_CLOSURES
            and open_hour <= hour < close_hour
        )
        return {
            "status": "degraded" if stale and is_open else "ok",
            "time": now.isoformat(timespec="seconds"),
            "database": watermark,
            "model_version": service.model_version,
            "forecast_cache": cache.health(),
            "scheduler": "running" if scheduler.running else "off",
            "last_scraped": last_scraped.isoformat(timespec="seconds") if last_scraped else None,
            "last_scrape_error": scrape_error,
            "stale": stale,
            "weather": {
                "observed_synced": db.get_meta(settings.db_path, "weather_observed_synced"),
                "forecast_synced": db.get_meta(settings.db_path, "weather_forecast_synced"),
            },
        }

    @app.get("/sitemap.xml")
    def sitemap():
        first, last = db.observation_range(settings.db_path)
        lastmod = (last.date() if last else datetime.now(settings.tz).date()).isoformat()
        response = make_response(seo.sitemap(settings, lastmod))
        response.mimetype = "application/xml"
        response.headers["Cache-Control"] = "public, max-age=3600"
        return response

    @app.get("/robots.txt")
    def robots():
        response = make_response(seo.robots(settings))
        response.mimetype = "text/plain"
        response.headers["Cache-Control"] = "public, max-age=3600"
        return response

    @app.get("/llms.txt")
    def llms():
        payload = day_service.get(datetime.now(settings.tz).date())
        if payload is None:
            abort(404)
        etag = _payload_etag("llms", payload)
        cache_control = "public, max-age=30, stale-while-revalidate=30"
        if _etag_matches(etag):
            return _not_modified(etag, cache_control=cache_control, language="en")
        response = make_response(seo.llms_txt(payload, settings.site_url))
        response.mimetype = "text/plain"
        response.set_etag(etag)
        response.headers["Cache-Control"] = cache_control
        response.headers["Content-Language"] = "en"
        return response

    @app.get("/manifest.webmanifest")
    def manifest():
        data = {
            "name": "Gymstats — RWTH GYM occupancy",
            "short_name": "Gymstats",
            "description": "Live occupancy and forecasts for the RWTH GYM in Aachen.",
            "start_url": "/",
            "display": "standalone",
            "background_color": "#ffffff",
            "theme_color": "#ffffff",
            "icons": [
                {
                    "src": f"/static/favicon.svg?v={ASSET_VERSION}",
                    "sizes": "any",
                    "type": "image/svg+xml",
                    "purpose": "any",
                },
                {
                    "src": f"/static/favicon-32.png?v={ASSET_VERSION}",
                    "sizes": "32x32",
                    "type": "image/png",
                },
                {
                    "src": f"/static/apple-touch-icon.png?v={ASSET_VERSION}",
                    "sizes": "180x180",
                    "type": "image/png",
                },
            ],
        }
        response = make_response(_dumps(data))
        response.mimetype = "application/manifest+json"
        response.headers["Cache-Control"] = "public, max-age=86400"
        return response

    @app.get("/favicon.ico")
    def favicon():
        return redirect(f"/static/favicon.svg?v={ASSET_VERSION}", code=301)

    @app.errorhandler(400)
    def bad_request(error):
        if request.path.startswith("/api/"):
            return {"error": str(getattr(error, "description", "bad request"))}, 400
        return render_template("error.html", code=400, message="Bad request"), 400

    @app.errorhandler(404)
    def not_found(error):
        if request.path.startswith("/api/"):
            return {"error": str(getattr(error, "description", "not found"))}, 404
        return render_template("error.html", code=404, message="No data for this date"), 404

    @app.after_request
    def security_headers(response: Response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
            "font-src 'self'; connect-src 'self'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'",
        )
        response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
        response.headers.setdefault("Cross-Origin-Resource-Policy", "same-origin")
        if settings.site_url.startswith("https://"):
            response.headers.setdefault(
                "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
            )
        if request.path.startswith("/static/"):
            # Asset URLs carry ?v=ASSET_VERSION; they can be cached forever.
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        elif request.path == "/api/health" or response.status_code >= 400:
            response.headers["Cache-Control"] = "no-store"
        return response

    def start_background() -> None:
        scheduler.start()

    app.start_background = start_background  # type: ignore[attr-defined]
    if start_scheduler is None:
        start_scheduler = settings.scheduler_enabled
    if start_scheduler:
        start_background()
    return app


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    app = create_app(settings, start_scheduler=False)
    extensions = app.extensions["gymstats"]

    def warm() -> None:
        try:
            extensions["service"].warm()
            extensions["cache"].refresh(datetime.now(settings.tz).date(), datetime.now(settings.tz))
        except Exception:
            log.exception("could not warm forecast cache")

    # Bind the HTTP socket immediately. The first page request waits for the
    # cache with its bounded cold wait, while this thread fills it in parallel.
    threading.Thread(target=warm, name="gymstats-warm", daemon=True).start()
    if settings.scheduler_enabled:
        app.start_background()
    from waitress import serve

    log.info("serving Gymstats on http://%s:%s", settings.host, settings.port)
    try:
        serve(
            app,
            host=settings.host,
            port=settings.port,
            threads=settings.threads,
            clear_untrusted_proxy_headers=False,
        )
    finally:
        # Give an in-flight background refresh a moment to write its atomic
        # artifact instead of aborting at interpreter shutdown.
        extensions["scheduler"].stop(wait=False)
        extensions["cache"].wait_idle(5.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
