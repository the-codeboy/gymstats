"""Flask application factory and HTTP routes."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
from contextlib import suppress
from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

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
from . import legal, seo
from .cache import ForecastCache, ForecastScheduler
from .day import DayService, scrape_status

log = logging.getLogger(__name__)

# Bump the version by changing the files, not by editing a date by hand.
_ASSET_FILES = ("style.css", "app.js", "theme-init.js")
LANG_COOKIE = "gymstats-lang"
_LANG_COOKIE_MAX_AGE = 365 * 24 * 60 * 60
_STALE_AFTER_SECONDS = 600
# Values that can terminate the surrounding <script> or break a JS string.
_JSON_ESCAPE = str.maketrans(
    {"<": "\\u003c", ">": "\\u003e", "&": "\\u0026", "\u2028": "\\u2028", "\u2029": "\\u2029"}
)
_PERMISSIONS_POLICY = (
    "camera=(), microphone=(), geolocation=(), payment=(), usb=(), serial=(), "
    "hid=(), interest-cohort=(), browsing-topics=()"
)
_CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self' https://umami.jerks.the-codeboy.com; "
    "style-src 'self'; img-src 'self' data:; "
    "font-src 'self'; connect-src 'self' https://umami.jerks.the-codeboy.com; "
    "base-uri 'none'; object-src 'none'; "
    "frame-src 'none'; worker-src 'none'; media-src 'none'; form-action 'self'; "
    "frame-ancestors 'none'"
)


def _content_asset_version() -> str:
    static = Path(__file__).resolve().parent / "static"
    digest = hashlib.sha256()
    for name in _ASSET_FILES:
        digest.update((static / name).read_bytes())
    return digest.hexdigest()[:12]


ASSET_VERSION = os.getenv("GYMSTATS_ASSET_VERSION") or _content_asset_version()

CHROME = {
    "de": {
        "site_nav": "Seite",
        "skip_link": "Zum Inhalt springen",
        "home_label": "Zur Startseite",
        "lang_switch_label": "Auf Englisch wechseln",
        "theme_to_dark": "Zu Dunkelmodus wechseln",
        "theme_to_light": "Zu Hellmodus wechseln",
        "footer_note": "Unabhängiges Projekt, nicht mit der RWTH Aachen verbunden.",
        "footer_links_label": "Links",
        "imprint_label": "Impressum",
        "imprint_url": "/de/impressum/",
        "privacy_label": "Datenschutz",
        "privacy_url": "/de/datenschutz/",
    },
    "en": {
        "site_nav": "Site",
        "skip_link": "Skip to content",
        "home_label": "Go to today's occupancy",
        "lang_switch_label": "Switch to German",
        "theme_to_dark": "Switch to dark mode",
        "theme_to_light": "Switch to light mode",
        "footer_note": "Independent project, not affiliated with RWTH Aachen.",
        "footer_links_label": "Links",
        "imprint_label": "Imprint",
        "imprint_url": "/imprint/",
        "privacy_label": "Privacy",
        "privacy_url": "/privacy/",
    },
}

ERROR_TEXT = {
    "de": {
        400: ("Ungültige Anfrage", "Die Anfrage ist ungültig."),
        404: (
            "Seite nicht gefunden",
            "Diese Seite gibt es nicht. Über die Startseite geht es weiter.",
        ),
        500: (
            "Interner Fehler",
            "Etwas ist schiefgelaufen. Bitte versuche es später noch einmal.",
        ),
        "no_data": (
            "Keine Daten für dieses Datum",
            "Für dieses Datum liegen keine Messwerte vor. Wähle über die Startseite einen anderen Tag.",
        ),
    },
    "en": {
        400: ("Bad request", "The request is not valid."),
        404: ("Page not found", "This page does not exist. Try the home page."),
        500: ("Internal error", "Something went wrong. Please try again later."),
        "no_data": (
            "No data for this date",
            "There are no readings for this date. Pick another day from the home page.",
        ),
    },
}


def _request_lang() -> str:
    return "en" if request.cookies.get(LANG_COOKIE) == "en" else "de"


def _language_cookie(response: Response, lang: str) -> Response:
    response.set_cookie(
        LANG_COOKIE,
        lang,
        max_age=_LANG_COOKIE_MAX_AGE,
        httponly=True,
        samesite="Lax",
        path="/",
    )
    return response


def _data_freshness(watermark: dict[str, Any], now: datetime) -> dict[str, Any]:
    latest = db.parse_timestamp(watermark["max_timestamp"]) if watermark.get("max_timestamp") else None
    age = None if latest is None else max(0.0, (now.replace(tzinfo=None) - latest).total_seconds())
    start, end = rwth_calendar.opening_hours_for(now.date())
    is_open = (
        now.date() not in rwth_calendar.GYM_CLOSURES
        and start <= now.hour + now.minute / 60 < end
    )
    stale = bool(is_open and (age is None or age >= _STALE_AFTER_SECONDS))
    return {
        "latest_observation": latest.isoformat(timespec="seconds") if latest else None,
        "age_seconds": None if age is None else round(age),
        "open": is_open,
        "stale": stale,
    }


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
    text = json.dumps(
        _json_safe(value), ensure_ascii=False, separators=(",", ":"), default=str
    )
    return text.translate(_JSON_ESCAPE)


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
    site_host = urlsplit(settings.site_url).hostname
    app.config.update(
        SEND_FILE_MAX_AGE_DEFAULT=31536000,
        # Forged Host headers must fail before Werkzeug builds a redirect URL.
        TRUSTED_HOSTS=[
            host for host in (site_host, "localhost", "127.0.0.1", "[::1]") if host
        ],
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
            response = _not_modified(etag, cache_control=cache_control, language=language)
            response.vary.add("Cookie")
            return response
        copy = seo.copy_for(lang, payload)
        structured = seo.json_ld(lang, payload, settings.site_url, copy=copy)
        canonical = f"{settings.site_url}/"
        initial_json = _dumps(payload)
        html = render_template(
            "index.html",
            lang=lang,
            copy=copy,
            faq=copy["faq"],
            structured=structured,
            payload=payload,
            canonical=canonical,
            site_name=seo.SITE_NAME,
            og_image=f"{settings.site_url}/static/og.png?v={ASSET_VERSION}",
            initial_json=initial_json,
            asset_version=ASSET_VERSION,
            source_url=seo.SOURCE_URL,
            gym_url=seo.GYM_URL,
            creator_url=seo.CREATOR_URL,
            open_meteo_url=seo.OPEN_METEO_URL,
            copernicus_url=seo.COPERNICUS_URL,
            current_year=datetime.now(settings.tz).year,
        )
        response = make_response(html)
        response.set_etag(etag)
        response.headers["Cache-Control"] = cache_control
        response.headers["Content-Language"] = language
        response.vary.add("Cookie")
        return response

    def render_legal(lang: str, key: str):
        content = legal.page(lang, key)
        canonical_path, other_path = legal.LEGAL_URLS[(lang, key)]
        html = render_template(
            "legal.html",
            lang=lang,
            page=content,
            canonical=f"{settings.site_url}{canonical_path}",
            other_url=other_path,
            other_lang="en" if lang == "de" else "de",
            asset_version=ASSET_VERSION,
            home_url="/",
            chrome=CHROME[lang],
            repo_url=seo.REPO_URL,
        )
        response = make_response(html)
        response.headers["Content-Language"] = lang
        response.headers["Cache-Control"] = "public, max-age=3600"
        return response

    def render_error(code: int, error: Exception | None = None):
        lang = _request_lang()
        text = ERROR_TEXT[lang]
        no_data = (
            code == 404
            and str(getattr(error, "description", "")) == "no data for this date"
        )
        title, detail = text["no_data"] if no_data else text.get(code, text[500])
        # Reflecting the request path here would let /en//evil.com become a
        # protocol-relative redirect. The language switch sets a cookie and
        # returns to the canonical root.
        other_url = "/language/en" if lang == "de" else "/language/de"
        response = make_response(
            render_template(
                "error.html",
                code=code,
                title=title,
                detail=detail,
                lang=lang,
                asset_version=ASSET_VERSION,
                home_url="/",
                other_url=other_url,
                chrome=CHROME[lang],
                repo_url=seo.REPO_URL,
            ),
            code,
        )
        response.headers["Content-Language"] = lang
        response.vary.add("Cookie")
        return response

    @app.get("/")
    def home():
        return render_day(_request_lang())

    def legacy_language_redirect(lang: str):
        target = url_for("home")
        raw_date = request.args.get("date")
        if raw_date:
            target = url_for("home", date=raw_date)
        return _language_cookie(redirect(target, code=301), lang)

    @app.get("/de")
    @app.get("/de/")
    def home_de():
        return legacy_language_redirect("de")

    @app.get("/en")
    @app.get("/en/")
    def home_en():
        return legacy_language_redirect("en")

    @app.get("/language/<lang>")
    def set_language(lang: str):
        if lang not in {"de", "en"}:
            abort(404)
        target = url_for("home")
        raw_date = request.args.get("date")
        if raw_date:
            with suppress(ValueError):
                target = url_for("home", date=date.fromisoformat(raw_date).isoformat())
        return _language_cookie(redirect(target, code=303), lang)

    @app.get("/imprint/")
    def imprint():
        return render_legal("en", "imprint")

    @app.get("/privacy/")
    def privacy():
        return render_legal("en", "privacy")

    @app.get("/de/impressum/")
    def impressum():
        return render_legal("de", "impressum")

    @app.get("/de/datenschutz/")
    def datenschutz():
        return render_legal("de", "datenschutz")

    # Old language-specific legal URLs and the previous German defaults.
    @app.get("/impressum/")
    def old_impressum():
        return redirect("/de/impressum/", code=301)

    @app.get("/datenschutz/")
    def old_datenschutz():
        return redirect("/de/datenschutz/", code=301)

    @app.get("/en/imprint/")
    def old_imprint():
        return redirect("/imprint/", code=301)

    @app.get("/en/privacy/")
    def old_privacy():
        return redirect("/privacy/", code=301)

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
            watermark = db.watermark(settings.db_path)
        except Exception:
            log.exception("health check: database unavailable")
            return {"status": "error"}, 500
        last_scraped, scrape_error, scrape_stale = scrape_status(settings, now)
        data = _data_freshness(watermark, now)
        stale = data["stale"] or scrape_error is not None or (scrape_stale and data["open"])
        return {
            # A stale feed is still a working server: report it, keep HTTP 200.
            "status": "degraded" if stale else "ok",
            "time": now.isoformat(timespec="seconds"),
            "stale": stale,
            "last_scraped": last_scraped.isoformat(timespec="seconds") if last_scraped else None,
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
        return render_error(400, error)

    @app.errorhandler(404)
    def not_found(error):
        if request.path.startswith("/api/"):
            return {"error": str(getattr(error, "description", "not found"))}, 404
        return render_error(404, error)

    @app.errorhandler(500)
    def internal_error(error):
        if request.path.startswith("/api/"):
            return {"error": "internal server error"}, 500
        return render_error(500, error)

    @app.after_request
    def security_headers(response: Response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", _PERMISSIONS_POLICY)
        csp = _CONTENT_SECURITY_POLICY
        if settings.site_url.startswith("https://"):
            csp = f"{csp}; upgrade-insecure-requests"
        response.headers.setdefault("Content-Security-Policy", csp)
        response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
        response.headers.setdefault("Cross-Origin-Resource-Policy", "same-origin")
        if settings.site_url.startswith("https://"):
            response.headers.setdefault(
                "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
            )
        status = response.status_code
        if request.path.startswith("/static/") and status in (200, 206, 304):
            # Asset URLs carry ?v=ASSET_VERSION; they can be cached forever.
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        elif (
            request.path == "/api/health"
            or status >= 400
            or status in (301, 302, 303, 307, 308)
        ):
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
        )
    finally:
        # Give an in-flight background refresh a moment to write its atomic
        # artifact instead of aborting at interpreter shutdown.
        extensions["scheduler"].stop(wait=False)
        extensions["cache"].wait_idle(5.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
