from __future__ import annotations

import hashlib
import os
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from gymstats import db
from gymstats.config import Settings
from gymstats.web.app import ASSET_VERSION, _data_freshness, create_app

TZ = ZoneInfo("Europe/Berlin")
STATIC = Path(__file__).resolve().parents[1] / "src" / "gymstats" / "web" / "static"


@pytest.fixture(scope="module")
def pages(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("pages")
    settings = Settings(
        home=tmp_path,
        db_path=tmp_path / "test.db",
        var_dir=tmp_path / "var",
        scheduler_enabled=False,
        weather_enabled=False,
    )
    settings.ensure_dirs()
    db.init_db(settings.db_path)
    now = datetime.now(settings.tz)
    db.insert_observations(
        settings.db_path, [(now.replace(tzinfo=None) - timedelta(minutes=1), 12)]
    )
    db.set_meta(settings.db_path, "last_scraped", now.replace(tzinfo=None).isoformat(timespec="seconds"))
    db.set_meta(settings.db_path, "last_scrape_error", "")
    app = create_app(settings, start_scheduler=False)
    app.config["PROPAGATE_EXCEPTIONS"] = False

    @app.get("/boom")
    def boom():
        raise RuntimeError("boom")

    client = app.test_client()
    yield settings, app, client
    app.extensions["gymstats"]["cache"].wait_idle(10.0)


def test_legal_pages_are_localized(pages) -> None:
    settings, _, client = pages
    de = client.get("/de/impressum/")
    assert de.status_code == 200
    html = de.get_data(as_text=True)
    assert '<html lang="de">' in html
    assert "Impressum" in html
    assert "the-codeboy" in html
    assert "gymstats@the-codeboy.com" in html
    assert f'style.css?v={ASSET_VERSION}' in html
    assert f'<link rel="canonical" href="{settings.site_url}/de/impressum/">' in html
    assert 'href="/de/datenschutz/"' in html

    privacy = client.get("/de/datenschutz/").get_data(as_text=True)
    assert "localStorage" in privacy
    assert "gymstats-theme" in privacy
    assert "gymstats-lang" in privacy
    assert "Umami" in privacy
    assert "Art. 6 Abs. 1 lit. f DSGVO" in privacy
    assert "Open-Meteo" in privacy
    assert "ERA5" in privacy
    assert "keine Cookies für Analyse" in privacy

    en = client.get("/imprint/")
    assert en.status_code == 200
    html = en.get_data(as_text=True)
    assert '<html lang="en">' in html
    assert "Imprint" in html
    assert "Switch to German" in html
    assert "Auf Englisch wechseln" not in html
    assert f'<link rel="canonical" href="{settings.site_url}/imprint/">' in html
    assert 'href="/privacy/"' in html

    privacy_en = client.get("/privacy/").get_data(as_text=True)
    assert "localStorage" in privacy_en
    assert "gymstats-lang" in privacy_en
    assert "Umami" in privacy_en
    assert "Art. 6(1)(f) GDPR" in privacy_en
    assert "Open-Meteo" in privacy_en
    assert "No cookies are set for analytics" in privacy_en


def test_home_footer_links_legal_pages_and_weather(pages) -> None:
    _, _, client = pages
    client.delete_cookie("gymstats-lang")
    de = client.get("/").get_data(as_text=True)
    assert 'href="/de/impressum/"' in de
    assert 'href="/de/datenschutz/"' in de
    assert "Open-Meteo" in de
    assert "ERA5" in de

    client.set_cookie("gymstats-lang", "en")
    en = client.get("/").get_data(as_text=True)
    assert 'href="/imprint/"' in en
    assert 'href="/privacy/"' in en
    assert "Open-Meteo" in en
    client.delete_cookie("gymstats-lang")


def test_language_switch_labels_match_page_language(pages) -> None:
    _, _, client = pages
    client.delete_cookie("gymstats-lang")
    de = client.get("/").get_data(as_text=True)
    assert 'aria-label="Auf Englisch wechseln"' in de
    assert 'href="/language/en"' in de
    assert '<span class="is-active" lang="de">DE</span>' in de

    client.set_cookie("gymstats-lang", "en")
    en = client.get("/").get_data(as_text=True)
    assert 'aria-label="Switch to German"' in en
    assert 'href="/language/de"' in en
    assert "Auf Deutsch wechseln" not in en
    assert "Auf Englisch wechseln" not in en
    assert '<span class="is-active" lang="en">EN</span>' in en
    client.delete_cookie("gymstats-lang")


def test_unknown_route_is_localized(pages) -> None:
    _, _, client = pages
    client.delete_cookie("gymstats-lang")
    de = client.get("/missing-page")
    assert de.status_code == 404
    html = de.get_data(as_text=True)
    assert "Seite nicht gefunden" in html
    assert "Keine Daten für dieses Datum" not in html
    assert f'style.css?v={ASSET_VERSION}' in html
    assert '?v=2"' not in html

    client.set_cookie("gymstats-lang", "en")
    en = client.get("/missing-page")
    assert en.status_code == 404
    html = en.get_data(as_text=True)
    assert "Page not found" in html
    assert "Switch to German" in html
    assert "Auf Englisch wechseln" not in html
    client.delete_cookie("gymstats-lang")


def test_missing_date_explains_no_data(pages) -> None:
    _, _, client = pages
    client.delete_cookie("gymstats-lang")
    de = client.get("/?date=1990-01-01")
    assert de.status_code == 404
    html = de.get_data(as_text=True)
    assert "Keine Daten für dieses Datum" in html
    assert "Für dieses Datum liegen keine Messwerte vor" in html

    client.set_cookie("gymstats-lang", "en")
    en = client.get("/?date=1990-01-01")
    assert en.status_code == 404
    html = en.get_data(as_text=True)
    assert "No data for this date" in html
    assert "There are no readings for this date" in html
    client.delete_cookie("gymstats-lang")


def test_bad_date_and_server_error_pages(pages) -> None:
    _, _, client = pages
    client.delete_cookie("gymstats-lang")
    bad = client.get("/?date=not-a-date")
    assert bad.status_code == 400
    assert "Ungültige Anfrage" in bad.get_data(as_text=True)

    client.set_cookie("gymstats-lang", "en")
    bad_en = client.get("/?date=not-a-date")
    assert bad_en.status_code == 400
    assert "Bad request" in bad_en.get_data(as_text=True)
    client.delete_cookie("gymstats-lang")

    error = client.get("/boom")
    assert error.status_code == 500
    assert "Interner Fehler" in error.get_data(as_text=True)

    client.set_cookie("gymstats-lang", "en")
    error_en = client.get("/boom")
    assert error_en.status_code == 500
    assert "Internal error" in error_en.get_data(as_text=True)
    client.delete_cookie("gymstats-lang")


def test_asset_version_comes_from_static_content() -> None:
    digest = hashlib.sha256()
    for name in ("style.css", "app.js", "theme-init.js"):
        digest.update((STATIC / name).read_bytes())
    expected = os.getenv("GYMSTATS_ASSET_VERSION") or digest.hexdigest()[:12]
    assert expected == ASSET_VERSION
    assert len(ASSET_VERSION) == 12


def test_health_reports_fresh_data(pages) -> None:
    _, _, client = pages
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.get_json()
    assert set(payload) == {"status", "time", "stale", "last_scraped"}
    assert payload["status"] == "ok"
    assert payload["stale"] is False
    assert payload["last_scraped"]


def test_freshness_degrades_only_while_open() -> None:
    now = datetime(2026, 11, 25, 12, 0, tzinfo=TZ)  # Wednesday noon
    stale = {
        "max_timestamp": (now.replace(tzinfo=None) - timedelta(hours=2)).isoformat(sep=" ")
    }
    data = _data_freshness(stale, now)
    assert data["open"] is True
    assert data["stale"] is True

    closed = now.replace(hour=3)
    assert _data_freshness(stale, closed)["stale"] is False

    empty = _data_freshness({}, now)
    assert empty["latest_observation"] is None
    assert empty["stale"] is True
