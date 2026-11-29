from __future__ import annotations

import json
import os
import threading
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
import requests
from playwright.sync_api import Browser, Page, expect, sync_playwright
from werkzeug.serving import make_server

from gymstats.config import get_settings
from gymstats.web.app import create_app

pytestmark = pytest.mark.e2e

SCREENSHOTS = Path(__file__).parent / "screenshots"
BERLIN = ZoneInfo("Europe/Berlin")
MONTHS = {
    "de": (
        "Januar",
        "Februar",
        "März",
        "April",
        "Mai",
        "Juni",
        "Juli",
        "August",
        "September",
        "Oktober",
        "November",
        "Dezember",
    ),
    "en": (
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ),
}


def _short_date(day: date, lang: str) -> str:
    month = MONTHS[lang][day.month - 1]
    return f"{day.day}. {month} {day.year}" if lang == "de" else f"{day.day} {month} {day.year}"


def _open_hours(day: date) -> tuple[int, int]:
    return (10, 22) if day.weekday() >= 5 else (7, 23)


def _forecast_in_open_hours(payload: dict) -> bool:
    day = date.fromisoformat(payload["date"])
    start, end = _open_hours(day)
    for point in payload.get("forecast") or []:
        moment = datetime.fromtimestamp(point[0] / 1000, BERLIN)
        if start <= moment.hour < end:
            return True
    return False


def _closed(payload: dict) -> bool:
    return bool(payload.get("is_closed"))


def _expected_title(payload: dict, lang: str) -> str:
    day = date.fromisoformat(payload["date"])
    short = _short_date(day, lang)
    if payload["is_today"]:
        return (
            "RWTH GYM Live-Tracker: Auslastung & Prognose"
            if lang == "de"
            else "RWTH GYM live tracker: occupancy & forecast"
        )
    if payload["is_future"]:
        return (
            f"RWTH GYM Prognose für {short} | Gymstats"
            if lang == "de"
            else f"RWTH GYM forecast for {short} | Gymstats"
        )
    return (
        f"RWTH GYM am {short}: Besucherzahlen im Tagesverlauf | Gymstats"
        if lang == "de"
        else f"RWTH GYM occupancy on {short} | Gymstats"
    )


def _expected_h1(payload: dict, lang: str) -> str:
    if payload["is_today"]:
        return "Wie voll ist das RWTH GYM gerade?" if lang == "de" else "How busy is the RWTH GYM right now?"
    if payload["is_future"]:
        return "Wie voll wird das RWTH GYM?" if lang == "de" else "How busy will the RWTH GYM be?"
    return "Wie voll war das RWTH GYM?" if lang == "de" else "How busy was the RWTH GYM?"


@pytest.fixture(scope="module")
def live_server():
    settings = get_settings()
    if not settings.db_path.exists():
        pytest.skip("requires the local people_at_the_gym.db for Playwright checks")
    app = create_app(settings, start_scheduler=False)
    server = make_server("127.0.0.1", 0, app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as playwright:
        try:
            instance = playwright.chromium.launch()
        except Exception as error:  # pragma: no cover - environment dependent
            pytest.skip(f"Playwright Chromium is not available: {error}")
        try:
            yield instance
        finally:
            instance.close()


def _api(base: str, path: str) -> dict:
    response = requests.get(f"{base}{path}", timeout=60)
    assert response.status_code == 200, response.text
    return response.json()


def _shot(page: Page, name: str, *, full_page: bool = False) -> None:
    if os.getenv("GYMSTATS_E2E_SCREENSHOTS") != "1":
        return
    SCREENSHOTS.mkdir(parents=True, exist_ok=True)
    if full_page:
        # Playwright can paint fixed elements at the top of a full-page capture;
        # remove the off-screen skip link only for this screenshot.
        page.evaluate("document.querySelector('.skip-link')?.remove()")
    page.screenshot(path=SCREENSHOTS / name, full_page=full_page)


def _check_page(page: Page, url: str, shot: str, *, mobile: bool = False) -> None:
    page.goto(url, wait_until="networkidle")
    page.locator(".chart-overlay").wait_for(state="attached", timeout=15_000)
    expect(page.locator("h1")).to_have_count(1)
    levels = page.locator("h1, h2, h3").evaluate_all(
        "elements => elements.map((element) => Number(element.tagName.slice(1)))"
    )
    assert levels.count(1) == 1
    for previous, current in zip(levels, levels[1:], strict=False):
        assert current <= previous + 1, levels
    assert page.locator("main").count() == 1
    assert page.locator("footer.site-footer").count() == 1
    assert page.locator(".utility-bar").count() == 1
    assert page.locator(".brand").inner_text() == "Gymstats"
    assert page.locator(".footer-brand a").inner_text() in {"von the-codeboy", "by the-codeboy"}
    assert page.locator("#theme-toggle").is_visible()
    assert page.locator(".skip-link").count() == 1
    assert page.locator("svg#chart-svg").get_attribute("role") == "img"
    assert page.locator("svg#chart-svg").get_attribute("tabindex") == "0"
    assert page.locator("svg#chart-svg").get_attribute("aria-label")
    assert page.locator("#chart-desc").inner_text().strip()
    assert page.locator(".faq-item").count() >= 5
    assert page.locator(".faq-item p").first.is_visible()
    chart_payload = json.loads(page.locator("#initial-data").inner_text())
    closed = _closed(chart_payload)
    forecast_visible = (
        bool(chart_payload.get("forecast"))
        and not closed
        and _forecast_in_open_hours(chart_payload)
    )
    if chart_payload.get("best_windows") and not closed:
        visible_slots = page.locator(".best-slot:visible")
        assert visible_slots.count() >= 1
        assert "–" in visible_slots.first.inner_text()
        german = page.locator("html").get_attribute("lang") == "de"
        expected_title = "Beste Trainingszeit" if german else "Best time to go"
        assert page.locator("#best-title").inner_text() == expected_title
        for key in ("morning", "noon", "evening"):
            window = chart_payload["best_windows"].get(key)
            if window and window.get("past"):
                classes = page.locator(f"#best-{key}").get_attribute("class") or ""
                assert "is-past" in classes
    if closed:
        assert page.locator("#best-times").is_hidden()
        assert page.locator("#chart-svg .day-boundary").count() == 0
    else:
        assert page.locator("#chart-svg .day-boundary").count() == 2
        x_labels = page.locator("#chart-svg .axis-label-x").all_text_contents()
        assert x_labels[0] == "07:00"
        assert x_labels[-1] == "23:00"
    observed_legend = page.locator("#legend-observed-item")
    forecast_legend = page.locator("#legend-forecast-item")
    range_legend = page.locator("#legend-range-item")
    if chart_payload["stats"]["observed"]:
        assert observed_legend.is_visible()
    else:
        assert not observed_legend.is_visible()
    if forecast_visible:
        assert forecast_legend.is_visible()
        assert range_legend.is_visible()
        assert page.locator("#chart-svg .forecast-band").count() == 1
    else:
        assert not forecast_legend.is_visible()
        assert not range_legend.is_visible()
        assert page.locator("#chart-svg .forecast-band").count() == 0

    scripts = page.locator('script[type="application/ld+json"]')
    assert scripts.count() == 3
    types = [json.loads(scripts.nth(index).inner_text())["@type"] for index in range(3)]
    assert types == ["WebSite", "WebApplication", "FAQPage"]

    canonical = page.locator('link[rel="canonical"]').get_attribute("href")
    assert canonical
    assert page.locator('link[rel="alternate"][hreflang]').count() == 0
    assert page.locator('meta[name="theme-color"]').count() >= 1
    og_image = page.locator('meta[property="og:image"]').get_attribute("content")
    assert og_image and "/static/og.png" in og_image

    scroll_width = page.evaluate("document.documentElement.scrollWidth")
    inner_width = page.evaluate("window.innerWidth")
    assert scroll_width <= inner_width, (scroll_width, inner_width, url)

    page.evaluate("window.scrollTo(0, 0)")
    page.wait_for_timeout(100)
    _shot(page, shot)

    svg = page.locator("#chart-svg")
    if chart_payload["stats"]["observed"] or forecast_visible:
        assert svg.locator("path").count() >= 1
    if forecast_visible:
        assert svg.locator(".forecast-path, .forecast-dot").count() >= 1
    if any(point[1] is not None for point in chart_payload["actual"]):
        # A single reading is drawn as a dot, not a path.
        assert svg.locator(".actual-path, .actual-dot").count() >= 1
    # Missing observations must not be drawn as zero: the observed geometry
    # has exactly one point per non-null reading inside the chart window.
    expected_actual = [
        point
        for point in chart_payload["actual"]
        if point[1] is not None
        and chart_payload["chart"]["start"] <= point[0] <= chart_payload["chart"]["end"]
    ]
    drawn_actual = svg.locator(".actual-path, .actual-dot").evaluate_all(
        """nodes => nodes.reduce((total, node) => {
            if (node.tagName.toLowerCase() === "circle") return total + 1;
            const d = node.getAttribute("d") || "";
            return total + (d.match(/[ML]/g) || []).length;
        }, 0)"""
    )
    assert drawn_actual == len(expected_actual), (drawn_actual, len(expected_actual))
    svg.scroll_into_view_if_needed()
    page.wait_for_timeout(250)
    box = page.locator(".chart-overlay").bounding_box()
    assert box
    x = box["x"] + box["width"] * 0.55
    y = box["y"] + box["height"] * 0.55
    if mobile:
        page.touchscreen.tap(x, y)
    else:
        page.mouse.move(x, y)
    page.wait_for_timeout(300)
    tooltip = page.locator("#chart-tooltip")
    expect(tooltip).to_be_visible()
    assert tooltip.locator("strong").inner_text().strip()

    svg.focus()
    page.keyboard.press("ArrowRight")
    page.wait_for_timeout(100)
    expect(tooltip).to_be_visible()
    assert page.locator("#chart-live").inner_text().strip()
    _shot(page, shot.replace(".png", "-chart.png"))


def test_frontend_pages_and_interactions(live_server: str, browser: Browser) -> None:
    console_errors: list[str] = []

    def collect(page: Page) -> None:
        page.on(
            "console",
            lambda message: console_errors.append(f"{page.url}: {message.text}")
            if message.type == "error"
            else None,
        )
        page.on("pageerror", lambda error: console_errors.append(f"{page.url}: {error}"))

    today_payload = _api(live_server, "/api/day")
    today = date.fromisoformat(today_payload["date"])
    past = None
    for candidate in (
        (today - timedelta(days=14)).isoformat(),
        today_payload["week"]["prev"],
        today_payload["range"]["first"],
    ):
        response = requests.get(f"{live_server}/api/day?date={candidate}", timeout=60)
        if response.status_code == 200 and not response.json()["is_today"]:
            past = response.json()["date"]
            break
    assert past, "no past day available for the history check"
    future_candidates = [
        (today + timedelta(days=1)).isoformat(),
        today_payload["range"]["forecast_through"],
        today_payload["week"]["next"],
    ]
    future = None
    for candidate in future_candidates:
        response = requests.get(f"{live_server}/api/day?date={candidate}", timeout=60)
        if response.status_code == 200 and not response.json()["is_today"]:
            future = candidate
            break
    assert future, "no future day available for the forecast check"

    context = browser.new_context(viewport={"width": 1440, "height": 900}, locale="de-DE")
    page = context.new_page()
    collect(page)
    _check_page(page, f"{live_server}/", "desktop-today.png")
    theme = page.locator("#theme-toggle")
    before_theme = page.evaluate("document.documentElement.dataset.theme")
    theme.click()
    after_theme = page.evaluate("document.documentElement.dataset.theme")
    assert after_theme != before_theme
    assert after_theme in {"light", "dark"}
    theme.click()
    _shot(page, "desktop-today-full.png", full_page=True)
    _check_page(page, f"{live_server}/language/en", "desktop-en.png")
    _check_page(page, f"{live_server}/?date={past}", "desktop-past.png")
    _check_page(page, f"{live_server}/?date={future}", "desktop-future.png")

    # Week navigation.
    page.goto(f"{live_server}/", wait_until="networkidle")
    page.locator(".week-step").first.click()
    page.wait_for_url("**?date=*")
    selected_date = page.evaluate("new URL(location.href).searchParams.get('date')")
    selected_payload = _api(live_server, f"/api/day?date={selected_date}")
    assert page.locator("#legend-observed-item").is_visible() == bool(
        selected_payload["stats"]["observed"]
    )
    assert page.locator("#legend-forecast-item").is_visible() == bool(
        selected_payload["forecast"]
    )
    assert page.locator("#best-times").is_visible() == bool(selected_payload.get("best_windows"))
    page.locator(".week-step").last.click()
    page.wait_for_url(f"{live_server}/")

    # Skip link is reachable and visible on focus.
    page.goto(f"{live_server}/", wait_until="networkidle")
    page.keyboard.press("Tab")
    expect(page.locator(".skip-link")).to_be_visible()

    # A manual refresh hook lets the live reading update without waiting a minute.
    page.goto(f"{live_server}/", wait_until="networkidle")
    data = json.loads(page.locator("#initial-data").inner_text())
    data["current"] = {
        "people": 77.0,
        "at": "00:12",
        "percentile": 60,
        "verdict": "typical",
        "stale": False,
    }
    page.route(
        "**/api/day*",
        lambda route: route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps(data),
        ),
    )
    page.evaluate("document.dispatchEvent(new Event('gymstats:refresh'))")
    expect(page.locator("#current-count")).to_have_text("77", timeout=5000)
    expect(page.locator("#current-meta")).to_have_count(0)

    mobile = browser.new_context(
        locale="de-DE",
        viewport={"width": 390, "height": 844},
        is_mobile=True,
        has_touch=True,
    )
    mobile_page = mobile.new_page()
    collect(mobile_page)
    _check_page(mobile_page, f"{live_server}/", "mobile-today.png", mobile=True)
    _check_page(mobile_page, f"{live_server}/language/en", "mobile-en.png", mobile=True)
    today_index = next(
        index for index, day in enumerate(today_payload["week"]["days"]) if day["is_today"]
    )
    other_day = today_payload["week"]["days"][(today_index + 3) % 7]["date"]
    mobile_page.goto(f"{live_server}/?date={other_day}", wait_until="networkidle")
    assert mobile_page.locator("#week-today").is_visible()
    mobile_page.locator("#week-today a").click()
    mobile_page.wait_for_timeout(600)
    assert mobile_page.locator("#week-today").is_hidden()
    mobile.close()

    narrow = browser.new_context(
        viewport={"width": 360, "height": 800}, is_mobile=True, has_touch=True, locale="de-DE"
    )
    narrow_page = narrow.new_page()
    collect(narrow_page)
    narrow_page.goto(f"{live_server}/", wait_until="networkidle")
    assert narrow_page.evaluate("document.documentElement.scrollWidth") <= 360
    expect(narrow_page.locator("h1")).to_have_count(1)
    narrow.close()
    context.close()

    assert not console_errors, "\n".join(console_errors)


def test_client_navigation_metadata_and_history(live_server: str, browser: Browser) -> None:
    today_payload = _api(live_server, "/api/day")
    today = date.fromisoformat(today_payload["date"])
    past = None
    for candidate in (
        (today - timedelta(days=1)).isoformat(),
        today_payload["week"]["prev"],
        today_payload["range"]["first"],
    ):
        if not candidate:
            continue
        response = requests.get(f"{live_server}/api/day?date={candidate}", timeout=60)
        if (
            response.status_code == 200
            and not response.json()["is_today"]
            and response.json()["stats"]["observed"] > 0
        ):
            past = response.json()["date"]
            break
    assert past, "no past day available for the navigation check"

    context = browser.new_context(
        viewport={"width": 1440, "height": 900}, locale="de-DE", timezone_id="Europe/Berlin"
    )
    page = context.new_page()
    page.goto(f"{live_server}/?date={past}", wait_until="networkidle")
    page.locator(".chart-overlay").wait_for(state="attached", timeout=15_000)

    selected = page.locator(".weekdays-desktop .day.is-selected")
    expect(selected).to_have_count(1)
    # Initial paint must not steal keyboard focus.
    assert not page.evaluate("document.activeElement?.classList.contains('day')")
    assert page.locator(".reading").get_attribute("aria-live") is None

    canonical = page.locator('link[rel="canonical"]').get_attribute("href")
    og_url = page.locator('meta[property="og:url"]').get_attribute("content")
    start_length = page.evaluate("history.length")

    # Clicking the already selected day is a no-op for history.
    selected.click()
    page.wait_for_timeout(400)
    assert page.evaluate("history.length") == start_length
    assert f"date={past}" in page.url

    other = page.locator(".weekdays-desktop .day[href]:not(.is-selected)").first
    other_date = other.get_attribute("href").split("date=")[1]
    before = page.url
    other.click()
    page.wait_for_function("url => location.href !== url", arg=before)
    page.wait_for_timeout(300)
    assert other_date in page.url
    assert page.evaluate("history.length") == start_length + 1

    other_payload = _api(live_server, f"/api/day?date={other_date}")
    other_short = _short_date(date.fromisoformat(other_date), "de")
    expect(page).to_have_title(_expected_title(other_payload, "de"))
    expect(page.locator("main h1")).to_have_text(_expected_h1(other_payload, "de"))
    chart_label = page.locator("#chart-svg").get_attribute("aria-label")
    assert chart_label.startswith("Der Tag im Detail: ")
    assert other_short in chart_label
    assert page.locator(".lang-switch").get_attribute("href") == f"/language/en?date={other_date}"
    assert page.locator('link[rel="canonical"]').get_attribute("href") == canonical
    assert page.locator('meta[property="og:url"]').get_attribute("content") == og_url

    page.go_back()
    page.wait_for_function(
        "date => new URL(location.href).searchParams.get('date') === date", arg=past
    )
    page.wait_for_function("document.activeElement?.classList.contains('is-selected')")

    day = date.fromisoformat(past)
    short = _short_date(day, "de")
    expect(page).to_have_title(
        f"RWTH GYM am {short}: Besucherzahlen im Tagesverlauf | Gymstats"
    )
    expect(page.locator("main h1")).to_have_text("Wie voll war das RWTH GYM?")
    chart_label = page.locator("#chart-svg").get_attribute("aria-label")
    assert chart_label.startswith("Der Tag im Detail: ")
    assert short in chart_label
    expect(page.locator("#chart-desc")).to_contain_text(short)
    assert page.locator(".lang-switch").get_attribute("href") == f"/language/en?date={past}"
    assert page.locator('link[rel="canonical"]').get_attribute("href") == canonical
    assert page.locator('meta[property="og:url"]').get_attribute("content") == og_url
    assert page.locator(".reading").get_attribute("aria-live") is None

    page.go_forward()
    page.wait_for_function(
        "date => new URL(location.href).searchParams.get('date') === date", arg=other_date
    )
    expect(page.locator(".weekdays-desktop .day.is-selected")).to_have_attribute("href", f"?date={other_date}")
    context.close()


def test_cached_today_does_not_push_twice(live_server: str, browser: Browser) -> None:
    context = browser.new_context(
        viewport={"width": 1440, "height": 900}, locale="en-US", timezone_id="Europe/Berlin"
    )
    context.add_cookies(
        [{"name": "gymstats-lang", "value": "en", "url": live_server}]
    )
    page = context.new_page()
    page.goto(f"{live_server}/", wait_until="networkidle")
    page.locator(".chart-overlay").wait_for(state="attached", timeout=15_000)
    start_length = page.evaluate("history.length")

    other = page.locator(".weekdays-desktop .day[href]:not(.is-today)").first
    other_date = other.get_attribute("href").split("date=")[1]
    other.click()
    page.wait_for_function(
        "date => new URL(location.href).searchParams.get('date') === date", arg=other_date
    )
    assert page.evaluate("history.length") == start_length + 1

    # Today is still in the 20 s cache; the cached paint and the refresh that
    # follows it must share a single history entry.
    page.locator(".weekdays-desktop .day.is-today").click()
    page.wait_for_function("url => location.href === url", arg=f"{live_server}/")
    page.wait_for_timeout(300)
    page.wait_for_function("document.activeElement?.classList.contains('is-selected')")
    assert page.evaluate("history.length") == start_length + 2
    context.close()


def test_language_preference_cookie(live_server: str, browser: Browser) -> None:
    context = browser.new_context(
        viewport={"width": 1440, "height": 900}, locale="en-US", timezone_id="Europe/Berlin"
    )
    page = context.new_page()
    page.goto(f"{live_server}/", wait_until="networkidle")
    # German is the crawl/default language; a foreign browser locale alone
    # must not redirect or flip it.
    expect(page.locator("html")).to_have_attribute("lang", "de")

    # The switch stores the choice in a cookie and stays on the canonical URL.
    page.locator(".lang-switch").click()
    page.wait_for_function("document.documentElement.lang === 'en'")
    assert page.url.rstrip("/") == live_server
    expect(page.locator("html")).to_have_attribute("lang", "en")

    page.reload(wait_until="networkidle")
    expect(page.locator("html")).to_have_attribute("lang", "en")

    page.locator(".lang-switch").click()
    page.wait_for_function("document.documentElement.lang === 'de'")
    expect(page.locator("html")).to_have_attribute("lang", "de")
    context.close()

    # Legacy language URLs keep working, set the preference and consolidate
    # on the canonical root.
    legacy = browser.new_context(
        viewport={"width": 1440, "height": 900}, locale="en-US", timezone_id="Europe/Berlin"
    )
    legacy_page = legacy.new_page()
    legacy_page.goto(f"{live_server}/en/", wait_until="networkidle")
    assert legacy_page.url.rstrip("/") == live_server
    expect(legacy_page.locator("html")).to_have_attribute("lang", "en")
    legacy_page.goto(f"{live_server}/de/", wait_until="networkidle")
    assert legacy_page.url.rstrip("/") == live_server
    expect(legacy_page.locator("html")).to_have_attribute("lang", "de")
    legacy.close()


def test_freshness_closed_and_chart_integrity(live_server: str, browser: Browser) -> None:
    base = _api(live_server, "/api/day")
    context = browser.new_context(
        viewport={"width": 1440, "height": 900}, locale="de-DE", timezone_id="Europe/Berlin"
    )
    page = context.new_page()
    page.goto(f"{live_server}/", wait_until="networkidle")
    page.locator(".chart-overlay").wait_for(state="attached", timeout=15_000)

    state = {"payload": base}
    page.route(
        "**/api/day*",
        lambda route: route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps(state["payload"]),
        ),
    )

    fresh = json.loads(json.dumps(base))
    fresh["is_closed"] = False
    fresh["scrape_error"] = None
    fresh["current"] = {
        **(fresh.get("current") or {}),
        "people": 77.0,
        "at": "00:12",
        "checked_at": "00:14",
        "verdict": "typical",
        "stale": False,
    }
    state["payload"] = fresh
    page.evaluate("document.dispatchEvent(new Event('gymstats:refresh'))")
    expect(page.locator("#current-count")).to_have_text("77")
    expect(page.locator("#current-unit")).to_have_text("Personen im RWTH GYM")
    expect(page.locator("#reading-freshness")).to_have_count(0)
    expect(page.locator("#reading-stale")).to_be_hidden()
    # The FAQ follows the scrape time, not the last value change.
    expect(page.locator(".faq-item p").first).to_contain_text("00:14")

    day = date.fromisoformat(base["date"])

    def epoch(hour: int, minute: int) -> int:
        return int(datetime.combine(day, time(hour, minute), tzinfo=BERLIN).timestamp() * 1000)

    closed = json.loads(json.dumps(fresh))
    closed["is_closed"] = True
    closed["current"] = {
        "people": 7.0,
        "at": "22:35",
        "checked_at": "22:41",
        "percentile": 40,
        "verdict": "closed",
        "stale": True,
    }
    # Forecast tails after closing must stay out of the chart, tooltip and
    # keyboard points.
    closed["forecast"] = [
        [epoch(23, 15), 5.0, 10.0, 15.0],
        [epoch(23, 45), 3.0, 8.0, 12.0],
    ]
    state["payload"] = closed
    page.evaluate("document.dispatchEvent(new Event('gymstats:refresh'))")
    expect(page.locator("#current-unit")).to_have_text("geschlossen")
    expect(page.locator("#best-times")).to_be_hidden()
    expect(page.locator("#legend-forecast-item")).to_be_hidden()
    expect(page.locator("#reading-freshness")).to_have_count(0)
    expect(page.locator("#reading-stale")).to_be_visible()
    expect(page.locator(".faq-item p").first).to_contain_text("22:41")
    assert page.locator("#chart-svg .forecast-path, #chart-svg .forecast-dot").count() == 0
    context.close()
