from __future__ import annotations

import json
import os
import threading
from datetime import date, timedelta
from pathlib import Path

import pytest
import requests
from playwright.sync_api import Browser, Page, expect, sync_playwright
from werkzeug.serving import make_server

from gymstats.config import get_settings
from gymstats.web.app import create_app

pytestmark = pytest.mark.e2e

SCREENSHOTS = Path(__file__).parent / "screenshots"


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
    if chart_payload.get("best_windows"):
        visible_slots = page.locator(".best-slot:visible")
        assert visible_slots.count() >= 1
        assert "–" in visible_slots.first.inner_text()
        german = page.locator("html").get_attribute("lang") == "de"
        expected_title = (
            "Beste Trainingszeit" if german else "Best time to go"
        ) if chart_payload["is_today"] or chart_payload["is_future"] else (
            "Beste Trainingszeit damals" if german else "Best time that day"
        )
        assert page.locator("#best-title").inner_text() == expected_title
    observed_legend = page.locator("#legend-observed-item")
    forecast_legend = page.locator("#legend-forecast-item")
    if chart_payload["stats"]["observed"]:
        assert observed_legend.is_visible()
    else:
        assert not observed_legend.is_visible()
    if chart_payload["forecast"]:
        assert forecast_legend.is_visible()
    else:
        assert not forecast_legend.is_visible()

    scripts = page.locator('script[type="application/ld+json"]')
    assert scripts.count() == 3
    types = [json.loads(scripts.nth(index).inner_text())["@type"] for index in range(3)]
    assert types == ["WebSite", "WebApplication", "FAQPage"]

    canonical = page.locator('link[rel="canonical"]').get_attribute("href")
    assert canonical
    for hreflang in ("en", "de", "x-default"):
        assert page.locator(f'link[hreflang="{hreflang}"]').count() >= 1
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
    assert svg.locator("path").count() >= 1
    if chart_payload["forecast"]:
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
        and chart_payload["window"]["start"] <= point[0] <= chart_payload["window"]["end"]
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
    _check_page(page, f"{live_server}/en/", "desktop-en.png")
    _check_page(page, f"{live_server}/?date={past}", "desktop-past.png")
    _check_page(page, f"{live_server}/?date={future}", "desktop-future.png")

    # Week navigation.
    page.goto(f"{live_server}/", wait_until="networkidle")
    page.locator(".week-step").first.click()
    page.wait_for_url("**?date=*")
    assert page.locator("#legend-forecast-item").is_hidden()
    assert page.locator("#legend-observed-item").is_visible()
    assert page.locator("#best-title").inner_text() == "Beste Trainingszeit damals"
    page.locator(".week-step").last.click()
    page.wait_for_url(f"{live_server}/")
    assert page.locator("#best-title").inner_text() == "Beste Trainingszeit"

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
    _check_page(mobile_page, f"{live_server}/en/", "mobile-en.png", mobile=True)
    today_index = next(
        index for index, day in enumerate(today_payload["week"]["days"]) if day["is_today"]
    )
    other_day = today_payload["week"]["days"][(today_index + 3) % 7]["date"]
    mobile_page.goto(f"{live_server}/?date={other_day}", wait_until="networkidle")
    assert mobile_page.locator("#week-today").is_visible()
    mobile_page.locator("#week-today a").click()
    mobile_page.wait_for_timeout(300)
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
