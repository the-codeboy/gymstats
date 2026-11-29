from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from PIL import Image

from gymstats.web import seo

TZ = ZoneInfo("Europe/Berlin")


def _ms(day: date, hour: int, minute: int = 0) -> int:
    moment = datetime(day.year, day.month, day.day, hour, minute, tzinfo=TZ)
    return int(moment.timestamp() * 1000)


def make_payload(
    day_string: str,
    *,
    today: bool = False,
    future: bool = False,
    current: dict | None = None,
    actual: list[list[float | None]] | None = None,
    forecast: list[list[float]] | None = None,
    stats: dict | None = None,
    best_windows: dict | None = None,
    now_hour: int = 12,
) -> dict:
    day = date.fromisoformat(day_string)
    monday = day - timedelta(days=day.weekday())
    if actual is None:
        actual = [
            [_ms(day, 6, 55), 2],
            [_ms(day, 7, 0), 12],
            [_ms(day, 7, 5), 12],
            [_ms(day, 12, 0), 80],
            [_ms(day, 20, 0), 120],
        ]
    if forecast is None:
        forecast = [
            [_ms(day, 6), 0, 0, 0],
            [_ms(day, 7), 15, 20, 25],
            [_ms(day, 12), 60, 80, 100],
            [_ms(day, 18), 80, 100, 125],
            [_ms(day, 23), 5, 10, 20],
        ]
    if stats is None:
        stats = {
            "peak": 120.0,
            "peak_at": "20:00",
            "average": 60.0,
            "quietest": 2.0,
            "quietest_at": "06:55",
            "observed": 5,
            "coverage": 0.5,
        }
    if best_windows is None:
        best_windows = {
            "morning": {"from": "09:00", "to": "10:00", "average": 30},
            "noon": {"from": "12:00", "to": "13:00", "average": 40},
            "evening": {"from": "21:00", "to": "22:00", "average": 20},
        }
    week_days = []
    for offset in range(7):
        item = monday + timedelta(days=offset)
        week_days.append(
            {
                "date": item.isoformat(),
                "weekday": seo.WEEKDAYS_SHORT["en"][item.weekday()],
                "day": item.day,
                "selected": item == day,
                "is_today": item == day and today,
                "enabled": True,
                "has_data": item <= day,
            }
        )
    return {
        "date": day.isoformat(),
        "weekday": seo.WEEKDAYS["en"][day.weekday()],
        "weekday_short": seo.WEEKDAYS_SHORT["en"][day.weekday()],
        "is_today": today,
        "is_future": future,
        "window": {"start": _ms(day, 6), "end": _ms(day + timedelta(days=1), 0)},
        "now": _ms(day, now_hour),
        "actual": actual,
        "forecast": forecast,
        "forecast_meta": {
            "generated_at": f"{day.isoformat()}T00:05:00+01:00",
            "model_version": "20260101T000000",
            "kind": "model",
            "origin": f"{day.isoformat()}T00:05",
        },
        "current": current,
        "capacity": 200,
        "stats": stats,
        "best_windows": best_windows,
        "week": {
            "start": monday.isoformat(),
            "end": (monday + timedelta(days=6)).isoformat(),
            "days": week_days,
            "prev": (monday - timedelta(days=7)).isoformat(),
            "next": (monday + timedelta(days=7)).isoformat(),
            "can_prev": True,
            "can_next": True,
        },
        "range": {
            "first": "2024-05-14",
            "last": day.isoformat(),
            "forecast_through": (day + timedelta(days=6)).isoformat(),
        },
        "updated_at": f"{day.isoformat()}T12:00",
        "latest_value": 87,
        "source": seo.SOURCE_URL,
    }


def test_copy_today_is_specific_and_bilingual() -> None:
    payload = make_payload(
        "2026-11-24",
        today=True,
        current={"people": 87.0, "at": "18:37", "percentile": 82, "verdict": "busier", "stale": False},
    )
    en = seo.copy_for("en", payload)
    de = seo.copy_for("de", payload)
    assert en["h1"] == "How busy is the RWTH GYM right now?"
    assert de["h1"] == "Wie voll ist das RWTH GYM gerade?"
    assert "87" in en["description"]
    assert "87" in de["description"]
    assert en["title"] != de["title"]
    assert "Tracker" in de["title"] and "Auslastung" in de["title"]
    assert "tracker" in en["title"]
    assert any("Öffnungszeiten" in item["q"] for item in de["faq"])
    assert en["reading_value"] == "87"
    assert en["reading_unit"] == "people in the RWTH gym"
    assert en["reading_context"] == "moderately busy"
    assert en["best_visible"] is True
    assert en["best_title"] == "Best time to go"
    assert de["best_title"] == "Beste Trainingszeit"
    assert en["best_morning"] == "Morning"
    assert "Tuesday, 24 November 2026" in en["pretty_date"]


def test_past_copy_uses_past_labels_and_open_hours() -> None:
    payload = make_payload("2026-11-10", best_windows={})
    en = seo.copy_for("en", payload)
    assert en["h1"] == "How busy was the RWTH GYM?"
    assert "10 November 2026" in en["title"]
    assert en["reading_value"] == "120"
    assert en["reading_unit"] == "peak headcount"
    assert en["best_visible"] is False


def test_weekend_quietest_ignores_before_opening() -> None:
    day = date(2026, 11, 14)  # Saturday
    payload = make_payload(
        day.isoformat(),
        actual=[
            [_ms(day, 9, 55), 1],
            [_ms(day, 10, 0), 15],
            [_ms(day, 21, 0), 50],
        ],
        stats={
            "peak": 50.0,
            "peak_at": "21:00",
            "average": 22.0,
            "quietest": 1.0,
            "quietest_at": "09:55",
            "observed": 3,
            "coverage": 0.3,
        },
        best_windows={},
    )
    faq = seo.faq_for("en", payload)
    quietest = next(item for item in faq if item["q"].startswith("When was it quietest"))
    assert "15 people around 10:00" in quietest["a"]


def test_closed_day_reading_has_no_peak_or_quiet_context() -> None:
    payload = make_payload("2025-12-31")
    de = seo.copy_for("de", payload)
    en = seo.copy_for("en", payload)
    assert de["reading_kind"] == "closed"
    assert de["reading_value"] == "—"
    assert de["reading_unit"] == "geschlossen"
    assert de["reading_context"] == ""
    assert en["reading_kind"] == "closed"
    assert en["reading_unit"] == "closed"
    assert en["reading_context"] == ""


def test_future_copy_uses_forecast_and_filters_preopening() -> None:
    payload = make_payload("2026-11-26", future=True)
    copy = seo.copy_for("en", payload)
    assert copy["h1"] == "How busy will the RWTH GYM be?"
    assert "26 November 2026" in copy["title"]
    assert copy["reading_value"] == "100"
    assert copy["best_title"] == "Best time to go"
    assert copy["best_visible"] is True


def test_today_without_a_reading_uses_forecast_labels() -> None:
    payload = make_payload("2026-11-25", today=True, current=None, now_hour=0)
    copy = seo.copy_for("en", payload)
    assert copy["reading_kind"] == "forecast"
    assert copy["best_visible"] is True


def test_faq_matches_structured_data_exactly() -> None:
    for lang in ("en", "de"):
        payload = make_payload(
            "2026-11-24",
            today=True,
            current={
                "people": 87.0,
                "at": "18:37",
                "percentile": 82,
                "verdict": "busier",
                "stale": False,
            },
        )
        copy = seo.copy_for(lang, payload)
        structured = seo.json_ld(lang, payload, "https://gymstats.example")
        faq_page = next(item for item in structured if item["@type"] == "FAQPage")
        assert [item["name"] for item in faq_page["mainEntity"]] == [item["q"] for item in copy["faq"]]
        assert [item["acceptedAnswer"]["text"] for item in faq_page["mainEntity"]] == [
            item["a"] for item in copy["faq"]
        ]
        assert json.dumps(structured, ensure_ascii=False)


def test_structured_data_has_website_application_and_canonical() -> None:
    payload = make_payload("2026-11-26", future=True)
    for lang, suffix, language in (("de", "/de/", "de"), ("en", "/", "en")):
        structured = seo.json_ld(lang, payload, "https://gymstats.example")
        types = [item["@type"] for item in structured]
        assert types == ["WebSite", "WebApplication", "FAQPage"]
        website = structured[0]
        application = structured[1]
        faq = structured[2]
        assert website["url"] == f"https://gymstats.example{suffix}"
        assert website["inLanguage"] == language
        assert application["isPartOf"] == {"@id": website["@id"]}
        assert application["isAccessibleForFree"] is True
        assert application["offers"]["price"] == "0"
        assert application["image"] == "https://gymstats.example/static/og.png"
        assert application["author"]["url"] == "https://the-codeboy.com/"
        assert faq["isPartOf"] == {"@id": website["@id"]}


def test_website_id_is_language_specific() -> None:
    payload = make_payload("2026-11-26", future=True)
    de = seo.json_ld("de", payload, "https://gymstats.example")
    en = seo.json_ld("en", payload, "https://gymstats.example")
    assert de[0]["@id"] == "https://gymstats.example/de/#website"
    assert en[0]["@id"] == "https://gymstats.example/#website"
    assert de[0]["url"] == "https://gymstats.example/de/"
    assert en[0]["url"] == "https://gymstats.example/"


def test_llms_txt_describes_the_actual_forecast() -> None:
    payload = make_payload("2026-11-24", today=True)
    payload["forecast_meta"]["kind"] = "baseline"
    baseline = seo.llms_txt(payload, "https://gymstats.example")
    assert "seasonal baseline" in baseline
    assert "gradient-boosting" not in baseline
    assert "Open-Meteo" not in baseline

    payload["forecast_meta"]["kind"] = "model"
    model = seo.llms_txt(payload, "https://gymstats.example")
    assert "gradient-boosting" in model
    assert "weather" in model


def test_llms_txt_lists_an_hourly_forecast() -> None:
    payload = make_payload("2026-11-24", today=True)
    text = seo.llms_txt(payload, "https://gymstats.example")
    assert "## Hourly forecast" in text
    assert "- 18:00: 100 people (range 80–125)" in text
    assert "- 23:00: 10 people (range 5–20)" in text
    assert "- 12:00:" not in text


def test_language_switch_labels_target_the_other_language() -> None:
    payload = make_payload("2026-11-24", today=True)
    de = seo.copy_for("de", payload)
    en = seo.copy_for("en", payload)
    assert de["lang_switch_label"] == "Auf Englisch wechseln"
    assert en["lang_switch_label"] == "Switch to German"
    assert "lede" not in de
    assert "lede" not in en


def test_footer_has_weather_attribution_and_legal_links() -> None:
    payload = make_payload("2026-11-24", today=True)
    de = seo.copy_for("de", payload)
    en = seo.copy_for("en", payload)
    assert de["footer_weather"] == "Wetterdaten:"
    assert de["imprint_url"] == "/de/impressum/"
    assert de["privacy_url"] == "/de/datenschutz/"
    assert en["footer_weather"] == "Weather data:"
    assert en["imprint_url"] == "/imprint/"
    assert en["privacy_url"] == "/privacy/"


def test_sitemap_is_valid_xml_with_language_alternates() -> None:
    settings = SimpleNamespace(site_url="https://gymstats.example")
    xml = seo.sitemap(settings, "2026-11-24")
    root = ET.fromstring(xml)
    namespace = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    urls = root.findall("sm:url", namespace)
    assert len(urls) == 2
    locations = [url.find("sm:loc", namespace).text for url in urls]
    assert locations == ["https://gymstats.example/", "https://gymstats.example/de/"]
    alternates = urls[0].findall("sm:link", {"sm": "http://www.w3.org/1999/xhtml"})
    assert {item.get("hreflang") for item in alternates} == {"en", "de", "x-default"}
    assert urls[0].find("sm:lastmod", namespace).text == "2026-11-24"


def test_robots_allows_pages_but_not_api() -> None:
    settings = SimpleNamespace(site_url="https://gymstats.example")
    text = seo.robots(settings)
    assert "Allow: /" in text
    assert "Disallow: /api/" in text
    assert "Sitemap: https://gymstats.example/sitemap.xml" in text


def test_social_and_icon_assets_exist() -> None:
    static = Path(seo.__file__).parent / "static"
    with Image.open(static / "og.png") as image:
        assert image.size == (1200, 630)
        assert image.format == "PNG"
    for name in ("favicon-32.png", "apple-touch-icon.png"):
        with Image.open(static / name) as image:
            assert image.width == image.height
    svg = (static / "favicon.svg").read_text(encoding="utf-8")
    assert "#2c6e49" in svg
    assert "<title>Gymstats</title>" in svg


def test_titles_and_descriptions_stay_in_a_sane_range() -> None:
    payloads = [
        make_payload(
            "2026-11-24",
            today=True,
            current={
                "people": 87.0,
                "at": "18:37",
                "percentile": 82,
                "verdict": "busier",
                "stale": False,
            },
        ),
        make_payload("2026-11-10"),
        make_payload("2026-11-26", future=True),
    ]
    for payload in payloads:
        for lang in ("en", "de"):
            copy = seo.copy_for(lang, payload)
            assert 30 <= len(copy["title"]) <= 75
            assert 80 <= len(copy["description"]) <= 200
