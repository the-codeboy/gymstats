"""Copy, metadata and structured data for the one Gymstats page.

The template, the FAQ block and the JSON-LD all read from the same functions
so visible copy and structured data cannot drift apart.  The page exists in
English (``/``) and German (``/de/``); date-specific views keep the same
canonical URL and only change the copy around the data.
"""

from __future__ import annotations

import html
from datetime import date, datetime
from typing import Any
from zoneinfo import ZoneInfo

from .. import calendar as rwth_calendar
from .. import weather as weather_data

SITE_NAME = "Gymstats"
SOURCE_URL = "https://buchung.hsz.rwth-aachen.de/angebote/aktueller_zeitraum/_Auslastung.html"
GYM_URL = "https://hochschulsport.rwth-aachen.de/cms/hsz/sport/sportanlagen/sportzentrum-koenigshuegel/~jpwb/rwth-gym/"
CREATOR_URL = "https://the-codeboy.com/"
REPO_URL = "https://github.com/the-codeboy/gymstats"
OPEN_METEO_URL = "https://open-meteo.com/"
COPERNICUS_URL = "https://climate.copernicus.eu/"
CONTACT_EMAIL = "gymstats@the-codeboy.com"
TZ = ZoneInfo("Europe/Berlin")

WEEKDAYS = {
    "en": ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"),
    "de": ("Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"),
}
WEEKDAYS_SHORT = {
    "en": ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"),
    "de": ("Mo", "Di", "Mi", "Do", "Fr", "Sa", "So"),
}

MONTHS = {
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
}

NAV = {
    "en": {
        "site": "Site",
        "week": "Week",
        "previous_day": "Previous day",
        "next_day": "Next day",
        "skip": "Skip to content",
    },
    "de": {
        "site": "Seite",
        "week": "Woche",
        "previous_day": "Vorheriger Tag",
        "next_day": "Nächster Tag",
        "skip": "Zum Inhalt springen",
    },
}


def format_date(day: date, lang: str) -> str:
    weekday = WEEKDAYS[lang][day.weekday()]
    month = MONTHS[lang][day.month - 1]
    if lang == "de":
        return f"{weekday}, {day.day}. {month} {day.year}"
    return f"{weekday}, {day.day} {month} {day.year}"


def format_short_date(day: date, lang: str) -> str:
    month = MONTHS[lang][day.month - 1]
    if lang == "de":
        return f"{day.day}. {month} {day.year}"
    return f"{day.day} {month} {day.year}"


def _num(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:  # NaN
        return None
    return number


def _rounded(value: Any) -> int | None:
    number = _num(value)
    return None if number is None else round(number)


def _count(payload: dict[str, Any]) -> float | None:
    current = payload.get("current") or {}
    return _num(current.get("people"))


def _time_only(value: Any) -> str | None:
    if not value:
        return None
    text = str(value)
    try:
        return datetime.fromisoformat(text).strftime("%H:%M")
    except ValueError:
        if len(text) >= 16 and text[10] in {"T", " "}:
            return text[11:16]
        return text


def _open_hours(day: date) -> tuple[int, int]:
    start, end = rwth_calendar.opening_hours_for(day)
    return int(start), int(end)


def _local_moment(epoch_ms: Any) -> datetime | None:
    number = _num(epoch_ms)
    if number is None:
        return None
    try:
        return datetime.fromtimestamp(number / 1000, TZ)
    except (OverflowError, OSError, ValueError):
        return None


def _inside_open_hours(epoch_ms: Any, day: date) -> bool:
    moment = _local_moment(epoch_ms)
    if moment is None:
        return False
    start, end = _open_hours(day)
    hour = moment.hour + moment.minute / 60
    return start <= hour < end


def _inside_meaningful_hours(epoch_ms: Any, day: date) -> bool:
    moment = _local_moment(epoch_ms)
    if moment is None:
        return False
    start, end = _open_hours(day)
    hour = moment.hour + moment.minute / 60
    return start + 1 <= hour < end - 1


def _quietest_actual(payload: dict[str, Any], day: date) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    fallback: dict[str, Any] | None = None
    for entry in payload.get("actual") or []:
        epoch = entry[0] if len(entry) > 0 else None
        value = _num(entry[1]) if len(entry) > 1 else None
        if value is None or not _inside_open_hours(epoch, day):
            continue
        moment = _local_moment(epoch)
        candidate = {
            "quiet_at": moment.strftime("%H:%M") if moment else "—",
            "quiet_value": value,
        }
        if fallback is None or value < fallback["quiet_value"]:
            fallback = candidate
        if not _inside_meaningful_hours(epoch, day):
            continue
        if best is None or value < best["quiet_value"]:
            best = candidate
    return best or fallback


def _forecast_summary(payload: dict[str, Any], day: date, is_today: bool) -> dict[str, Any] | None:
    now = _num(payload.get("now"))
    points: list[tuple[float, float]] = []
    for entry in payload.get("forecast") or []:
        epoch = entry[0] if len(entry) > 0 else None
        p50 = _num(entry[2]) if len(entry) > 2 else None
        if p50 is None or not _inside_open_hours(epoch, day):
            continue
        if is_today and now is not None and epoch <= now:
            continue
        points.append((float(epoch), p50))
    if not points:
        return None
    meaningful = [
        point
        for point in points
        if _inside_meaningful_hours(point[0], day)
    ]
    quiet = min(meaningful or points, key=lambda point: point[1])
    peak = max(points, key=lambda point: point[1])
    quiet_moment = _local_moment(quiet[0])
    peak_moment = _local_moment(peak[0])
    return {
        "quiet_at": quiet_moment.strftime("%H:%M") if quiet_moment else "—",
        "quiet_value": quiet[1],
        "peak_at": peak_moment.strftime("%H:%M") if peak_moment else "—",
        "peak_value": peak[1],
        "points": len(points),
    }


def _busy_label(lang: str, value: Any, capacity: Any, *, closed: bool = False) -> str:
    number = _num(value)
    limit = _num(capacity)
    if number is None or limit is None or limit <= 0:
        return ""
    share = max(0.0, min(1.0, number / limit))
    if closed:
        return "geschlossen" if lang == "de" else "closed"
    if share < 0.35:
        return "ruhig" if lang == "de" else "quiet"
    if share < 0.65:
        return "mäßig besucht" if lang == "de" else "moderately busy"
    if share < 0.85:
        return "gut besucht" if lang == "de" else "busy"
    return "sehr voll" if lang == "de" else "very busy"


def _reading(
    lang: str,
    payload: dict[str, Any],
    *,
    best: dict[str, Any] | None = None,
    stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the one prominent reading for the current/past/future day."""
    stats = (payload.get("stats") or {}) if stats is None else stats
    best = {} if best is None else best
    is_today = bool(payload.get("is_today"))
    is_future = bool(payload.get("is_future"))
    capacity = payload.get("capacity")
    current = payload.get("current") or {}
    count = _count(payload)
    closed = payload.get("is_closed")
    if closed is None and payload.get("date"):
        try:
            closed = date.fromisoformat(str(payload["date"])) in rwth_calendar.GYM_CLOSURES
        except ValueError:
            closed = False
    if closed:
        return {
            "kind": "closed",
            "value": "—",
            "unit": "geschlossen" if lang == "de" else "closed",
            "context": "",
        }
    if is_today and count is not None:
        unit = "Personen im RWTH GYM" if lang == "de" else "people in the RWTH gym"
        context = _busy_label(
            lang, count, capacity, closed=current.get("verdict") == "closed"
        )
        return {"kind": "current", "value": str(round(count)), "unit": unit, "context": context}

    peak = _rounded(best.get("peak_value"))
    if (is_today or is_future) and peak is not None:
        unit = "Personen zur erwarteten Spitze" if lang == "de" else "people at the peak"
        return {
            "kind": "forecast",
            "value": str(peak),
            "unit": unit,
            "context": _busy_label(lang, peak, capacity),
        }

    observed_peak = _rounded(stats.get("peak"))
    if observed_peak is not None:
        unit = "Personen zum Tageshoch" if lang == "de" else "peak headcount"
        return {
            "kind": "past",
            "value": str(observed_peak),
            "unit": unit,
            "context": _busy_label(lang, observed_peak, capacity),
        }

    unit = "keine Messwerte" if lang == "de" else "no readings"
    return {"kind": "none", "value": "—", "unit": unit, "context": ""}


def copy_for(lang: str, payload: dict[str, Any]) -> dict[str, Any]:
    lang = "de" if lang == "de" else "en"
    day = date.fromisoformat(payload["date"])
    pretty_date = format_date(day, lang)
    short_date = format_short_date(day, lang)
    current = payload.get("current") or {}
    stats = payload.get("stats") or {}
    meta = payload.get("forecast_meta") or {}
    is_today = bool(payload.get("is_today"))
    is_future = bool(payload.get("is_future"))
    current_count = _count(payload)
    forecast_summary = _forecast_summary(payload, day, is_today) if (is_today or is_future) else None
    forecast_only = bool(forecast_summary) and (
        is_future or (is_today and current_count is None)
    )
    if forecast_only and forecast_summary:
        peak = _rounded(forecast_summary["peak_value"])
        peak_at = forecast_summary["peak_at"]
        lowest = _rounded(forecast_summary["quiet_value"])
        lowest_at = forecast_summary["quiet_at"]
    else:
        peak = _rounded(stats.get("peak"))
        peak_at = stats.get("peak_at") or "—"
        actual_low = _quietest_actual(payload, day)
        lowest = _rounded(actual_low["quiet_value"]) if actual_low else None
        lowest_at = actual_low["quiet_at"] if actual_low else "—"
    peak_value = "—" if peak is None else (
        f"{peak} um {peak_at}" if lang == "de" else f"{peak} at {peak_at}"
    )

    best_windows = payload.get("best_windows") or {}
    best_visible = bool(best_windows)
    best_title = "Beste Trainingszeit" if lang == "de" else "Best time to go"
    best_morning = "Vormittag" if lang == "de" else "Morning"
    best_noon = "Mittag" if lang == "de" else "Noon"
    best_evening = "Abend" if lang == "de" else "Evening"

    now_value = _num(payload.get("now"))
    window = payload.get("window") or {}
    show_now = bool(
        is_today
        and now_value is not None
        and _num(window.get("start")) is not None
        and _num(window.get("end")) is not None
        and float(window["start"]) <= now_value <= float(window["end"])
    )
    nav = NAV[lang]
    reading = _reading(lang, payload, best=forecast_summary or {}, stats=stats)

    if is_future:
        if lang == "de":
            title = f"RWTH GYM Prognose für {short_date} | Gymstats"
            description = (
                f"Prognose für das RWTH GYM am {short_date}: Höchstwert {peak_value}. "
                "Verlauf im 5-Minuten-Takt."
            )
            h1 = "Wie voll wird das RWTH GYM?"
        else:
            title = f"RWTH GYM forecast for {short_date} | Gymstats"
            description = (
                f"Expected RWTH GYM occupancy for {short_date}: peak {peak_value}. "
                "Five-minute forecast curve."
            )
            h1 = "How busy will the RWTH GYM be?"
    elif is_today:
        if lang == "de":
            title = "RWTH GYM: Aktuelle Besucherzahl und Prognose | Gymstats"
            if current_count is not None:
                description = (
                    f"Aktuell {round(current_count)} Personen im RWTH GYM in Aachen. "
                    "Live-Auslastung, Tagesverlauf und Prognose für die nächsten Stunden."
                )
            else:
                description = (
                    "Live-Auslastung des RWTH GYM in Aachen: Besucherzahlen, Tagesverlauf "
                    "und Prognose für die nächsten Stunden."
                )
            h1 = "Wie voll ist das RWTH GYM gerade?"
        else:
            title = "RWTH GYM occupancy: live count and forecast | Gymstats"
            if current_count is not None:
                description = (
                    f"{round(current_count)} people at the RWTH GYM in Aachen right now. "
                    "Live occupancy, today's curve and a forecast for the next hours."
                )
            else:
                description = (
                    "Live occupancy for the RWTH GYM in Aachen: current headcount, "
                    "day curve and a forecast for the next hours."
                )
            h1 = "How busy is the RWTH GYM right now?"
    else:
        if lang == "de":
            title = f"RWTH GYM am {short_date}: Besucherzahlen im Tagesverlauf | Gymstats"
            description = (
                f"RWTH GYM am {short_date}: Höchstwert {peak_value}. "
                "Besucherzahlen im 5-Minuten-Takt."
            )
            h1 = "Wie voll war das RWTH GYM?"
        else:
            title = f"RWTH GYM occupancy on {short_date} | Gymstats"
            description = (
                f"RWTH GYM occupancy on {short_date}: peak {peak_value}. "
                "Five-minute readings."
            )
            h1 = "How busy was the RWTH GYM?"

    if lang == "de":
        data_text = (
            "Gymstats liest die öffentliche Auslastungsanzeige des Hochschulsports der RWTH Aachen "
            "und speichert die Besucherzahlen."
        )
        opening_text = (
            "Montag bis Freitag von 07:00 bis 23:00 Uhr, am Wochenende von 10:00 bis 22:00 Uhr."
        )
        if meta.get("kind") == "model":
            method = (
                "Die Prognose basiert auf einem Gradient-Boosting-Modell für Quantile. Es nutzt "
                "aktuelle Messwerte, Wochentag und Uhrzeit, Semestertermine der RWTH, Feiertage "
                "und Wetterdaten. Die gestrichelte Linie zeigt den Median."
            )
        elif meta.get("kind") == "baseline":
            method = (
                "Die Prognose basiert derzeit auf einem saisonalen Muster aus früheren Messwerten, "
                "Semesterterminen der RWTH und Feiertagen. Sobald ein trainiertes Modell vorliegt, "
                "ersetzt es dieses Muster."
            )
        else:
            method = (
                "Die Prognose basiert auf früheren Messwerten sowie Wochentag, Uhrzeit und Feiertagen."
            )
        chart_desc = (
            f"Liniendiagramm der Besucherzahlen im RWTH GYM am {pretty_date}, "
            "von 06:00 bis Mitternacht. Die durchgezogene Linie zeigt Messwerte, die gestrichelte "
            "Linie den erwarteten Verlauf."
            + (" Die senkrechte Markierung zeigt die aktuelle Uhrzeit." if show_now else "")
        )
        no_js = "Das Diagramm benötigt JavaScript."
    else:
        data_text = (
            "Gymstats reads the public occupancy display of the RWTH Aachen Hochschulsport and stores "
            "changes."
        )
        opening_text = "Monday to Friday 07:00–23:00, weekends 10:00–22:00."
        if meta.get("kind") == "model":
            method = (
                "The forecast is a quantile gradient-boosting model. It uses recent readings, weekday "
                "and time, RWTH term dates, public holidays and weather. The dashed line is the median."
            )
        elif meta.get("kind") == "baseline":
            method = (
                "The forecast currently uses a seasonal baseline built from earlier readings, RWTH term "
                "dates and public holidays. A trained model replaces it when one is available."
            )
        else:
            method = "The forecast is built from earlier readings, weekday, time of day and holidays."
        chart_desc = (
            f"Line chart of people in the RWTH GYM on {pretty_date}, from 06:00 to midnight. "
            "The solid line shows observed readings, the dashed line the expected curve."
            + (" The vertical marker shows the current time." if show_now else "")
        )
        no_js = "The chart needs JavaScript."

    if current_count is not None:
        if lang == "de":
            faq_current = (
                f"Die letzte Messung um {current.get('at', '—')} Uhr zeigt "
                f"{round(current_count)} Personen. Die Zahlen werden einmal pro Minute aktualisiert."
            )
        else:
            faq_current = (
                f"The latest reading at {current.get('at', '—')} shows {round(current_count)} people. "
                "Our numbers are updated once per minute."
            )
    elif forecast_only and forecast_summary:
        if lang == "de":
            faq_current = (
                f"Am {pretty_date} gibt es noch keine Messwerte. Die Prognose erwartet zum "
                f"Höhepunkt um {peak_at} Uhr etwa {peak} Personen."
            )
        else:
            faq_current = (
                f"There are no readings for {pretty_date} yet. The forecast expects about "
                f"{peak} people at the peak around {peak_at}."
            )
    elif peak is not None:
        if lang == "de":
            faq_current = f"Am vollsten war es um {peak_at} Uhr mit {peak} Personen."
        else:
            faq_current = f"The day peaked at {peak} people around {peak_at}."
    else:
        faq_current = (
            "Für diesen Tag liegen keine Messwerte vor."
            if lang == "de"
            else "There are no readings for this day."
        )

    window_bits = []
    for key, label in (("morning", best_morning), ("noon", best_noon), ("evening", best_evening)):
        window = best_windows.get(key)
        if window:
            window_bits.append(f"{label} {window.get('from')}–{window.get('to')}")
    if best_visible and window_bits:
        joined = "; ".join(window_bits)
        faq_quiet = (
            f"Beste Trainingszeiten: {joined}."
            if lang == "de"
            else f"Best times: {joined}."
        )
    elif forecast_summary:
        if lang == "de":
            faq_quiet = (
                f"Laut Prognose ist es um {lowest_at} Uhr mit etwa {lowest} Personen am ruhigsten."
            )
        else:
            faq_quiet = f"The forecast is quietest around {lowest_at}, with about {lowest} people."
    elif lowest is not None:
        if lang == "de":
            faq_quiet = f"Am wenigsten los war es um {lowest_at} Uhr mit {lowest} Personen."
        else:
            faq_quiet = f"The quietest reading was {lowest} people around {lowest_at}."
    else:
        faq_quiet = (
            "Sobald genug Daten vorliegen, zeigt die Prognose eine ruhigere Phase."
            if lang == "de"
            else "Once enough data is available, the forecast highlights a quieter window."
        )

    if is_future:
        q_current = (
            f"Wie voll wird das RWTH GYM am {short_date}?"
            if lang == "de"
            else f"How busy will the RWTH GYM be on {short_date}?"
        )
        q_best = (
            f"Wann ist die beste Trainingszeit im RWTH GYM am {short_date}?"
            if lang == "de"
            else f"When is the best time to visit the RWTH GYM on {short_date}?"
        )
    elif is_today:
        q_current = (
            "Wie voll ist das RWTH GYM gerade?"
            if lang == "de"
            else "How busy is the RWTH GYM right now?"
        )
        q_best = (
            "Wann ist die beste Trainingszeit im RWTH GYM?"
            if lang == "de"
            else "When is the best time to visit the RWTH GYM?"
        )
    else:
        q_current = (
            f"Wie voll war das RWTH GYM am {short_date}?"
            if lang == "de"
            else f"How busy was the RWTH GYM on {short_date}?"
        )
        q_best = (
            f"Wann war am wenigsten los im RWTH GYM am {short_date}?"
            if lang == "de"
            else f"When was it quietest at the RWTH GYM on {short_date}?"
        )

    faq = [
        {"q": q_current, "a": faq_current},
        {"q": q_best, "a": faq_quiet},
        {
            "q": "Woher kommen die Daten?" if lang == "de" else "Where does Gymstats get its data?",
            "a": data_text,
            "link": SOURCE_URL,
            "link_label": "Hochschulsport-Auslastung" if lang == "de" else "Hochschulsport occupancy",
        },
        {
            "q": "Wie funktioniert die Prognose?" if lang == "de" else "How does the forecast work?",
            "a": method,
        },
        {
            "q": "Wann hat das RWTH GYM geöffnet?"
            if lang == "de"
            else "What are the RWTH GYM opening hours?",
            "a": opening_text,
        },
    ]

    return {
        "title": title,
        "description": description,
        "h1": h1,
        "pretty_date": pretty_date,
        "short_date": short_date,
        "reading_value": reading["value"],
        "reading_unit": reading["unit"],
        "reading_context": reading["context"],
        "reading_kind": reading["kind"],
        "best_visible": best_visible,
        "best_title": best_title,
        "best_morning": best_morning,
        "best_noon": best_noon,
        "best_evening": best_evening,
        "method": method,
        "data_text": data_text,
        "opening_text": opening_text,
        "weekdays_short": WEEKDAYS_SHORT[lang],
        "is_today": is_today,
        "is_future": is_future,
        "today_label": "heute" if lang == "de" else "today",
        "today_jump": "Heute" if lang == "de" else "Today",
        "chart_heading": "Der Tag im Detail" if lang == "de" else "The day in detail",
        "chart_desc": chart_desc,
        "legend_observed": "Gemessen" if lang == "de" else "Observed",
        "legend_forecast": "Prognose" if lang == "de" else "Forecast",
        "legend_range": "Prognosebereich" if lang == "de" else "Forecast range",
        "no_js": no_js,
        "faq_title": "FAQ",
        "faq": faq,
        "source_label": "Hochschulsport-Auslastung" if lang == "de" else "Hochschulsport occupancy",
        "gym_label": "RWTH GYM",
        "github_label": "GitHub",
        "footer_links_label": "Links",
        "footer_note": (
            "Unabhängiges Projekt, nicht mit der RWTH Aachen verbunden."
            if lang == "de"
            else "Independent project, not affiliated with RWTH Aachen."
        ),
        "footer_credit": "von the-codeboy" if lang == "de" else "by the-codeboy",
        "footer_weather": "Wetterdaten:" if lang == "de" else "Weather data:",
        "imprint_label": "Impressum" if lang == "de" else "Imprint",
        "privacy_label": "Datenschutz" if lang == "de" else "Privacy",
        "imprint_url": "/de/impressum/" if lang == "de" else "/imprint/",
        "privacy_url": "/de/datenschutz/" if lang == "de" else "/privacy/",
        "nav": nav,
        "skip_link": nav["skip"],
        "week_nav_label": nav["week"],
        "prev_week_label": nav["previous_day"],
        "next_week_label": nav["next_day"],
        "lang_switch_label": (
            "Auf Englisch wechseln" if lang == "de" else "Switch to German"
        ),
        "theme_to_dark": "Zu Dunkelmodus wechseln" if lang == "de" else "Switch to dark mode",
        "theme_to_light": "Zu Hellmodus wechseln" if lang == "de" else "Switch to light mode",
        "site_nav": nav["site"],
    }


def faq_for(lang: str, payload: dict[str, Any]) -> list[dict[str, str]]:
    return copy_for(lang, payload)["faq"]


def json_ld(
    lang: str,
    payload: dict[str, Any],
    site_url: str,
    *,
    copy: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    copy = copy or copy_for(lang, payload)
    canonical = f"{site_url}/de/" if lang == "de" else f"{site_url}/"
    language = "de" if lang == "de" else "en"
    website_id = f"{canonical}#website"
    application_id = f"{canonical}#application"
    faq_id = f"{canonical}#faq"
    return [
        {
            "@context": "https://schema.org",
            "@type": "WebSite",
            "@id": website_id,
            "url": canonical,
            "name": SITE_NAME,
            "alternateName": "RWTH GYM Auslastung" if lang == "de" else "RWTH GYM occupancy",
            "inLanguage": language,
            "description": copy["description"],
        },
        {
            "@context": "https://schema.org",
            "@type": "WebApplication",
            "@id": application_id,
            "name": "Gymstats — RWTH GYM Auslastung" if lang == "de" else "Gymstats — RWTH GYM occupancy",
            "url": canonical,
            "applicationCategory": "UtilitiesApplication",
            "operatingSystem": "Any",
            "inLanguage": language,
            "description": copy["description"],
            "author": {"@type": "Person", "name": "the-codeboy", "url": CREATOR_URL},
            "browserRequirements": "JavaScript for the interactive chart; the core content is server-rendered.",
            "offers": {"@type": "Offer", "price": "0", "priceCurrency": "EUR"},
            "isAccessibleForFree": True,
            "isPartOf": {"@id": website_id},
            "image": f"{site_url}/static/og.png",
        },
        {
            "@context": "https://schema.org",
            "@type": "FAQPage",
            "@id": faq_id,
            "url": canonical,
            "inLanguage": language,
            "isPartOf": {"@id": website_id},
            "mainEntity": [
                {
                    "@type": "Question",
                    "name": item["q"],
                    "acceptedAnswer": {"@type": "Answer", "text": item["a"]},
                }
                for item in copy["faq"]
            ],
        },
    ]


def llms_txt(payload: dict[str, Any], site_url: str) -> str:
    """A plain-text summary of the site and today's numbers for language models."""
    day = date.fromisoformat(payload["date"])
    current = payload.get("current") or {}
    stats = payload.get("stats") or {}
    meta = payload.get("forecast_meta") or {}
    best = payload.get("best_windows") or {}
    forecast = _forecast_summary(payload, day, True) or {}
    count = _count(payload)

    lines = [
        "# Gymstats",
        "",
        "Gymstats shows live occupancy and a short-term forecast for the RWTH GYM in Aachen, "
        "Germany. It reads the public Hochschulsport occupancy display once per minute.",
        "",
        "## Links",
        "",
        f"- English site: {site_url}/",
        f"- German site: {site_url}/de/",
        f"- Source data: {SOURCE_URL}",
        f"- Creator: the-codeboy — {CREATOR_URL}",
        f"- Source code: {REPO_URL}",
        "",
        f"## Today: {format_date(day, 'en')}",
        "",
    ]

    if count is not None:
        at = current.get("at")
        lines.append(f"- Current visitors: {round(count)}" + (f" (last reading {at})" if at else ""))
    else:
        lines.append("- Current visitors: no reading yet")

    if stats.get("observed"):
        peak = _rounded(stats.get("peak"))
        if peak is not None:
            lines.append(f"- Busiest so far: {peak} people at {stats.get('peak_at')}")
        average = _rounded(stats.get("average"))
        if average is not None:
            lines.append(f"- Average so far: {average} people")
        lines.append(f"- Readings today: {stats['observed']}")

    forecast_peak = _rounded(forecast.get("peak_value"))
    if forecast_peak is not None:
        lines.append(
            f"- Expected peak from now: {forecast_peak} people around {forecast.get('peak_at')}"
        )

    windows = []
    for key, label in (("morning", "Morning"), ("noon", "Noon"), ("evening", "Evening")):
        window = best.get(key)
        if window:
            windows.append(f"{label} {window.get('from')}–{window.get('to')}")
    lines.append("- Best time to go: " + ("; ".join(windows) if windows else "no forecast"))

    open_hour, close_hour = _open_hours(day)
    lines.append(f"- Opening hours: {open_hour:02d}:00–{close_hour:02d}:00")

    generated = _time_only(meta.get("generated_at"))
    if generated:
        lines.append(f"- Forecast updated: {generated}")

    now = _num(payload.get("now"))
    hourly: dict[datetime, list[tuple[float | None, float, float | None]]] = {}
    for point in payload.get("forecast") or []:
        epoch = _num(point[0]) if len(point) > 0 else None
        median = _num(point[2]) if len(point) > 2 else None
        if epoch is None or median is None:
            continue
        if now is not None and epoch <= now:
            continue
        moment = _local_moment(epoch)
        if moment is None:
            continue
        bucket = moment.replace(minute=0, second=0, microsecond=0)
        hourly.setdefault(bucket, []).append(
            (
                _num(point[1]) if len(point) > 1 else None,
                median,
                _num(point[3]) if len(point) > 3 else None,
            )
        )
    if hourly:
        lines += ["", "## Hourly forecast", ""]
        for bucket in sorted(hourly):
            samples = hourly[bucket]
            median = round(sum(item[1] for item in samples) / len(samples))
            lows = [item[0] for item in samples if item[0] is not None]
            highs = [item[2] for item in samples if item[2] is not None]
            if lows and highs:
                lines.append(
                    f"- {bucket:%H:00}: {median} people "
                    f"(range {round(sum(lows) / len(lows))}–{round(sum(highs) / len(highs))})"
                )
            else:
                lines.append(f"- {bucket:%H:00}: {median} people")

    lines += ["", "## About the data", ""]
    if meta.get("kind") == "model":
        forecast_text = (
            "The forecast is a quantile gradient-boosting model built from recent readings, "
            "weekday and time of day, RWTH term dates, public holidays and weather when available. "
            "The chart shows the median forecast. " + weather_data.ATTRIBUTION + "."
        )
    elif meta.get("kind") == "baseline":
        forecast_text = (
            "The forecast is currently a seasonal baseline built from earlier readings, "
            "RWTH term dates and public holidays; no trained model is used yet."
        )
    else:
        forecast_text = (
            "The forecast is built from earlier readings, weekday, time of day and holidays."
        )
    about = (
        "Gymstats reads the occupancy display once per minute and stores each new reading. "
        + forecast_text
    )
    first = (payload.get("range") or {}).get("first")
    if first:
        about += f" History goes back to {format_date(date.fromisoformat(first), 'en')}."
    lines.append(about)
    return "\n".join(lines) + "\n"


def sitemap(settings, lastmod: str) -> str:
    base = settings.site_url
    entries = [
        ("/", "1.0"),
        ("/de/", "0.9"),
    ]
    urls = []
    for path, priority in entries:
        url = f"{base}{path}"
        alternates = (
            f'<xhtml:link rel="alternate" hreflang="de" href="{html.escape(base + "/de/", quote=True)}"/>'
            f'<xhtml:link rel="alternate" hreflang="en" href="{html.escape(base + "/", quote=True)}"/>'
            f'<xhtml:link rel="alternate" hreflang="x-default" href="{html.escape(base + "/", quote=True)}"/>'
        )
        urls.append(
            "<url>"
            f"<loc>{html.escape(url)}</loc>"
            f"<lastmod>{html.escape(lastmod)}</lastmod>"
            "<changefreq>daily</changefreq>"
            f"<priority>{priority}</priority>"
            f"{alternates}"
            "</url>"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" '
        'xmlns:xhtml="http://www.w3.org/1999/xhtml">'
        f"{''.join(urls)}</urlset>"
    )


def robots(settings) -> str:
    return (
        "User-agent: *\n"
        "Allow: /\n"
        "Disallow: /api/\n"
        f"Sitemap: {settings.site_url}/sitemap.xml\n"
    )
