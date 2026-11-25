"""Copy, metadata and structured data for the one Gymstats page.

The template, the FAQ block and the JSON-LD all read from the same functions
so visible copy and structured data cannot drift apart.  The page exists in
German (``/``) and English (``/en/``); date-specific views keep the same
canonical URL and only change the copy around the data.
"""

from __future__ import annotations

import html
from datetime import date, datetime
from typing import Any
from zoneinfo import ZoneInfo

SITE_NAME = "Gymstats"
SITE_DESCRIPTION = "Live occupancy and forecasts for the RWTH GYM in Aachen."
SOURCE_URL = "https://buchung.hsz.rwth-aachen.de/angebote/aktueller_zeitraum/_Auslastung.html"
GYM_URL = "https://hochschulsport.rwth-aachen.de/cms/hsz/sport/sportanlagen/sportzentrum-koenigshuegel/~jpwb/rwth-gym/"
TZ = ZoneInfo("Europe/Berlin")

WEEKDAYS = {
    "en": ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"),
    "de": ("Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"),
}
WEEKDAYS_SHORT = {
    "en": ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"),
    "de": ("Mo", "Di", "Mi", "Do", "Fr", "Sa", "So"),
}

VERDICT = {
    "en": {
        "quieter": "quieter than usual",
        "typical": "about typical",
        "busier": "busier than usual",
        "closed": "outside opening hours",
    },
    "de": {
        "quieter": "ruhiger als üblich",
        "typical": "etwa wie üblich",
        "busier": "voller als üblich",
        "closed": "außerhalb der Öffnungszeiten",
    },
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
        "switch": "Deutsch",
        "switch_lang": "de",
        "skip": "Skip to content",
    },
    "de": {
        "site": "Seite",
        "week": "Woche",
        "previous_day": "Vorheriger Tag",
        "next_day": "Nächster Tag",
        "switch": "English",
        "switch_lang": "en",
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
    """RWTH GYM hours: Mon-Fri 07:00-23:00, Sat-Sun 10:00-22:00."""
    return (7, 23) if day.weekday() < 5 else (10, 22)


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


def _reading(
    lang: str,
    payload: dict[str, Any],
    *,
    best: dict[str, Any] | None = None,
    stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the one prominent reading for the current/past/future day."""
    current = payload.get("current") or {}
    stats = (payload.get("stats") or {}) if stats is None else stats
    best = {} if best is None else best
    is_today = bool(payload.get("is_today"))
    is_future = bool(payload.get("is_future"))
    count = _count(payload)
    if is_today and count is not None:
        at = current.get("at") or "—"
        if lang == "de":
            meta = f"Letzte Messung {at}"
            if current.get("stale"):
                meta += ", Messung eventuell veraltet"
            return {"kind": "current", "value": str(round(count)), "unit": "Personen im RWTH Gym", "meta": meta}
        meta = f"Last reading {at}"
        if current.get("stale"):
            meta += ", reading may be out of date"
        return {"kind": "current", "value": str(round(count)), "unit": "people in the RWTH gym", "meta": meta}

    peak = _rounded(best.get("peak_value"))
    peak_at = best.get("peak_at") or "—"
    if (is_today or is_future) and peak is not None:
        if lang == "de":
            return {
                "kind": "forecast",
                "value": str(peak),
                "unit": "Personen zur Spitze",
                "meta": f"Gegen {peak_at}",
            }
        return {
            "kind": "forecast",
            "value": str(peak),
            "unit": "people at the peak",
            "meta": f"Around {peak_at}",
        }

    observed_peak = _rounded(stats.get("peak"))
    if observed_peak is not None:
        at = stats.get("peak_at") or "—"
        if lang == "de":
            return {
                "kind": "past",
                "value": str(observed_peak),
                "unit": "Personen zur Tagesspitze",
                "meta": f"Um {at}",
            }
        return {
            "kind": "past",
            "value": str(observed_peak),
            "unit": "peak headcount",
            "meta": f"At {at}",
        }

    if lang == "de":
        return {"kind": "none", "value": "—", "unit": "keine Messwerte", "meta": "Für diesen Tag liegen keine Daten vor."}
    return {"kind": "none", "value": "—", "unit": "no readings", "meta": "There is no data for this day."}


def copy_for(lang: str, payload: dict[str, Any]) -> dict[str, Any]:
    lang = "de" if lang == "de" else "en"
    day = date.fromisoformat(payload["date"])
    pretty_date = format_date(day, lang)
    short_date = format_short_date(day, lang)
    weekday = WEEKDAYS[lang][day.weekday()]
    weekday_short = WEEKDAYS_SHORT[lang][day.weekday()]
    current = payload.get("current") or {}
    stats = payload.get("stats") or {}
    meta = payload.get("forecast_meta") or {}
    is_today = bool(payload.get("is_today"))
    is_future = bool(payload.get("is_future"))
    current_count = _count(payload)
    observed_peak = _rounded(stats.get("peak"))
    observed_at = stats.get("peak_at") or "—"
    actual_low = _quietest_actual(payload, day)
    forecast_summary = _forecast_summary(payload, day, is_today) if (is_today or is_future) else None
    forecast_only = bool(forecast_summary) and (
        is_future or (is_today and current_count is None)
    )
    if forecast_only and forecast_summary:
        peak = _rounded(forecast_summary["peak_value"])
        peak_at = forecast_summary["peak_at"]
        lowest = _rounded(forecast_summary["quiet_value"])
        lowest_at = forecast_summary["quiet_at"]
        peak_label = "Hoch" if lang == "de" else "Peak"
        low_label = "Prognose-Tief" if lang == "de" else "Forecast low"
    else:
        peak = observed_peak
        peak_at = observed_at
        lowest = _rounded(actual_low["quiet_value"]) if actual_low else None
        lowest_at = actual_low["quiet_at"] if actual_low else "—"
        peak_label = ("Tageshoch" if is_today else "Hoch") if lang == "de" else ("Peak today" if is_today else "Peak")
        low_label = ("Tagestief" if is_today else "Tief") if lang == "de" else ("Lowest today" if is_today else "Lowest")
    if peak is None:
        peak_value = "—"
        peak_count = "—"
    else:
        peak_value = f"{peak} um {peak_at}" if lang == "de" else f"{peak} at {peak_at}"
        peak_count = f"{peak} Personen" if lang == "de" else f"{peak} people"
    if lowest is None:
        low_value = "—"
        low_count = "—"
    else:
        low_value = f"{lowest} um {lowest_at}" if lang == "de" else f"{lowest} at {lowest_at}"
        low_count = f"{lowest} Personen" if lang == "de" else f"{lowest} people"

    best_windows = payload.get("best_windows") or {}
    best_visible = bool(best_windows)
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
                f"Prognose für das RWTH GYM am {short_date}: Spitze {peak_value}, "
                f"Tief {low_value}. Verlauf im 5-Minuten-Takt."
            )
            h1 = "Wie voll wird das RWTH GYM?"
            lede = (
                "Eine Prognose aus früheren Messwerten, RWTH-Semesterterminen, Feiertagen und Wetter. "
                "Die gestrichelte Linie zeigt den erwarteten Verlauf."
            )
        else:
            title = f"RWTH GYM forecast for {short_date} | Gymstats"
            description = (
                f"Expected RWTH GYM occupancy for {short_date}: peak {peak_value}, "
                f"low {low_value}. Five-minute forecast curve."
            )
            h1 = "How busy will the RWTH GYM be?"
            lede = (
                "A forecast built from earlier readings, RWTH term dates, public holidays and weather. "
                "The dashed line shows the expected curve."
            )
    elif is_today:
        if lang == "de":
            title = "RWTH GYM Auslastung: Live-Besucherzahl und Prognose | Gymstats"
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
            lede = (
                "Live-Besucherzahl aus der Anzeige des Hochschulsports, jede Minute abgerufen. "
                "Die gestrichelte Linie prognostiziert den Rest des Tages."
            )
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
            lede = (
                "Live headcount from the Hochschulsport display, checked every minute. "
                "The dashed line forecasts the rest of the day."
            )
    else:
        if lang == "de":
            title = f"RWTH GYM Auslastung am {short_date} | Gymstats"
            description = (
                f"RWTH GYM Auslastung am {short_date}: Spitze {peak_value}, Tief {low_value}. "
                "Messwerte im 5-Minuten-Takt."
            )
            h1 = "Wie voll war das RWTH GYM?"
            lede = "Messwerte aus der Anzeige des Hochschulsports für diesen Tag, im 5-Minuten-Takt."
        else:
            title = f"RWTH GYM occupancy on {short_date} | Gymstats"
            description = (
                f"RWTH GYM occupancy on {short_date}: peak {peak_value}, low {low_value}. "
                "Five-minute readings."
            )
            h1 = "How busy was the RWTH GYM?"
            lede = "Readings from the Hochschulsport display for this day, in five-minute steps."

    if lang == "de":
        data_text = (
            "Gymstats liest die öffentliche Auslastungsanzeige des Hochschulsports der RWTH Aachen "
            "und speichert Änderungen."
        )
        opening_text = "Montag bis Freitag 07:00–23:00 Uhr, am Wochenende 10:00–22:00 Uhr."
        if meta.get("kind") == "model":
            method = (
                "Die Prognose ist ein Quantil-Gradient-Boosting-Modell. Sie nutzt aktuelle Messwerte, "
                "Wochentag und Uhrzeit, RWTH-Semestertermine, Feiertage und Wetter. "
                "Die gestrichelte Linie ist der Median."
            )
        elif meta.get("kind") == "baseline":
            method = (
                "Die Prognose nutzt derzeit eine saisonale Basis aus früheren Messwerten, "
                "RWTH-Semesterterminen und Feiertagen. Sobald ein trainiertes Modell vorliegt, "
                "ersetzt es die Basis."
            )
        else:
            method = "Die Prognose entsteht aus früheren Messwerten, Wochentag, Uhrzeit und Feiertagen."
        chart_desc = (
            f"Liniendiagramm der Personen im RWTH GYM am {pretty_date}, von 06:00 bis Mitternacht. "
            "Die durchgezogene Linie zeigt Messwerte, die gestrichelte Linie den erwarteten Verlauf."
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
                f"Die letzte Messung um {current.get('at', '—')} zeigt {round(current_count)} Personen. "
                "Unsere Zahlen werden einmal pro Minute aktualisiert."
            )
        else:
            faq_current = (
                f"The latest reading at {current.get('at', '—')} shows {round(current_count)} people. "
                "Our numbers are updated once per minute."
            )
    elif forecast_only and forecast_summary:
        if lang == "de":
            faq_current = (
                f"Für {pretty_date} gibt es noch keine Messwerte. Die Prognose erwartet zur Spitze "
                f"etwa {peak} Personen gegen {peak_at}."
            )
        else:
            faq_current = (
                f"There are no readings for {pretty_date} yet. The forecast expects about "
                f"{peak} people at the peak around {peak_at}."
            )
    elif peak is not None:
        if lang == "de":
            faq_current = f"Die Tagesspitze lag bei {peak} Personen gegen {peak_at}."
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
            f"Beste Zeiten: {joined}."
            if lang == "de"
            else f"Best times: {joined}."
        )
    elif forecast_summary:
        if lang == "de":
            faq_quiet = f"Die Prognose ist um {lowest_at} mit etwa {lowest} Personen am ruhigsten."
        else:
            faq_quiet = f"The forecast is quietest around {lowest_at}, with about {lowest} people."
    elif lowest is not None:
        if lang == "de":
            faq_quiet = f"Der ruhigste Messwert lag bei {lowest} Personen um {lowest_at}."
        else:
            faq_quiet = f"The quietest reading was {lowest} people around {lowest_at}."
    else:
        faq_quiet = (
            "Sobald genug Daten vorliegen, zeigt die Prognose ein ruhigeres Zeitfenster."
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
            f"Wann ist die beste Zeit für einen Besuch im RWTH GYM am {short_date}?"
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
            "Wann ist die beste Zeit für einen Besuch im RWTH GYM?"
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
            f"Wann war die beste Zeit für einen Besuch im RWTH GYM am {short_date}?"
            if lang == "de"
            else f"When was the best time to visit the RWTH GYM on {short_date}?"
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
        "lang": lang,
        "title": title,
        "description": description,
        "h1": h1,
        "lede": lede,
        "pretty_date": pretty_date,
        "short_date": short_date,
        "weekday": weekday,
        "weekday_short": weekday_short,
        "reading": reading,
        "reading_value": reading["value"],
        "reading_unit": reading["unit"],
        "reading_meta": reading["meta"],
        "reading_kind": reading["kind"],
        "peak_label": peak_label,
        "peak_value": peak_value,
        "peak_time": peak_at,
        "peak_count": peak_count,
        "low_label": low_label,
        "low_value": low_value,
        "low_time": lowest_at,
        "low_count": low_count,
        "best_visible": best_visible,
        "best_morning": best_morning,
        "best_noon": best_noon,
        "best_evening": best_evening,
        "method": method,
        "data_text": data_text,
        "opening_text": opening_text,
        "verdict": VERDICT[lang].get(current.get("verdict", "typical"), VERDICT[lang]["typical"]),
        "weekdays": WEEKDAYS[lang],
        "weekdays_short": WEEKDAYS_SHORT[lang],
        "current_count": None if current_count is None else round(current_count),
        "current_at": current.get("at"),
        "is_today": is_today,
        "is_future": is_future,
        "forecast_meta": meta,
        "today_label": "heute" if lang == "de" else "today",
        "today_jump": "Heute" if lang == "de" else "Today",
        "chart_heading": "Der Tag im Detail" if lang == "de" else "The day in detail",
        "chart_desc": chart_desc,
        "legend_observed": "Gemessen" if lang == "de" else "Observed",
        "legend_forecast": "Prognose" if lang == "de" else "Forecast",
        "empty_chart": "Keine Messwerte für diesen Tag." if lang == "de" else "No readings for this day.",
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
        "site_context": "RWTH GYM, Aachen",
        "nav": nav,
        "skip_link": nav["skip"],
        "week_nav_label": nav["week"],
        "prev_week_label": nav["previous_day"],
        "next_week_label": nav["next_day"],
        "lang_switch": nav["switch"],
        "lang_switch_lang": nav["switch_lang"],
        "theme_dark": "Dunkel" if lang == "de" else "Dark",
        "theme_light": "Hell" if lang == "de" else "Light",
        "theme_toggle": "Dunkelmodus umschalten" if lang == "de" else "Toggle dark mode",
        "site_nav": nav["site"],
    }


def faq_for(lang: str, payload: dict[str, Any]) -> list[dict[str, str]]:
    return copy_for(lang, payload)["faq"]


def json_ld(lang: str, payload: dict[str, Any], site_url: str) -> list[dict[str, Any]]:
    copy = copy_for(lang, payload)
    canonical = f"{site_url}/" if lang == "de" else f"{site_url}/en/"
    language = "de" if lang == "de" else "en"
    website_id = f"{site_url}/#website"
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


def sitemap(settings, lastmod: str) -> str:
    base = settings.site_url
    entries = [
        ("/", "1.0"),
        ("/en/", "0.9"),
    ]
    urls = []
    for path, priority in entries:
        url = f"{base}{path}"
        alternates = (
            f'<xhtml:link rel="alternate" hreflang="de" href="{html.escape(base + "/", quote=True)}"/>'
            f'<xhtml:link rel="alternate" hreflang="en" href="{html.escape(base + "/en/", quote=True)}"/>'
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
