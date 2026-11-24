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
        "about": "About",
        "data": "Data",
        "week": "Week",
        "previous_week": "Previous week",
        "next_week": "Next week",
        "switch": "Deutsch",
        "switch_lang": "de",
        "skip": "Skip to content",
    },
    "de": {
        "site": "Seite",
        "about": "Über",
        "data": "Daten",
        "week": "Woche",
        "previous_week": "Vorherige Woche",
        "next_week": "Nächste Woche",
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


def _week_label(start: date, end: date, lang: str) -> str:
    start_month = MONTHS[lang][start.month - 1]
    end_month = MONTHS[lang][end.month - 1]
    if lang == "de":
        if start.year == end.year and start.month == end.month:
            return f"{start.day}.–{end.day}. {start_month} {start.year}"
        if start.year == end.year:
            return f"{start.day}. {start_month} – {end.day}. {end_month} {start.year}"
        return f"{start.day}. {start_month} {start.year} – {end.day}. {end_month} {end.year}"
    if start.year == end.year and start.month == end.month:
        return f"{start.day}–{end.day} {start_month} {start.year}"
    if start.year == end.year:
        return f"{start.day} {start_month} – {end.day} {end_month} {start.year}"
    return f"{start.day} {start_month} {start.year} – {end.day} {end_month} {end.year}"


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


def _quietest_actual(payload: dict[str, Any], day: date) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    for entry in payload.get("actual") or []:
        epoch = entry[0] if len(entry) > 0 else None
        value = _num(entry[1]) if len(entry) > 1 else None
        if value is None or not _inside_open_hours(epoch, day):
            continue
        if best is None or value < best["quiet_value"]:
            moment = _local_moment(epoch)
            best = {
                "quiet_at": moment.strftime("%H:%M") if moment else "—",
                "quiet_value": value,
            }
    return best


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
    quiet = min(points, key=lambda point: point[1])
    peak = max(points, key=lambda point: point[1])
    quiet_moment = _local_moment(quiet[0])
    peak_moment = _local_moment(peak[0])
    return {
        "quiet_at": quiet_moment.strftime("%H:%M") if quiet_moment else "—",
        "quiet_value": quiet[1],
        "peak_at": peak_moment.strftime("%H:%M") if peak_moment else "—",
        "peak_value": peak[1],
        "average": sum(point[1] for point in points) / len(points),
        "points": len(points),
    }


def _percentile_line(lang: str, current: dict[str, Any], weekday: str) -> str:
    verdict = current.get("verdict") or "typical"
    percentile = _rounded(current.get("percentile"))
    if verdict == "closed":
        return VERDICT[lang]["closed"]
    if percentile is None:
        return VERDICT[lang].get(verdict, VERDICT[lang]["typical"])
    if verdict == "busier":
        if lang == "de":
            return f"voller als {percentile} % der letzten Messwerte am {weekday} um diese Zeit"
        return f"busier than {percentile}% of recent {weekday} readings at this time"
    if verdict == "quieter":
        if lang == "de":
            return f"ruhiger als {100 - percentile} % der letzten Messwerte am {weekday} um diese Zeit"
        return f"quieter than {100 - percentile}% of recent {weekday} readings at this time"
    if lang == "de":
        return f"etwa wie üblich am {weekday} um diese Zeit"
    return f"about typical for a {weekday} at this time"


def _best_sentence(lang: str, best: dict[str, Any], *, past: bool) -> str:
    value = _rounded(best.get("quiet_value"))
    at = best.get("quiet_at") or "—"
    if past:
        if lang == "de":
            return f"Der ruhigste Messwert lag bei {value} Personen um {at}."
        return f"The quietest reading was {value} people around {at}."
    if lang == "de":
        return f"{at}, etwa {value} Personen"
    return f"{at}, about {value} people"


def _reading(
    lang: str,
    payload: dict[str, Any],
    *,
    weekday: str,
    best: dict[str, Any] | None = None,
    stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the one prominent reading for the current/past/future day."""
    current = payload.get("current") or {}
    stats = (payload.get("stats") or {}) if stats is None else stats
    best = (payload.get("best_time") or {}) if best is None else best
    is_today = bool(payload.get("is_today"))
    is_future = bool(payload.get("is_future"))
    count = _count(payload)
    if is_today and count is not None:
        at = current.get("at") or "—"
        line = _percentile_line(lang, current, weekday)
        if current.get("stale"):
            line += " · Messung eventuell veraltet" if lang == "de" else " · reading may be out of date"
        if lang == "de":
            return {
                "kind": "current",
                "value": str(round(count)),
                "unit": "Personen im Gym",
                "meta": f"Letzte Messung {at} · {line}",
            }
        return {
            "kind": "current",
            "value": str(round(count)),
            "unit": "people in the gym",
            "meta": f"Last reading {at} · {line}",
        }

    peak = _rounded(best.get("peak_value"))
    peak_at = best.get("peak_at") or "—"
    if (is_today or is_future) and peak is not None:
        if lang == "de":
            return {
                "kind": "forecast",
                "value": str(peak),
                "unit": "Personen zur erwarteten Spitze",
                "meta": f"Gegen {peak_at} · Prognose",
            }
        return {
            "kind": "forecast",
            "value": str(peak),
            "unit": "people at the forecast peak",
            "meta": f"Around {peak_at} · forecast",
        }

    observed_peak = _rounded(stats.get("peak"))
    average = _rounded(stats.get("average"))
    if observed_peak is not None:
        at = stats.get("peak_at") or "—"
        if lang == "de":
            meta = f"Um {at}"
            if average is not None:
                meta += f" · Durchschnitt {average} Personen"
            return {
                "kind": "past",
                "value": str(observed_peak),
                "unit": "Personen zur Tagesspitze",
                "meta": meta,
            }
        meta = f"At {at}"
        if average is not None:
            meta += f" · average {average} people"
        return {
            "kind": "past",
            "value": str(observed_peak),
            "unit": "peak headcount",
            "meta": meta,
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
    raw_best = payload.get("best_time") or {}
    last_week = payload.get("last_week") or {}
    meta = payload.get("forecast_meta") or {}
    forecast = payload.get("forecast") or []
    is_today = bool(payload.get("is_today"))
    is_future = bool(payload.get("is_future"))
    current_count = _count(payload)
    observed_peak = _rounded(stats.get("peak"))
    observed_average = _rounded(stats.get("average"))
    observed_at = stats.get("peak_at") or "—"
    actual_quiet = _quietest_actual(payload, day)
    forecast_summary = _forecast_summary(payload, day, is_today) if (is_today or is_future) else None
    forecast_only = bool(forecast_summary) and (
        is_future or (is_today and current_count is None)
    )
    has_forecast = bool(forecast)
    if forecast_only and forecast_summary:
        peak = _rounded(forecast_summary["peak_value"])
        peak_at = forecast_summary["peak_at"]
        average = _rounded(forecast_summary["average"])
        average_label = "Prognose-Durchschnitt" if lang == "de" else "Forecast average"
    else:
        peak = observed_peak
        peak_at = observed_at
        average = observed_average
        average_label = "Durchschnitt" if lang == "de" else "Average"
    if forecast_only and forecast_summary:
        quietest = _rounded(forecast_summary["quiet_value"])
        quietest_at = forecast_summary["quiet_at"]
        quiet_label = "Ruhigste Prognose" if lang == "de" else "Quietest forecast"
    else:
        quietest = _rounded(actual_quiet["quiet_value"]) if actual_quiet else None
        quietest_at = actual_quiet["quiet_at"] if actual_quiet else "—"
        quiet_label = "Ruhigster Wert" if lang == "de" else "Quietest reading"
    display_best = None
    if raw_best and (is_today or is_future) and forecast_summary:
        display_best = dict(raw_best)
        display_best.update(
            {
                "quiet_at": forecast_summary["quiet_at"],
                "quiet_value": forecast_summary["quiet_value"],
                "peak_at": forecast_summary["peak_at"],
                "peak_value": forecast_summary["peak_value"],
            }
        )
    best = display_best or {}
    best_peak = _rounded(best.get("peak_value")) if best else None
    best_quiet = _rounded(best.get("quiet_value")) if best else None
    observed = _rounded(stats.get("observed")) or 0
    coverage = _num(stats.get("coverage"))
    now_value = _num(payload.get("now"))
    window = payload.get("window") or {}
    show_now = bool(
        is_today
        and now_value is not None
        and _num(window.get("start")) is not None
        and _num(window.get("end")) is not None
        and float(window["start"]) <= now_value <= float(window["end"])
    )
    week_start = date.fromisoformat(payload["week"]["start"])
    week_end = date.fromisoformat(payload["week"]["end"])
    forecast_time = _time_only(meta.get("generated_at"))
    kind = str(meta.get("kind") or ("model" if has_forecast else "none"))
    nav = NAV[lang]
    reading = _reading(lang, payload, weekday=weekday, best=best, stats=stats)
    week_day_labels = {}
    for item in payload["week"]["days"]:
        item_day = date.fromisoformat(item["date"])
        label = format_date(item_day, lang)
        if item.get("is_today"):
            label += ", heute" if lang == "de" else ", today"
        week_day_labels[item["date"]] = label

    if is_future:
        if lang == "de":
            title = f"RWTH GYM Prognose für {short_date} | Gymstats"
            if reading["value"] != "—":
                description = (
                    f"Prognose für das RWTH GYM am {short_date}: etwa {reading['value']} Personen "
                    "zur erwarteten Spitze. 80-%-Band und Verlauf im 5-Minuten-Takt."
                )
            else:
                description = (
                    f"Prognose für das RWTH GYM am {short_date}: Verlauf im 5-Minuten-Takt "
                    "und 80-%-Band, sobald genug Daten vorliegen."
                )
            h1 = "Wie voll wird das RWTH GYM?"
            lede = (
                "Eine Prognose aus früheren Messwerten, RWTH-Semesterterminen, Feiertagen und Wetter. "
                "Die gestrichelte Linie ist der Median, das Band zeigt die 80-%-Spanne."
            )
        else:
            title = f"RWTH GYM forecast for {short_date} | Gymstats"
            if reading["value"] != "—":
                description = (
                    f"Expected RWTH GYM occupancy for {short_date}: about {reading['value']} people "
                    "at the forecast peak. Five-minute curve and 80% range."
                )
            else:
                description = (
                    f"RWTH GYM forecast for {short_date}: five-minute curve and 80% range, "
                    "as soon as enough data is available."
                )
            h1 = "How busy will the RWTH GYM be?"
            lede = (
                "A forecast built from earlier readings, RWTH term dates, public holidays and weather. "
                "The dashed line is the median; the shaded band is the 80% range."
            )
    elif is_today:
        if lang == "de":
            title = "RWTH GYM Auslastung: Live-Besucherzahl und Prognose | Gymstats"
            if current_count is not None:
                description = (
                    f"Aktuell {round(current_count)} Personen im RWTH GYM in Aachen. "
                    "Live-Auslastung, Tagesverlauf und 80-%-Prognose für die nächsten Stunden."
                )
            else:
                description = (
                    "Live-Auslastung des RWTH GYM in Aachen: Besucherzahlen, Tagesverlauf "
                    "und Prognose für die nächsten Stunden."
                )
            h1 = "Wie voll ist das RWTH GYM gerade?"
            lede = (
                "Live-Besucherzahl aus der Anzeige des Hochschulsports, jede Minute abgerufen. "
                "Die gestrichelte Linie prognostiziert den Rest des Tages, das Band zeigt die 80-%-Spanne."
            )
        else:
            title = "RWTH GYM occupancy: live count and forecast | Gymstats"
            if current_count is not None:
                description = (
                    f"{round(current_count)} people at the RWTH GYM in Aachen right now. "
                    "Live occupancy, today's curve and an 80% forecast for the next hours."
                )
            else:
                description = (
                    "Live occupancy for the RWTH GYM in Aachen: current headcount, "
                    "day curve and a forecast for the next hours."
                )
            h1 = "How busy is the RWTH GYM right now?"
            lede = (
                "Live headcount from the Hochschulsport display, checked every minute. "
                "The dashed line forecasts the rest of the day; the shaded band is the 80% range."
            )
    else:
        peak_text = str(peak) if peak is not None else "—"
        average_text = str(average) if average is not None else "—"
        if lang == "de":
            title = f"RWTH GYM Auslastung am {short_date} | Gymstats"
            description = (
                f"RWTH GYM Auslastung am {short_date}: Spitze {peak_text} um {peak_at}, "
                f"Durchschnitt {average_text}. Messwerte im 5-Minuten-Takt."
            )
            h1 = "Wie voll war das RWTH GYM?"
            lede = (
                "Messwerte aus der Anzeige des Hochschulsports für diesen Tag, im 5-Minuten-Takt. "
                "Die Tabelle weiter unten enthält dieselben Daten im Halbstundentakt."
            )
        else:
            title = f"RWTH GYM occupancy on {short_date} | Gymstats"
            description = (
                f"RWTH GYM occupancy on {short_date}: peak {peak_text} at {peak_at}, "
                f"average {average_text}. Five-minute readings."
            )
            h1 = "How busy was the RWTH GYM?"
            lede = (
                "Readings from the Hochschulsport display for this day, in five-minute steps. "
                "The half-hourly table below has the same data."
            )

    if lang == "de":
        data_text = (
            "Gymstats liest die öffentliche Auslastungsanzeige des Hochschulsports der RWTH Aachen "
            "und speichert Änderungen. Das Projekt ist unabhängig und kein offizielles Angebot der RWTH."
        )
        opening_text = (
            "Montag bis Freitag 07:00–23:00 Uhr, am Wochenende 10:00–22:00 Uhr. "
            "Der Sensor meldet gelegentlich noch Werte nach Schluss."
        )
        if kind == "model":
            method = (
                "Die Prognose ist ein Quantil-Gradient-Boosting-Modell. Sie nutzt aktuelle Messwerte, "
                "Wochentag und Uhrzeit, RWTH-Semestertermine, Feiertage und Wetter. Das Band ist das "
                "80-%-Prognoseintervall, die gestrichelte Linie der Median."
            )
        elif kind == "baseline":
            method = (
                "Die Prognose nutzt derzeit eine saisonale Basis aus früheren Messwerten, "
                "RWTH-Semesterterminen und Feiertagen. Das Band ist eine 80-%-Spanne; sobald ein "
                "trainiertes Modell vorliegt, ersetzt es die Basis."
            )
        else:
            method = (
                "Die Prognose entsteht aus früheren Messwerten, Wochentag, Uhrzeit, "
                "RWTH-Semesterterminen, Feiertagen und Wetter. Das Band zeigt die 80-%-Spanne."
            )
        peak_label = (
            "Prognose-Hoch"
            if forecast_only
            else "Tageshoch"
            if is_today
            else "Hoch"
        )
        peak_value = f"{peak} um {peak_at}" if peak is not None else "—"
        average_value = f"{average}" if average is not None else "—"
        last_week_value = f"{_rounded(last_week.get('average'))}" if last_week.get("average") is not None else "—"
        quiet_value = f"{quietest_at} · {quietest}" if quietest is not None else "—"
        stats_note = ""
        if observed:
            note = f"{observed} Messwerte"
            if coverage is not None:
                note += f" · {round(coverage * 100)} % des Tages abgedeckt"
            stats_note = note
        if kind == "model" and forecast_time:
            forecast_note = f"Modellprognose, erstellt um {forecast_time}."
        elif kind == "baseline" and forecast_time:
            forecast_note = f"Saisonale Basisprognose, erstellt um {forecast_time}."
        elif has_forecast:
            forecast_note = "Prognose aus aktuellen Daten."
        else:
            forecast_note = ""
        chart_summary = ""
        if forecast_only and peak is not None:
            chart_summary = (
                f"Die Prognose erreicht etwa {peak} Personen gegen {peak_at} und ist gegen "
                f"{best.get('quiet_at', '—')} mit etwa {best_quiet if best_quiet is not None else '—'} Personen am ruhigsten."
            )
        elif peak is not None:
            chart_summary = (
                f"Die Tagesspitze lag bei {peak} Personen gegen {peak_at}, der Durchschnitt bei "
                f"{average if average is not None else '—'}."
            )
        if has_forecast:
            chart_desc = (
                f"Liniendiagramm der Personen im RWTH GYM am {pretty_date}, von 06:00 bis Mitternacht. "
                f"{chart_summary} Die durchgezogene Linie zeigt Messwerte, die gestrichelte Linie den "
                "Prognosemedian und das schattierte Band die 80-%-Spanne. "
                + (
                    "Die senkrechte Markierung zeigt die aktuelle Uhrzeit. "
                    if show_now
                    else ""
                )
                + "Mit den Pfeiltasten links und rechts lassen sich Werte auswählen; "
                "die Tabelle weiter unten enthält dieselben Daten."
            )
        else:
            chart_desc = (
                f"Liniendiagramm der Personen im RWTH GYM am {pretty_date}, von 06:00 bis Mitternacht. "
                f"{chart_summary} Die durchgezogene Linie zeigt die Messwerte. "
                "Die Tabelle weiter unten enthält dieselben Daten."
            )
    else:
        data_text = (
            "Gymstats reads the public occupancy display of the RWTH Aachen Hochschulsport and stores "
            "changes. It is an independent project, not an official RWTH service."
        )
        opening_text = (
            "Monday to Friday 07:00–23:00, weekends 10:00–22:00. "
            "The sensor occasionally reports readings just after closing."
        )
        if kind == "model":
            method = (
                "The forecast is a quantile gradient-boosting model. It uses recent readings, weekday "
                "and time, RWTH term dates, public holidays and weather. The band is the 80% prediction "
                "interval; the dashed line is the median."
            )
        elif kind == "baseline":
            method = (
                "The forecast currently uses a seasonal baseline built from earlier readings, RWTH term "
                "dates and public holidays. The band is an 80% range; a trained model replaces it when "
                "one is available."
            )
        else:
            method = (
                "The forecast is built from earlier readings, weekday, time of day, RWTH term dates, "
                "public holidays and weather. The band is the 80% range."
            )
        peak_label = "Forecast peak" if forecast_only else ("Peak today" if is_today else "Peak")
        peak_value = f"{peak} at {peak_at}" if peak is not None else "—"
        average_value = f"{average}" if average is not None else "—"
        last_week_value = f"{_rounded(last_week.get('average'))}" if last_week.get("average") is not None else "—"
        quiet_value = f"{quietest_at} · {quietest}" if quietest is not None else "—"
        stats_note = ""
        if observed:
            note = f"{observed} readings"
            if coverage is not None:
                note += f" · {round(coverage * 100)}% of the day covered"
            stats_note = note
        if kind == "model" and forecast_time:
            forecast_note = f"Model forecast generated at {forecast_time}."
        elif kind == "baseline" and forecast_time:
            forecast_note = f"Seasonal baseline generated at {forecast_time}."
        elif has_forecast:
            forecast_note = "Forecast generated from recent data."
        else:
            forecast_note = ""
        chart_summary = ""
        if forecast_only and peak is not None:
            chart_summary = (
                f"The forecast peaks at about {peak} people around {peak_at} and is quietest around "
                f"{best.get('quiet_at', '—')} with about {best_quiet if best_quiet is not None else '—'} people."
            )
        elif peak is not None:
            chart_summary = (
                f"The day peaked at {peak} people around {peak_at}, with an average of "
                f"{average if average is not None else '—'}."
            )
        if has_forecast:
            chart_desc = (
                f"Line chart of people in the RWTH GYM on {pretty_date}, from 06:00 to midnight. "
                f"{chart_summary} The solid line shows observed readings, the dashed line the forecast "
                "median, and the shaded band the 80% range. "
                + (
                    "The vertical marker shows the current time. "
                    if show_now
                    else ""
                )
                + "Use the left and right arrow keys to inspect values; the half-hourly table below "
                "has the same data."
            )
        else:
            chart_desc = (
                f"Line chart of people in the RWTH GYM on {pretty_date}, from 06:00 to midnight. "
                f"{chart_summary} The solid line shows observed readings. "
                "The half-hourly table below has the same data."
            )

    faq_current = ""
    if current_count is not None:
        if lang == "de":
            faq_current = (
                f"Die letzte Messung um {current.get('at', '—')} zeigt {round(current_count)} Personen. "
                "Die Anzeige wird jede Minute abgerufen."
            )
        else:
            faq_current = (
                f"The latest reading at {current.get('at', '—')} shows {round(current_count)} people. "
                "The display is checked every minute."
            )
    elif forecast_only and best:
        if lang == "de":
            faq_current = (
                f"Für {pretty_date} gibt es noch keine Messwerte. Die Prognose erwartet zur Spitze "
                f"etwa {best_peak if best_peak is not None else '—'} Personen gegen {best.get('peak_at')}."
            )
        else:
            faq_current = (
                f"There are no readings for {pretty_date} yet. The forecast expects about "
                f"{best_peak if best_peak is not None else '—'} people at the peak around {best.get('peak_at')}."
            )
    elif peak is not None:
        if lang == "de":
            faq_current = (
                f"Die Tagesspitze lag bei {peak} Personen gegen {peak_at}; "
                f"der Durchschnitt bei {average if average is not None else '—'}."
            )
        else:
            faq_current = (
                f"The day peaked at {peak} people around {peak_at}, with an average of "
                f"{average if average is not None else '—'}."
            )
    else:
        faq_current = "Für diesen Tag liegen keine Messwerte vor." if lang == "de" else "There are no readings for this day."

    if best:
        if is_future:
            faq_quiet = (
                f"Die Prognose sieht den ruhigsten Zeitpunkt um {best.get('quiet_at')} mit etwa "
                f"{best_quiet if best_quiet is not None else '—'} Personen."
                if lang == "de"
                else f"The forecast is quietest around {best.get('quiet_at')}, with about {best_quiet if best_quiet is not None else '—'} people."
            )
        else:
            faq_quiet = (
                f"Die Prognose sieht den ruhigsten verbleibenden Zeitpunkt um {best.get('quiet_at')} "
                f"mit etwa {best_quiet if best_quiet is not None else '—'} Personen."
                if lang == "de"
                else f"The forecast is quietest around {best.get('quiet_at')}, with about {best_quiet if best_quiet is not None else '—'} people remaining today."
            )
    elif quietest is not None:
        if lang == "de":
            faq_quiet = f"Der ruhigste Messwert lag bei {quietest} Personen um {quietest_at}."
        else:
            faq_quiet = f"The quietest reading was {quietest} people around {quietest_at}."
    else:
        faq_quiet = (
            "Sobald genug Daten vorliegen, zeigt die Prognose ein ruhigeres Zeitfenster."
            if lang == "de"
            else "Once enough data is available, the forecast highlights a quieter window."
        )

    faq = [
        {
            "q": "Wie voll ist das RWTH GYM gerade?" if lang == "de" else "How busy is the RWTH GYM right now?",
            "a": faq_current,
        },
        {
            "q": "Wann ist es im RWTH GYM am ruhigsten?" if lang == "de" else "When is the quietest time to visit the RWTH GYM?",
            "a": faq_quiet,
        },
        {
            "q": "Woher kommen die Daten?" if lang == "de" else "Where does Gymstats get its data?",
            "a": data_text,
        },
        {
            "q": "Wie funktioniert die Prognose?" if lang == "de" else "How does the forecast work?",
            "a": method,
        },
        {
            "q": "Wann hat das RWTH GYM geöffnet?" if lang == "de" else "What are the RWTH GYM opening hours?",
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
        "status_prefix": reading["unit"],
        "reading": reading,
        "reading_value": reading["value"],
        "reading_unit": reading["unit"],
        "reading_meta": reading["meta"],
        "reading_kind": reading["kind"],
        "updated_label": "Letzte Messung" if lang == "de" else "Last reading",
        "peak_label": peak_label,
        "peak_value": peak_value,
        "average_label": average_label,
        "average_value": average_value,
        "last_week_label": f"Letzten {weekday}" if lang == "de" else f"Last {weekday}",
        "last_week_value": last_week_value,
        "quiet_label": quiet_label,
        "quiet_value": quiet_value,
        "best_label": "Ruhigste Prognose" if lang == "de" else "Quietest forecast",
        "best_text": _best_sentence(lang, best, past=not (is_today or is_future)) if best else "",
        "best_visible": bool(best) and (is_today or is_future),
        "stats_note": stats_note,
        "forecast_note": forecast_note,
        "method": method,
        "data_text": data_text,
        "opening_text": opening_text,
        "verdict": VERDICT[lang].get(current.get("verdict", "typical"), VERDICT[lang]["typical"]),
        "weekdays": WEEKDAYS[lang],
        "weekdays_short": WEEKDAYS_SHORT[lang],
        "current_count": None if current_count is None else round(current_count),
        "current_at": current.get("at"),
        "percentile": current.get("percentile"),
        "is_today": is_today,
        "is_future": is_future,
        "forecast_meta": meta,
        "week_label": _week_label(week_start, week_end, lang),
        "week_day_labels": week_day_labels,
        "chart_heading": "Der Tag im Detail" if lang == "de" else "The day in detail",
        "chart_desc": chart_desc,
        "chart_hint": (
            "Tippen oder mit ← und → einen Wert auswählen."
            if lang == "de"
            else "Tap the chart, or use ← and → to inspect a reading."
        ),
        "legend_observed": "Gemessen" if lang == "de" else "Observed",
        "legend_forecast": "Prognose (Median)" if lang == "de" else "Forecast median",
        "legend_band": "80-%-Band" if lang == "de" else "80% range",
        "empty_chart": "Keine Messwerte für diesen Tag." if lang == "de" else "No readings for this day.",
        "no_js": (
            "Das Diagramm benötigt JavaScript. Die Tabelle weiter unten enthält dieselben Daten."
            if lang == "de"
            else "The chart needs JavaScript. The half-hourly table below has the same data."
        ),
        "about_title": "Über die Daten" if lang == "de" else "About the data",
        "source_heading": "Quelle" if lang == "de" else "Source",
        "forecast_heading": "Prognose" if lang == "de" else "Forecast",
        "hours_heading": "Öffnungszeiten" if lang == "de" else "Opening hours",
        "data_title": "Messwerte im Halbstundentakt" if lang == "de" else "Half-hourly readings",
        "data_intro": (
            "Alle 30 Minuten ein Wert. Die Prognosespalte zeigt den Median."
            if lang == "de"
            else "One value every 30 minutes. The forecast column shows the median."
        ),
        "table_summary": "Tabelle im Halbstundentakt" if lang == "de" else "Half-hourly table",
        "table_caption": (
            f"Personen im RWTH GYM am {pretty_date}, im Halbstundentakt."
            if lang == "de"
            else f"People in the RWTH GYM on {pretty_date}, in half-hour steps."
        ),
        "faq_title": "Fragen" if lang == "de" else "Questions",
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
        "prev_week_label": nav["previous_week"],
        "next_week_label": nav["next_week"],
        "lang_switch": nav["switch"],
        "lang_switch_lang": nav["switch_lang"],
        "about_nav": nav["about"],
        "data_nav": nav["data"],
        "site_nav": nav["site"],
    }


def faq_for(lang: str, payload: dict[str, Any]) -> list[dict[str, str]]:
    return copy_for(lang, payload)["faq"]


def json_ld(lang: str, payload: dict[str, Any], site_url: str) -> list[dict[str, Any]]:
    copy = copy_for(lang, payload)
    canonical = f"{site_url}/de/" if lang == "de" else f"{site_url}/"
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
        ("/de/", "0.9"),
    ]
    urls = []
    for path, priority in entries:
        url = f"{base}{path}"
        alternates = (
            f'<xhtml:link rel="alternate" hreflang="en" href="{html.escape(base + "/", quote=True)}"/>'
            f'<xhtml:link rel="alternate" hreflang="de" href="{html.escape(base + "/de/", quote=True)}"/>'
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
