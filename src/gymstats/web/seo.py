"""Copy, metadata and structured data.

One page, two language versions.  All visible SEO copy lives here so the
template and JSON-LD cannot drift apart.
"""

from __future__ import annotations

import html
from datetime import date, datetime
from typing import Any

SITE_NAME = "Gymstats"
SITE_DESCRIPTION = "Live occupancy and forecasts for the RWTH GYM in Aachen."
SOURCE_URL = "https://buchung.hsz.rwth-aachen.de/angebote/aktueller_zeitraum/_Auslastung.html"
GYM_URL = "https://hochschulsport.rwth-aachen.de/cms/hsz/sport/sportanlagen/sportzentrum-koenigshuegel/~jpwb/rwth-gym/"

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
        "closed": "closed",
    },
    "de": {
        "quieter": "ruhiger als üblich",
        "typical": "etwa wie üblich",
        "busier": "voller als üblich",
        "closed": "geschlossen",
    },
}

MONTHS = {
    "en": ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"),
    "de": ("Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober", "November", "Dezember"),
}


def format_date(day: date, lang: str) -> str:
    return f"{WEEKDAYS[lang][day.weekday()]}, {day.day} {MONTHS[lang][day.month - 1]} {day.year}"


def _count(payload: dict[str, Any]) -> float | None:
    current = payload.get("current") or {}
    value = current.get("people")
    return float(value) if value is not None else None


def copy_for(lang: str, payload: dict[str, Any]) -> dict[str, Any]:
    lang = "de" if lang == "de" else "en"
    day = date.fromisoformat(payload["date"])
    pretty_date = format_date(day, lang)
    count = _count(payload)
    current = payload.get("current") or {}
    best = payload.get("best_time") or {}
    stats = payload.get("stats") or {}
    last_week = payload.get("last_week") or {}
    is_today = payload.get("is_today")
    if lang == "de":
        title = "RWTH GYM Auslastung: Live-Besucherzahl und Prognose | Gymstats"
        if count is not None and is_today:
            description = (
                f"Aktuell {count:.0f} Personen im RWTH GYM in Aachen. "
                "Live-Auslastung, Tagesverlauf und Prognose für die nächsten Stunden."
            )
        else:
            description = "Live-Auslastung des RWTH GYM in Aachen: Besucherzahlen, Tagesverlauf und Prognose für die nächsten Stunden."
        h1 = "Wie voll ist das RWTH GYM gerade?"
        lede = (
            "Live-Besucherzahl aus dem Hochschulsport, jede Minute aktualisiert. "
            "Die gestrichelte Linie ist eine Prognose für den Rest des Tages."
        )
        status_prefix = "Menschen im Gym"
        updated_label = "Letzte Messung"
        peak = ("Tageshoch", f"{stats.get('peak', 0):.0f} um {stats.get('peak_at', '—')}" if stats.get("peak") is not None else "—")
        average = ("Durchschnitt", f"{stats.get('average', 0):.0f}" if stats.get("average") is not None else "—")
        last_week_label = ("Vorwoche", f"{last_week.get('average', 0):.0f}" if last_week.get("average") is not None else "—")
        quiet = ("Ruhigste Stunde", f"{stats.get('quietest_at', '—')}" if stats.get("quietest") is not None else "—")
        best_label = "Ruhigste Zeit"
        best_text = f"{best.get('quiet_at')} · ca. {best.get('quiet_value')} Personen" if best else "Keine Prognose verfügbar"
        method = (
            "Die Prognose ist ein statistisches Modell (Gradient Boosting) mit "
            "aktuellen Messwerten, Wochentag, Uhrzeit, RWTH-Semesterterminen, Feiertagen und Wetter. "
            "Das Band zeigt das 80-%-Unsicherheitsintervall."
        )
        data_text = (
            "Die Daten stammen aus der Auslastungsanzeige des Hochschulsports der RWTH Aachen. "
            "Gymstats liest die Anzeige jede Minute aus und speichert nur Änderungen."
        )
        opening_text = "Das RWTH GYM ist montags bis freitags von 7 bis 23 Uhr und am Wochenende von 10 bis 22 Uhr geöffnet."
    else:
        title = "RWTH GYM occupancy: live count and forecast | Gymstats"
        if count is not None and is_today:
            description = (
                f"{count:.0f} people at the RWTH GYM in Aachen right now. "
                "Live occupancy, today's curve and a forecast for the next hours."
            )
        else:
            description = "Live occupancy for the RWTH GYM in Aachen: current headcount, historical curves and a forecast for the next hours."
        h1 = "How busy is the RWTH GYM right now?"
        lede = (
            "Live occupancy from the Hochschulsport feed, updated every minute. "
            "The dashed line is a forecast for the rest of the day."
        )
        status_prefix = "people in the gym"
        updated_label = "Last reading"
        peak = ("Peak today", f"{stats.get('peak', 0):.0f} at {stats.get('peak_at', '—')}" if stats.get("peak") is not None else "—")
        average = ("Average", f"{stats.get('average', 0):.0f}" if stats.get("average") is not None else "—")
        last_week_label = ("Last week", f"{last_week.get('average', 0):.0f}" if last_week.get("average") is not None else "—")
        quiet = ("Quietest hour", f"{stats.get('quietest_at', '—')}" if stats.get("quietest") is not None else "—")
        best_label = "Quietest window"
        best_text = f"{best.get('quiet_at')} · about {best.get('quiet_value')} people" if best else "No forecast available yet"
        method = (
            "The forecast is a statistical model (gradient boosting) using recent readings, "
            "weekday, time of day, RWTH term dates, public holidays and weather. "
            "The shaded band is an 80% uncertainty interval."
        )
        data_text = (
            "The data comes from the RWTH Aachen Hochschulsport occupancy display. "
            "Gymstats reads the image every minute and stores changes."
        )
        opening_text = "The RWTH GYM is open Monday to Friday from 07:00 to 23:00 and weekends from 10:00 to 22:00."
    return {
        "lang": lang,
        "title": title,
        "description": description,
        "h1": h1,
        "lede": lede,
        "pretty_date": pretty_date,
        "status_prefix": status_prefix,
        "updated_label": updated_label,
        "peak": peak,
        "average": average,
        "last_week": last_week_label,
        "quiet": quiet,
        "best_label": best_label,
        "best_text": best_text,
        "method": method,
        "data_text": data_text,
        "opening_text": opening_text,
        "verdict": VERDICT[lang].get(current.get("verdict", "typical"), VERDICT[lang]["typical"]),
        "weekdays": WEEKDAYS[lang],
        "weekdays_short": WEEKDAYS_SHORT[lang],
        "current_count": None if count is None else round(count),
        "current_at": current.get("at"),
        "percentile": current.get("percentile"),
        "is_today": bool(is_today),
        "forecast_meta": payload.get("forecast_meta") or {},
    }


def faq_for(lang: str, payload: dict[str, Any]) -> list[dict[str, str]]:
    copy = copy_for(lang, payload)
    count = copy["current_count"]
    current_at = copy["current_at"]
    best = payload.get("best_time") or {}
    if lang == "de":
        current_answer = (
            f"Laut letzter Messung um {current_at} sind es {count} Personen. "
            "Die Anzeige wird jede Minute aktualisiert."
            if count is not None
            else "Für heute liegt noch keine aktuelle Messung vor."
        )
        quiet_answer = (
            f"Die Prognose sieht den ruhigsten Zeitpunkt um {best.get('quiet_at')} mit etwa {best.get('quiet_value')} Personen."
            if best
            else "Sobald genug Daten vorliegen, zeigt die Prognose ein ruhigeres Zeitfenster."
        )
        return [
            {"q": "Wie voll ist das RWTH GYM gerade?", "a": current_answer},
            {"q": "Wann ist es im RWTH GYM am ruhigsten?", "a": quiet_answer},
            {"q": "Woher kommen die Daten?", "a": copy["data_text"]},
            {"q": "Wie funktioniert die Prognose?", "a": copy["method"]},
            {"q": "Wann hat das RWTH GYM geöffnet?", "a": copy["opening_text"]},
        ]
    current_answer = (
        f"The latest reading at {current_at} shows {count} people. The display refreshes every minute."
        if count is not None
        else "There is no current reading for today yet."
    )
    quiet_answer = (
        f"The forecast's quietest point is around {best.get('quiet_at')}, with about {best.get('quiet_value')} people."
        if best
        else "Once enough data is available, the forecast highlights a quieter window."
    )
    return [
        {"q": "How busy is the RWTH GYM right now?", "a": current_answer},
        {"q": "When is the quietest time to visit the RWTH GYM?", "a": quiet_answer},
        {"q": "Where does Gymstats get its data?", "a": copy["data_text"]},
        {"q": "How does the forecast work?", "a": copy["method"]},
        {"q": "What are the RWTH GYM opening hours?", "a": copy["opening_text"]},
    ]


def json_ld(lang: str, payload: dict[str, Any], site_url: str) -> list[dict[str, Any]]:
    copy = copy_for(lang, payload)
    canonical = f"{site_url}/de/" if lang == "de" else f"{site_url}/"
    faq = faq_for(lang, payload)
    return [
        {
            "@context": "https://schema.org",
            "@type": "WebSite",
            "name": SITE_NAME,
            "url": canonical,
            "inLanguage": "de" if lang == "de" else "en",
            "description": copy["description"],
        },
        {
            "@context": "https://schema.org",
            "@type": "WebApplication",
            "name": "Gymstats — RWTH GYM occupancy",
            "url": canonical,
            "applicationCategory": "HealthApplication",
            "operatingSystem": "Any",
            "inLanguage": "de" if lang == "de" else "en",
            "description": copy["description"],
            "offers": {"@type": "Offer", "price": "0", "priceCurrency": "EUR"},
            "isAccessibleForFree": True,
            "browserRequirements": "Requires JavaScript for the interactive chart.",
        },
        {
            "@context": "https://schema.org",
            "@type": "FAQPage",
            "inLanguage": "de" if lang == "de" else "en",
            "mainEntity": [
                {
                    "@type": "Question",
                    "name": item["q"],
                    "acceptedAnswer": {"@type": "Answer", "text": item["a"]},
                }
                for item in faq
            ],
        },
    ]


def sitemap(settings, lastmod: str) -> str:
    base = settings.site_url
    entries = [
        (f"{base}/", lastmod, "1.0"),
        (f"{base}/de/", lastmod, "0.9"),
    ]
    urls = "".join(
        f"<url><loc>{html.escape(url)}</loc><lastmod>{html.escape(day)}</lastmod>"
        f"<changefreq>daily</changefreq><priority>{priority}</priority></url>"
        for url, day, priority in entries
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        f"{urls}</urlset>"
    )


def robots(settings) -> str:
    return (
        "User-agent: *\n"
        "Allow: /\n"
        "Disallow: /api/\n"
        f"Sitemap: {settings.site_url}/sitemap.xml\n"
    )
