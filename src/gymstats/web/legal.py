"""Imprint and privacy copy for the private Gymstats site.

The content is intentionally factual: the site has no accounts, no analytics
and no cookies beyond the visitor's own browser storage.
"""

from __future__ import annotations

from typing import Any

from .seo import CONTACT_EMAIL, REPO_URL

LEGAL_PAGES: dict[str, dict[str, dict[str, Any]]] = {
    "de": {
        "impressum": {
            "title": "Impressum",
            "description": "Anbieterangaben und Kontakt für Gymstats.",
            "intro": "Gymstats ist ein privates, nicht-kommerzielles Projekt.",
            "sections": (
                {
                    "heading": "Anbieter",
                    "paragraphs": (
                        "the-codeboy",
                        f"E-Mail: {CONTACT_EMAIL}",
                    ),
                },
                {
                    "heading": "Projekt",
                    "paragraphs": (
                        "Gymstats zeigt die Auslastung des RWTH GYM in Aachen und eine kurze Prognose.",
                        f"Quellcode: {REPO_URL}",
                    ),
                },
                {
                    "heading": "Hinweis",
                    "paragraphs": (
                        "Dieses Angebot ist unabhängig und steht in keiner Verbindung zur RWTH Aachen.",
                    ),
                },
            ),
        },
        "datenschutz": {
            "title": "Datenschutz",
            "description": "Welche Daten beim Besuch von Gymstats anfallen und wie sie verarbeitet werden.",
            "intro": "Diese Seite beschreibt, welche Daten beim Besuch von Gymstats anfallen.",
            "sections": (
                {
                    "heading": "Verantwortlich",
                    "paragraphs": (
                        "the-codeboy",
                        f"E-Mail: {CONTACT_EMAIL}",
                    ),
                },
                {
                    "heading": "Server-Logs",
                    "paragraphs": (
                        "Der Hosting-Anbieter verarbeitet beim Aufruf technische Zugriffsdaten wie "
                        "IP-Adresse, Datum und Uhrzeit, aufgerufene URL, Referrer und User-Agent. "
                        "Diese Daten dienen dem sicheren Betrieb und der Fehleranalyse und werden "
                        "nicht für Werbung oder Profilbildung genutzt.",
                    ),
                },
                {
                    "heading": "Keine Analyse oder Werbung",
                    "paragraphs": (
                        "Gymstats setzt keine Analyse-, Werbe- oder Tracking-Dienste ein und legt "
                        "keine Benutzerkonten an.",
                    ),
                },
                {
                    "heading": "Browser-Speicher",
                    "paragraphs": (
                        "Die gewählte Darstellung (hell/dunkel) wird im localStorage des Browsers "
                        "gespeichert (Schlüssel gymstats-theme). Die gewählte Sprache wird in einem "
                        "funktionalen Cookie gespeichert (Schlüssel gymstats-lang), damit die Seite "
                        "beim nächsten Besuch in derselben Sprache erscheint. Das Cookie wird bei "
                        "jeder Anfrage an den Server übertragen; Theme und Sprache lassen sich "
                        "jederzeit über die Browsereinstellungen löschen.",
                        "Es werden keine Cookies für Analyse, Werbung oder Tracking gesetzt.",
                    ),
                },
                {
                    "heading": "Wetterdaten",
                    "paragraphs": (
                        "Der Server ruft Wetterdaten von Open-Meteo ab; die historischen Daten stammen "
                        "aus ERA5 von Copernicus. Dabei werden die Koordinaten des RWTH GYM übertragen, "
                        "keine personenbezogenen Besucherdaten.",
                    ),
                },
                {
                    "heading": "Externe Links",
                    "paragraphs": (
                        "Die Seite verlinkt auf Angebote Dritter, etwa GitHub, den Hochschulsport der "
                        "RWTH Aachen, Open-Meteo und the-codeboy.com. Für die Datenverarbeitung auf "
                        "diesen Seiten gelten deren Datenschutzhinweise.",
                    ),
                },
                {
                    "heading": "Rechte",
                    "paragraphs": (
                        "Bei Fragen zur Verarbeitung personenbezogener Daten oder zu Auskunft, "
                        f"Berichtigung und Löschung genügt eine E-Mail an {CONTACT_EMAIL}.",
                    ),
                },
            ),
        },
    },
    "en": {
        "imprint": {
            "title": "Imprint",
            "description": "Provider details and contact for Gymstats.",
            "intro": "Gymstats is a private, non-commercial project.",
            "sections": (
                {
                    "heading": "Provider",
                    "paragraphs": (
                        "the-codeboy",
                        f"Email: {CONTACT_EMAIL}",
                    ),
                },
                {
                    "heading": "Project",
                    "paragraphs": (
                        "Gymstats shows occupancy for the RWTH GYM in Aachen together with a short forecast.",
                        f"Source code: {REPO_URL}",
                    ),
                },
                {
                    "heading": "Note",
                    "paragraphs": (
                        "This site is independent and not affiliated with RWTH Aachen.",
                    ),
                },
            ),
        },
        "privacy": {
            "title": "Privacy",
            "description": "What data is processed when visiting Gymstats and how it is used.",
            "intro": "This page explains what data is processed when you visit Gymstats.",
            "sections": (
                {
                    "heading": "Controller",
                    "paragraphs": (
                        "the-codeboy",
                        f"Email: {CONTACT_EMAIL}",
                    ),
                },
                {
                    "heading": "Server logs",
                    "paragraphs": (
                        "The hosting provider processes technical access data such as IP address, "
                        "date and time, requested URL, referrer and user agent. This data is used for "
                        "secure operation and error analysis, not for advertising or profiling.",
                    ),
                },
                {
                    "heading": "No analytics or advertising",
                    "paragraphs": (
                        "Gymstats uses no analytics, advertising or tracking services and has no user "
                        "accounts.",
                    ),
                },
                {
                    "heading": "Browser storage",
                    "paragraphs": (
                        "The selected theme (light/dark) is stored in the browser's localStorage "
                        "(key gymstats-theme). The selected language is stored in a functional cookie "
                        "(key gymstats-lang) so the page opens in the same language next time. The "
                        "cookie is sent with every request to the server; theme and language can be "
                        "removed at any time via your browser settings.",
                        "No cookies are set for analytics, advertising or tracking.",
                    ),
                },
                {
                    "heading": "Weather data",
                    "paragraphs": (
                        "The server requests weather data from Open-Meteo; historical data comes from "
                        "ERA5 by Copernicus. Only the coordinates of the RWTH GYM are sent, no "
                        "personal visitor data.",
                    ),
                },
                {
                    "heading": "External links",
                    "paragraphs": (
                        "This site links to third-party offers such as GitHub, the RWTH Aachen "
                        "Hochschulsport, Open-Meteo and the-codeboy.com. Their privacy notices apply "
                        "to data processed on those sites.",
                    ),
                },
                {
                    "heading": "Your rights",
                    "paragraphs": (
                        "For questions about personal data or to request access, correction or "
                        f"deletion, email {CONTACT_EMAIL}.",
                    ),
                },
            ),
        },
    },
}

LEGAL_URLS = {
    ("de", "impressum"): ("/de/impressum/", "/imprint/"),
    ("de", "datenschutz"): ("/de/datenschutz/", "/privacy/"),
    ("en", "imprint"): ("/imprint/", "/de/impressum/"),
    ("en", "privacy"): ("/privacy/", "/de/datenschutz/"),
}


def page(lang: str, key: str) -> dict[str, Any]:
    return LEGAL_PAGES[lang][key]
