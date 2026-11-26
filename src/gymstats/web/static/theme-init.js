(() => {
  "use strict";

  const root = document.documentElement;
  const themeKey = "gymstats-theme";
  const langKey = "gymstats-lang";

  function stored(key) {
    try {
      return localStorage.getItem(key);
    } catch {
      return null;
    }
  }

  // Default language follows the browser until the visitor chooses DE or EN.
  const currentLang = root.lang === "de" ? "de" : "en";
  const savedLang = stored(langKey);
  const browserLang = (navigator.languages?.[0] || navigator.language || "").toLowerCase();
  const desiredLang = savedLang === "de" || savedLang === "en" ? savedLang : browserLang.startsWith("de") ? "de" : "en";
  const atGermanRoot = location.pathname === "/" || location.pathname === "/de/";
  if (
    (savedLang && savedLang !== currentLang) ||
    (!savedLang && currentLang === "de" && desiredLang === "en" && atGermanRoot)
  ) {
    const url = new URL(location.href);
    url.pathname = desiredLang === "de" ? "/" : "/en/";
    location.replace(url.toString());
  }

  const savedTheme = stored(themeKey);
  const systemDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
  const initial = savedTheme === "dark" || savedTheme === "light" ? savedTheme : systemDark ? "dark" : "light";
  root.dataset.theme = initial;
  root.style.colorScheme = initial;

  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute("content", initial === "dark" ? "#0d100e" : "#ffffff");

  function syncButton() {
    const button = document.getElementById("theme-toggle");
    if (!button) return;
    const dark = root.dataset.theme === "dark";
    button.setAttribute("aria-label", dark ? button.dataset.lightLabel : button.dataset.darkLabel);
    button.setAttribute("aria-pressed", dark ? "true" : "false");
  }

  function setTheme(theme) {
    root.dataset.theme = theme;
    root.style.colorScheme = theme;
    if (meta) meta.setAttribute("content", theme === "dark" ? "#0d100e" : "#ffffff");
    try {
      localStorage.setItem(themeKey, theme);
    } catch {
      // Private mode may reject storage; the switch still works for this page.
    }
    syncButton();
  }

  document.addEventListener("DOMContentLoaded", () => {
    syncButton();
    const button = document.getElementById("theme-toggle");
    if (button) {
      button.addEventListener("click", () => {
        setTheme(root.dataset.theme === "dark" ? "light" : "dark");
      });
    }
    const langSwitch = document.querySelector(".lang-switch");
    if (langSwitch) {
      langSwitch.addEventListener("click", () => {
        try {
          localStorage.setItem(langKey, langSwitch.getAttribute("hreflang"));
        } catch {
          // The destination URL still selects the language.
        }
      });
    }
  });
})();
