(() => {
  "use strict";

  const root = document.documentElement;
  const themeKey = "gymstats-theme";

  function stored(storage, key) {
    try {
      return storage.getItem(key);
    } catch {
      return null;
    }
  }

  const savedTheme = stored(localStorage, themeKey);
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
  });
})();
