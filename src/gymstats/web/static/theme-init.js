(() => {
  "use strict";

  const root = document.documentElement;
  const key = "gymstats-theme";

  // Date/language navigation reloads the same document; browsers otherwise
  // restore the previous scroll position. Always start a new view at the top.
  if ("scrollRestoration" in history) history.scrollRestoration = "manual";
  const toTop = () => window.scrollTo(0, 0);
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", toTop);
  } else {
    toTop();
  }
  window.addEventListener("load", toTop, { once: true });
  window.addEventListener("pageshow", toTop);
  let saved = null;
  try {
    saved = localStorage.getItem(key);
  } catch {
    saved = null;
  }
  const systemDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
  const initial = saved === "dark" || saved === "light" ? saved : systemDark ? "dark" : "light";
  root.dataset.theme = initial;
  root.style.colorScheme = initial;

  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute("content", initial === "dark" ? "#0d100e" : "#ffffff");

  function syncButton() {
    const button = document.getElementById("theme-toggle");
    if (!button) return;
    const dark = root.dataset.theme === "dark";
    button.textContent = dark ? button.dataset.lightLabel : button.dataset.darkLabel;
    button.setAttribute("aria-label", button.dataset.toggleLabel);
    button.setAttribute("aria-pressed", dark ? "true" : "false");
  }

  function setTheme(theme) {
    root.dataset.theme = theme;
    root.style.colorScheme = theme;
    if (meta) meta.setAttribute("content", theme === "dark" ? "#0d100e" : "#ffffff");
    try {
      localStorage.setItem(key, theme);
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
