(() => {
  "use strict";

  const NS = "http://www.w3.org/2000/svg";
  const TIME_ZONE = "Europe/Berlin";
  const initial = document.getElementById("initial-data");
  if (!initial) return;

  let payload;
  try {
    payload = JSON.parse(initial.textContent);
  } catch {
    return;
  }
  if (!payload || !payload.date) return;

  const dayCache = new Map();
  const TODAY_CACHE_MS = 20_000;
  const FUTURE_CACHE_MS = 60_000;

  function todayString() {
    const parts = new Intl.DateTimeFormat("en-CA", {
      timeZone: TIME_ZONE,
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
    }).formatToParts(new Date());
    return ["year", "month", "day"]
      .map((type) => parts.find((part) => part.type === type)?.value)
      .join("-");
  }

  function cacheTtl(data) {
    if (data.is_today) return TODAY_CACHE_MS;
    if (data.is_future) return FUTURE_CACHE_MS;
    return Number.POSITIVE_INFINITY;
  }

  function cacheDay(data) {
    dayCache.set(data.date, { data, at: Date.now() });
  }

  function cachedDay(date) {
    const entry = dayCache.get(date || todayString());
    if (!entry) return null;
    if (Date.now() - entry.at > cacheTtl(entry.data)) return null;
    return entry.data;
  }

  cacheDay(payload);

  const svg = document.getElementById("chart-svg");
  const reading = document.querySelector(".reading");
  const tooltip = document.getElementById("chart-tooltip");
  const live = document.getElementById("chart-live");
  const lang = document.documentElement.lang === "de" ? "de" : "en";
  const locale = lang === "de" ? "de-DE" : "en-GB";
  const strings = {
    en: {
      peopleInGym: "people in the RWTH gym",
      peopleAtForecastPeak: "people at the peak",
      peakHeadcount: "peak headcount",
      noReadings: "no readings",
      observed: "people observed",
      expected: "people expected",
    },
    de: {
      peopleInGym: "Personen im RWTH GYM",
      peopleAtForecastPeak: "Personen zur erwarteten Spitze",
      peakHeadcount: "Personen zum Tageshoch",
      noReadings: "keine Messwerte",
      observed: "Personen gemessen",
      expected: "Personen erwartet",
    },
  }[lang];

  const fmtTime = new Intl.DateTimeFormat(locale, {
    timeZone: TIME_ZONE,
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  });
  const fmtNumber = new Intl.NumberFormat(locale, { maximumFractionDigits: 0 });
  const fmtParts = new Intl.DateTimeFormat("en-GB", {
    timeZone: TIME_ZONE,
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  });
  const fmtLongDate = new Intl.DateTimeFormat(locale, {
    timeZone: TIME_ZONE,
    weekday: "long",
    day: "numeric",
    month: "long",
    year: "numeric",
  });
  const fmtShortDate = new Intl.DateTimeFormat(locale, {
    timeZone: TIME_ZONE,
    day: "numeric",
    month: "long",
    year: "numeric",
  });

  function dayDate(dateString) {
    return new Date(`${dateString}T12:00:00Z`);
  }

  function number(value) {
    // Number(null) is 0; missing readings must stay missing instead of
    // drawing a false observed line along the axis.
    if (value === null || value === undefined || value === "") return null;
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  }

  function openHours(dateString) {
    const weekdayIndex = new Date(`${dateString}T12:00:00Z`).getUTCDay();
    return weekdayIndex === 0 || weekdayIndex === 6 ? [10, 22] : [7, 23];
  }

  function localHour(epoch) {
    const parts = fmtParts.formatToParts(new Date(epoch));
    const hour = Number(parts.find((part) => part.type === "hour")?.value ?? "0");
    const minute = Number(parts.find((part) => part.type === "minute")?.value ?? "0");
    return hour + minute / 60;
  }

  function insideOpenHours(epoch, dateString) {
    const [start, end] = openHours(dateString);
    const value = localHour(epoch);
    return value >= start && value < end;
  }

  function insideChartHours(epoch, dateString) {
    const [start, end] = openHours(dateString);
    const value = localHour(epoch);
    return value >= start && value <= end;
  }

  function insideMeaningfulHours(epoch, dateString) {
    const [start, end] = openHours(dateString);
    const value = localHour(epoch);
    return value >= start + 1 && value < end - 1;
  }

  function forecastSummary(data) {
    if (isClosed(data)) return null;
    const now = number(data.now);
    const points = [];
    for (const entry of data.forecast || []) {
      const epoch = number(entry[0]);
      const p50 = number(entry[2]);
      if (epoch == null || p50 == null) continue;
      if (!insideOpenHours(epoch, data.date)) continue;
      if (data.is_today && now != null && epoch <= now) continue;
      points.push([epoch, p50]);
    }
    if (!points.length) return null;
    const meaningful = points.filter((point) => insideMeaningfulHours(point[0], data.date));
    let quiet = (meaningful.length ? meaningful : points)[0];
    let peak = points[0];
    for (const point of meaningful.length ? meaningful : points) {
      if (point[1] < quiet[1]) quiet = point;
    }
    for (const point of points) {
      if (point[1] > peak[1]) peak = point;
    }
    return {
      quiet_at: timeLabel(quiet[0]),
      quiet_value: quiet[1],
      peak_at: timeLabel(peak[0]),
      peak_value: peak[1],
    };
  }

  function timeLabel(epoch) {
    return fmtTime.format(new Date(epoch));
  }

  function valueLabel(value) {
    return value == null ? "—" : fmtNumber.format(Math.round(value));
  }

  function setText(id, text) {
    const node = document.getElementById(id);
    if (node) node.textContent = text;
  }

  function langRoot() {
    return lang === "de" ? "/de/" : "/";
  }

  function isClosed(data) {
    return Boolean(data.is_closed);
  }

  function dayTitle(data) {
    const date = fmtShortDate.format(dayDate(data.date));
    if (data.is_today) {
      return lang === "de"
        ? "RWTH GYM: Aktuelle Besucherzahl und Prognose | Gymstats"
        : "RWTH GYM occupancy: live count and forecast | Gymstats";
    }
    if (data.is_future) {
      return lang === "de"
        ? `RWTH GYM Prognose für ${date} | Gymstats`
        : `RWTH GYM forecast for ${date} | Gymstats`;
    }
    return lang === "de"
      ? `RWTH GYM am ${date}: Besucherzahlen im Tagesverlauf | Gymstats`
      : `RWTH GYM occupancy on ${date} | Gymstats`;
  }

  function dayH1(data) {
    if (data.is_today) {
      return lang === "de"
        ? "Wie voll ist das RWTH GYM gerade?"
        : "How busy is the RWTH GYM right now?";
    }
    if (data.is_future) {
      return lang === "de" ? "Wie voll wird das RWTH GYM?" : "How busy will the RWTH GYM be?";
    }
    return lang === "de" ? "Wie voll war das RWTH GYM?" : "How busy was the RWTH GYM?";
  }

  function dayChartDesc(data) {
    const pretty = fmtLongDate.format(dayDate(data.date));
    const window = data.window || {};
    const now = number(data.now);
    const start = number(window.start);
    const end = number(window.end);
    const showNow = Boolean(
      data.is_today && now != null && start != null && end != null && now >= start && now <= end,
    );
    if (lang === "de") {
      return (
        `Liniendiagramm der Besucherzahlen im RWTH GYM am ${pretty}, ` +
        "von 06:00 bis Mitternacht. Die durchgezogene Linie zeigt Messwerte, die gestrichelte " +
        "Linie den erwarteten Verlauf." +
        (showNow ? " Die senkrechte Markierung zeigt die aktuelle Uhrzeit." : "")
      );
    }
    return (
      `Line chart of people in the RWTH GYM on ${pretty}, from 06:00 to midnight. ` +
      "The solid line shows observed readings, the dashed line the expected curve." +
      (showNow ? " The vertical marker shows the current time." : "")
    );
  }

  function languageHref(data) {
    const base = lang === "de" ? "/" : "/de/";
    return data.is_today ? base : `${base}?date=${encodeURIComponent(data.date)}`;
  }

  function updateMetadata(data) {
    document.title = dayTitle(data);
    const h1 = document.querySelector("main h1");
    if (h1) h1.textContent = dayH1(data);
    if (svg) {
      svg.setAttribute(
        "aria-label",
        `${lang === "de" ? "Der Tag im Detail" : "The day in detail"}: ${fmtLongDate.format(dayDate(data.date))}`,
      );
    }
    setText("chart-desc", dayChartDesc(data));
    const langSwitch = document.querySelector(".lang-switch");
    if (langSwitch) langSwitch.setAttribute("href", languageHref(data));
    if (reading) {
      if (data.is_today) {
        reading.setAttribute("aria-live", "polite");
        reading.setAttribute("aria-atomic", "true");
      } else {
        reading.removeAttribute("aria-live");
        reading.removeAttribute("aria-atomic");
      }
    }
    // Canonical and og:url stay on the language root: date views are not
    // separate canonical documents.
  }

  function busyContext(data, value, closed = false) {
    const capacity = number(data.capacity);
    const people = number(value);
    if (capacity == null || capacity <= 0 || people == null) return "";
    const share = Math.max(0, Math.min(1, people / capacity));
    if (closed) return lang === "de" ? "geschlossen" : "closed";
    if (share < 0.35) return lang === "de" ? "ruhig" : "quiet";
    if (share < 0.65) return lang === "de" ? "mäßig besucht" : "moderately busy";
    if (share < 0.85) return lang === "de" ? "gut besucht" : "busy";
    return lang === "de" ? "sehr voll" : "very busy";
  }

  function readingFor(data) {
    if (isClosed(data)) {
      const people = number(data.current && data.current.people);
      return {
        kind: "closed",
        value: people == null ? "—" : valueLabel(people),
        unit: lang === "de" ? "geschlossen" : "closed",
        context: "",
      };
    }
    const current = data.current || null;
    const stats = data.stats || {};
    const forecast = forecastSummary(data);
    if (data.is_today && current && number(current.people) != null) {
      return {
        kind: "current",
        value: valueLabel(current.people),
        unit: strings.peopleInGym,
        context: busyContext(data, current.people, current.verdict === "closed"),
      };
    }
    if ((data.is_today || data.is_future) && forecast) {
      return {
        kind: "forecast",
        value: valueLabel(forecast.peak_value),
        unit: strings.peopleAtForecastPeak,
        context: busyContext(data, forecast.peak_value),
      };
    }
    if (number(stats.peak) != null) {
      return {
        kind: "past",
        value: valueLabel(stats.peak),
        unit: strings.peakHeadcount,
        context: busyContext(data, stats.peak),
      };
    }
    return { kind: "none", value: "—", unit: strings.noReadings, context: "" };
  }

  function clockLabel(value) {
    if (value == null || value === "") return null;
    const text = String(value);
    if (/^\d{1,2}:\d{2}/.test(text)) return text.slice(0, 5).padStart(5, "0");
    // Timestamps from the scraper are Berlin wall time; only parse them when
    // they carry an explicit offset, otherwise read the HH:MM as written.
    if (/(Z|[+-]\d{2}:?\d{2})$/.test(text)) {
      const parsed = new Date(text);
      return Number.isNaN(parsed.getTime()) ? null : fmtParts.format(parsed);
    }
    const match = text.match(/(?:T|\s)(\d{2}:\d{2})/);
    return match ? match[1] : null;
  }

  let staleNode = null;

  function updateStale(data) {
    if (!reading) return;
    staleNode = staleNode || document.getElementById("reading-stale");
    if (!staleNode) {
      const figure = reading.querySelector(".reading-figure");
      if (!figure) return;
      staleNode = document.createElement("p");
      staleNode.id = "reading-stale";
      staleNode.className = "reading-stale";
      figure.insertAdjacentElement("afterend", staleNode);
    }
    const current = data.current || {};
    const stale = Boolean(current.stale) || Boolean(data.scrape_error);
    staleNode.textContent = stale
      ? lang === "de"
        ? "Messwerte möglicherweise veraltet – die Anzeige aktualisiert sich derzeit nicht."
        : "Readings may be out of date — the display is not updating right now."
      : "";
    staleNode.hidden = !stale;
  }

  function updateReading(data) {
    if (!reading) return;
    const view = readingFor(data);
    reading.className = `reading is-${view.kind}`;
    setText("current-count", view.value);
    setText("current-unit", view.unit);
    setText("reading-context", view.context);
    updateStale(data);
  }

  function updateLegend(data) {
    const observed = Number(data.stats?.observed || 0) > 0;
    const forecast = !isClosed(data) && forecastSummary(data) !== null;
    const range =
      forecast &&
      (data.forecast || []).some((point) => {
        const epoch = number(point[0]);
        return (
          epoch != null &&
          insideChartHours(epoch, data.date) &&
          number(point[1]) != null &&
          number(point[3]) != null
        );
      });
    const observedItem = document.getElementById("legend-observed-item");
    const forecastItem = document.getElementById("legend-forecast-item");
    const rangeItem = document.getElementById("legend-range-item");
    const caption = document.getElementById("chart-caption");
    if (observedItem) observedItem.hidden = !observed;
    if (forecastItem) forecastItem.hidden = !forecast;
    if (rangeItem) rangeItem.hidden = !range;
    if (caption) caption.hidden = !observed && !forecast;
  }

  function updateBestWindows(data) {
    const block = document.getElementById("best-times");
    if (!block) return;
    setText("best-title", lang === "de" ? "Beste Trainingszeit" : "Best time to go");
    const windows = data.best_windows || {};
    let any = false;
    for (const key of ["morning", "noon", "evening"]) {
      const row = document.getElementById(`best-${key}`);
      if (!row) continue;
      const window = windows[key];
      row.hidden = !window;
      if (window) {
        any = true;
        row.dataset.start = String(window.start ?? "");
        row.dataset.end = String(window.end ?? "");
        row.classList.toggle("is-past", Boolean(window.past));
        setText(`best-${key}-range`, `${window.from}–${window.to}`);
      } else {
        delete row.dataset.start;
        delete row.dataset.end;
        row.classList.remove("is-past");
      }
    }
    block.hidden = isClosed(data) || !any;
  }

  function hideBestHighlight() {
    if (chart && chart.highlight) chart.highlight.setAttribute("visibility", "hidden");
  }

  function highlightBestWindow(row) {
    if (!chart || !chart.highlight) return;
    const start = Number(row.dataset.start);
    const end = Number(row.dataset.end);
    if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) {
      hideBestHighlight();
      return;
    }
    const left = chart.xForTime(start);
    const right = chart.xForTime(end);
    chart.highlight.setAttribute("x", Math.min(left, right));
    chart.highlight.setAttribute("width", Math.max(1, Math.abs(right - left)));
    chart.highlight.setAttribute("visibility", "visible");
  }

  function bindBestWindows() {
    document.querySelectorAll(".best-slot").forEach((row) => {
      row.addEventListener("pointerenter", () => highlightBestWindow(row));
      row.addEventListener("pointerleave", hideBestHighlight);
      // Older templates made the slots tab stops; keep keyboard highlight only
      // while the DOM still offers one.
      if (row.tabIndex >= 0) {
        row.addEventListener("focus", () => highlightBestWindow(row));
        row.addEventListener("blur", hideBestHighlight);
      }
    });
  }

  let chart = null;
  let selectedEpoch = null;
  let lastWidth = 0;
  let lastHeight = 0;

  function el(name, attrs = {}) {
    const node = document.createElementNS(NS, name);
    for (const [key, value] of Object.entries(attrs)) {
      node.setAttribute(key, String(value));
    }
    return node;
  }

  function nearestIndex(epoch) {
    if (!chart || !chart.points.length) return -1;
    let best = -1;
    let distance = Infinity;
    for (let index = 0; index < chart.points.length; index += 1) {
      const current = Math.abs(chart.points[index].epoch - epoch);
      if (current < distance) {
        distance = current;
        best = index;
      }
    }
    return best;
  }

  function hideSelection() {
    if (!chart) return;
    chart.hoverLine.setAttribute("visibility", "hidden");
    chart.hoverDot.setAttribute("visibility", "hidden");
    if (chart.tooltip) chart.tooltip.hidden = true;
    if (live) live.textContent = "";
  }

  function showSelection(index, source) {
    if (!chart || !chart.tooltip) return;
    const point = chart.points[index];
    if (!point) return;
    selectedEpoch = point.epoch;
    const time = timeLabel(point.epoch);
    chart.tooltip.replaceChildren();
    const title = document.createElement("strong");
    title.textContent = time;
    chart.tooltip.appendChild(title);
    const details = [];
    if (point.actual != null) {
      details.push(`${valueLabel(point.actual)} ${strings.observed}`);
    }
    if (point.p50 != null) {
      details.push(`${valueLabel(point.p50)} ${strings.expected}`);
    }
    for (const detail of details) {
      const span = document.createElement("span");
      span.textContent = detail;
      chart.tooltip.appendChild(span);
    }
    chart.tooltip.hidden = false;

    const chartX = chart.xForTime(point.epoch);
    const chartY = chart.yForValue(point.actual != null ? point.actual : point.p50);
    chart.hoverLine.setAttribute("x1", chartX);
    chart.hoverLine.setAttribute("x2", chartX);
    chart.hoverLine.setAttribute("visibility", "visible");
    chart.hoverDot.setAttribute("cx", chartX);
    chart.hoverDot.setAttribute("cy", chartY);
    chart.hoverDot.setAttribute("visibility", "visible");

    const svgRect = svg.getBoundingClientRect();
    const plotRect = chart.tooltip.parentElement.getBoundingClientRect();
    const pointX = (chartX / chart.width) * svgRect.width + (svgRect.left - plotRect.left);
    const pointY = (chartY / chart.height) * svgRect.height + (svgRect.top - plotRect.top);
    const tooltipWidth = chart.tooltip.offsetWidth;
    const tooltipHeight = chart.tooltip.offsetHeight;
    let left = pointX + 12;
    if (left + tooltipWidth > plotRect.width - 4) left = pointX - tooltipWidth - 12;
    left = Math.max(4, Math.min(left, plotRect.width - tooltipWidth - 4));
    let top = pointY - tooltipHeight - 12;
    if (top < 4) top = pointY + 14;
    top = Math.max(4, Math.min(top, plotRect.height - tooltipHeight - 4));
    chart.tooltip.style.left = `${left}px`;
    chart.tooltip.style.top = `${top}px`;

    if (source === "keyboard" && live) {
      live.textContent = `${time}. ${details.join(". ")}`;
    }
  }

  function focusPoint() {
    if (!chart || !chart.points.length) return;
    const target = selectedEpoch == null ? chart.defaultEpoch : selectedEpoch;
    if (target == null) return;
    const index = nearestIndex(target);
    if (index >= 0) showSelection(index, "keyboard");
  }

  function draw(data, { animate = false } = {}) {
    if (!svg) return;
    const width = Math.round(svg.clientWidth);
    const height = Math.round(svg.clientHeight);
    if (width < 200 || height < 120) return;
    lastWidth = width;
    lastHeight = height;
    const compact = width < 560;
    const margin = compact
      ? { left: 30, right: 10, top: 16, bottom: 26 }
      : { left: 42, right: 18, top: 18, bottom: 30 };
    const x0 = margin.left;
    const x1 = width - margin.right;
    const y0 = margin.top;
    const y1 = height - margin.bottom;
    const range =
      data.chart && data.chart.end > data.chart.start
        ? data.chart
        : data.window && data.window.end > data.window.start
          ? data.window
          : { start: Date.now() - 6 * 3600e3, end: Date.now() + 18 * 3600e3 };

    const actualPoints = [];
    for (const point of data.actual || []) {
      const epoch = number(point[0]);
      const value = number(point[1]);
      if (epoch != null && value != null && epoch >= range.start && epoch <= range.end) {
        actualPoints.push([epoch, value]);
      }
    }
    const forecastPoints = [];
    const forecastBand = [];
    if (!isClosed(data)) {
      for (const point of data.forecast || []) {
        const epoch = number(point[0]);
        const p50 = number(point[2]);
        if (epoch == null || p50 == null) continue;
        if (epoch < range.start || epoch > range.end) continue;
        // Keep the closing-time point so the line reaches the close boundary,
        // but drop everything after it.
        if (!insideChartHours(epoch, data.date)) continue;
        forecastPoints.push([epoch, p50]);
        const p10 = number(point[1]);
        const p90 = number(point[3]);
        if (p10 != null && p90 != null) {
          forecastBand.push([epoch, Math.min(p10, p90), Math.max(p10, p90)]);
        }
      }
    }

    const values = actualPoints.map((point) => point[1]);
    for (const point of forecastPoints) values.push(point[1]);
    const maxValue = Math.max(50, ...values);
    const weekScale = number(data.week?.scale);
    const yMax = weekScale != null
      ? weekScale
      : Math.max(100, Math.ceil(maxValue / 50) * 50);
    const xForTime = (epoch) =>
      x0 + Math.max(0, Math.min(1, (epoch - range.start) / (range.end - range.start))) * (x1 - x0);
    const yForValue = (value) =>
      y1 - (Math.max(0, Math.min(yMax, value)) / yMax) * (y1 - y0);

    const lastActual = actualPoints.length ? actualPoints[actualPoints.length - 1][0] : null;
    let peakForecast = null;
    for (const point of forecastPoints) {
      if (!peakForecast || point[1] > peakForecast[1]) peakForecast = point;
    }
    const nowEpoch = number(data.now);
    // Default keyboard focus to now/last observed rather than the final
    // forecast point, which can sit at midnight.
    const defaultEpoch =
      data.is_today && nowEpoch != null
        ? nowEpoch
        : lastActual != null
          ? lastActual
          : peakForecast
            ? peakForecast[0]
            : null;

    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    while (svg.firstChild) svg.removeChild(svg.firstChild);

    const defs = el("defs");
    const clip = el("clipPath", { id: "chart-plot-clip" });
    clip.appendChild(el("rect", { x: x0, y: y0, width: x1 - x0, height: y1 - y0 }));
    defs.appendChild(clip);

    const bandPattern = el("pattern", {
      id: "forecast-range",
      width: "7",
      height: "7",
      patternUnits: "userSpaceOnUse",
      patternTransform: "rotate(45)",
    });
    bandPattern.appendChild(el("rect", { width: "7", height: "7", class: "forecast-band-bg" }));
    bandPattern.appendChild(
      el("line", { x1: "0", y1: "0", x2: "0", y2: "7", class: "forecast-band-line" }),
    );
    defs.appendChild(bandPattern);

    const revealClip = el("clipPath", { id: "chart-reveal-clip" });
    const revealRect = el("rect", {
      x: x0,
      y: y0,
      width: 0,
      height: y1 - y0,
      class: "chart-reveal",
    });
    revealRect.style.width = "0px";
    revealClip.appendChild(revealRect);
    defs.appendChild(revealClip);
    svg.appendChild(defs);

    const bestHighlight = el("rect", {
      class: "best-highlight",
      x: x0,
      y: y0,
      width: 0,
      height: y1 - y0,
      visibility: "hidden",
      "pointer-events": "none",
    });

    const grid = el("g", { "aria-hidden": "true" });
    for (let value = 0; value <= yMax; value += 50) {
      const y = yForValue(value);
      grid.appendChild(el("line", { class: "grid-line", x1: x0, x2: x1, y1: y, y2: y }));
      const label = el("text", { class: "axis-label axis-label-y", x: x0 - 8, y: y + 4 });
      label.textContent = String(value);
      grid.appendChild(label);
    }
    const hourStep = compact ? 4 : 2;
    const hours = (range.end - range.start) / 3600e3;
    const ticks = [];
    for (let offset = 0; offset < hours - 0.01; offset += hourStep) ticks.push(offset);
    ticks.push(hours);
    for (const offset of ticks) {
      const epoch = range.start + offset * 3600e3;
      const x = xForTime(epoch);
      grid.appendChild(el("line", { class: "grid-line", x1: x, x2: x, y1: y0, y2: y1 }));
      const label = el("text", {
        class:
          "axis-label axis-label-x" +
          (offset === 0 ? " is-edge-start" : "") +
          (offset >= hours - 0.01 ? " is-edge-end" : ""),
        x,
        y: y1 + 17,
      });
      label.textContent = timeLabel(epoch);
      grid.appendChild(label);
    }
    if (data.chart && !isClosed(data)) {
      const boundaries = [
        [data.chart.open, lang === "de" ? "öffnet" : "open", "start", 5],
        [data.chart.close, lang === "de" ? "schließt" : "close", "end", -5],
      ];
      for (const [epoch, label, anchor, offset] of boundaries) {
        if (!Number.isFinite(epoch) || epoch < range.start || epoch > range.end) continue;
        const x = xForTime(epoch);
        grid.appendChild(
          el("line", { class: "day-boundary", x1: x, x2: x, y1: y0, y2: y1 }),
        );
        const text = el("text", {
          class: "day-boundary-label",
          x: x + offset,
          y: y0 + 9,
          "text-anchor": anchor,
        });
        text.textContent = label;
        grid.appendChild(text);
      }
    }
    svg.appendChild(grid);
    svg.appendChild(bestHighlight);

    if (!actualPoints.length && !forecastPoints.length) {
      const note = el("text", {
        class: "empty-note",
        x: (x0 + x1) / 2,
        y: (y0 + y1) / 2,
      });
      note.textContent = lang === "de" ? "Keine Messwerte für diesen Tag." : "No readings for this day.";
      svg.appendChild(note);
      chart = {
        points: [],
        width,
        height,
        x0,
        x1,
        y0,
        y1,
        range,
        defaultEpoch,
        xForTime,
        yForValue,
        highlight: bestHighlight,
      };
      return;
    }

    const seriesGroup = el("g", { "clip-path": "url(#chart-reveal-clip)" });
    svg.appendChild(seriesGroup);

    if (forecastBand.length >= 2) {
      const band = el("path", {
        class: "forecast-band",
        "clip-path": "url(#chart-plot-clip)",
      });
      let d = "";
      forecastBand.forEach((point, index) => {
        d += `${index ? "L" : "M"}${xForTime(point[0])},${yForValue(point[2])}`;
      });
      for (let index = forecastBand.length - 1; index >= 0; index -= 1) {
        const point = forecastBand[index];
        d += `L${xForTime(point[0])},${yForValue(point[1])}`;
      }
      band.setAttribute("d", `${d}Z`);
      seriesGroup.appendChild(band);
    }

    if (forecastPoints.length >= 2) {
      const line = el("path", { class: "forecast-path", "clip-path": "url(#chart-plot-clip)" });
      line.setAttribute(
        "d",
        forecastPoints
          .map((point, index) => `${index ? "L" : "M"}${xForTime(point[0])},${yForValue(point[1])}`)
          .join(""),
      );
      seriesGroup.appendChild(line);
    } else if (forecastPoints.length === 1) {
      const point = forecastPoints[0];
      seriesGroup.appendChild(
        el("circle", {
          class: "forecast-dot",
          cx: xForTime(point[0]),
          cy: yForValue(point[1]),
          r: 3,
        }),
      );
    }

    const segments = [];
    let segment = [];
    for (let index = 0; index < actualPoints.length; index += 1) {
      const point = actualPoints[index];
      segment.push(point);
      const next = actualPoints[index + 1];
      if (!next || next[0] - point[0] > 20 * 60e3) {
        segments.push(segment);
        segment = [];
      }
    }
    const actualGroup = el("g", { "clip-path": "url(#chart-plot-clip)" });
    for (const part of segments) {
      if (part.length === 1) {
        actualGroup.appendChild(
          el("circle", {
            class: "actual-dot",
            cx: xForTime(part[0][0]),
            cy: yForValue(part[0][1]),
            r: 2.5,
          }),
        );
        continue;
      }
      const path = el("path", { class: "actual-path" });
      path.setAttribute(
        "d",
        part
          .map((point, index) => `${index ? "L" : "M"}${xForTime(point[0])},${yForValue(point[1])}`)
          .join(""),
      );
      actualGroup.appendChild(path);
    }
    seriesGroup.appendChild(actualGroup);

    if (data.is_today && number(data.now) != null && data.now >= range.start && data.now <= range.end) {
      const nowX = xForTime(data.now);
      svg.appendChild(el("line", { class: "now-line", x1: nowX, x2: nowX, y1: y0, y2: y1 }));
      const before = actualPoints.filter((point) => point[0] <= data.now);
      if (before.length) {
        const last = before[before.length - 1];
        const cx = xForTime(last[0]);
        const cy = yForValue(last[1]);
        svg.appendChild(el("circle", { class: "now-pulse", cx, cy, r: 4 }));
        svg.appendChild(el("circle", { class: "now-dot", cx, cy, r: 4 }));
      }
      const label = el("text", {
        class: "now-label",
        x: nowX + 5,
        y: y0 + 9,
        "text-anchor": nowX < x1 - 30 ? "start" : "end",
      });
      label.textContent = lang === "de" ? "jetzt" : "now";
      svg.appendChild(label);
    }

    const hoverLayer = el("g", { class: "hover-layer", "aria-hidden": "true" });
    const hoverLine = el("line", {
      class: "hover-line",
      y1: y0,
      y2: y1,
      visibility: "hidden",
    });
    const hoverDot = el("circle", { class: "hover-dot", r: 4, visibility: "hidden" });
    const overlay = el("rect", {
      class: "chart-overlay",
      x: x0,
      y: y0,
      width: x1 - x0,
      height: y1 - y0,
    });
    hoverLayer.appendChild(hoverLine);
    hoverLayer.appendChild(hoverDot);
    hoverLayer.appendChild(overlay);
    svg.appendChild(hoverLayer);

    const revealWidth = x1 - x0;
    const finishReveal = () => {
      revealRect.style.width = `${revealWidth}px`;
    };
    if (!animate || window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      finishReveal();
    } else {
      requestAnimationFrame(() => requestAnimationFrame(finishReveal));
    }

    const merged = new Map();
    for (const point of actualPoints) {
      merged.set(point[0], { epoch: point[0], actual: point[1], p50: null });
    }
    for (const point of forecastPoints) {
      const existing = merged.get(point[0]);
      if (existing) {
        existing.p50 = point[1];
      } else {
        merged.set(point[0], {
          epoch: point[0],
          actual: null,
          p50: point[1],
        });
      }
    }
    const points = Array.from(merged.values()).sort((a, b) => a.epoch - b.epoch);

    chart = {
      points,
      width,
      height,
      x0,
      x1,
      y0,
      y1,
      range,
      defaultEpoch,
      xForTime,
      yForValue,
      hoverLine,
      hoverDot,
      tooltip,
      svg,
      highlight: bestHighlight,
    };

    function indexFromClientX(clientX) {
      const bounds = svg.getBoundingClientRect();
      const local = ((clientX - bounds.left) / bounds.width) * chart.width;
      const epoch =
        chart.range.start +
        ((local - chart.x0) / (chart.x1 - chart.x0)) *
          (chart.range.end - chart.range.start);
      return nearestIndex(epoch);
    }

    overlay.addEventListener("pointermove", (event) => {
      const index = indexFromClientX(event.clientX);
      if (index >= 0) showSelection(index, "pointer");
    });
    overlay.addEventListener("pointerdown", (event) => {
      const index = indexFromClientX(event.clientX);
      if (index >= 0) showSelection(index, "pointer");
    });
    overlay.addEventListener("pointerleave", (event) => {
      if (event.pointerType !== "touch") hideSelection();
    });
    overlay.addEventListener("pointercancel", hideSelection);

    if (selectedEpoch != null && document.activeElement === svg) {
      const index = nearestIndex(selectedEpoch);
      if (index >= 0) showSelection(index, "restore");
    } else {
      hideSelection();
    }
  }

  function chartSignature(data) {
    return JSON.stringify([
      data.date,
      data.chart,
      data.actual,
      data.forecast,
      data.week?.scale,
      data.is_closed,
    ]);
  }

  function update(data, { animate = false, drawChart = true } = {}) {
    if (!data) return;
    payload = data;
    updateMetadata(data);
    updateReading(data);
    updateLegend(data);
    updateBestWindows(data);
    updateFaq(data);
    if (drawChart) draw(data, { animate });
  }

  const WEEKDAY_LABELS = {
    en: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
    de: ["Mo", "Di", "Mi", "Do", "Fr", "Sa", "So"],
  };

  function weekdayIndex(dateString) {
    const day = new Date(`${dateString}T12:00:00Z`).getUTCDay();
    return (day + 6) % 7;
  }

  function longDate(dateString) {
    return fmtLongDate.format(dayDate(dateString));
  }

  function updateWeek(data) {
    const old = document.querySelector(".week");
    if (!old || !data.week) return;
    const labels = WEEKDAY_LABELS[lang];
    const nav = document.createElement("nav");
    nav.className = "week";
    nav.setAttribute("aria-label", old.getAttribute("aria-label") || "Week");

    function step(date, enabled, direction) {
      const node = document.createElement(enabled ? "a" : "span");
      node.className = enabled ? "week-step" : "week-step is-disabled";
      if (enabled) node.href = `?date=${date}`;
      node.innerHTML = `<span aria-hidden="true">${direction}</span><span class="visually-hidden">${
        direction === "←" ? (lang === "de" ? "Vorheriger Tag" : "Previous day") : (lang === "de" ? "Nächster Tag" : "Next day")
      }</span>`;
      return node;
    }

    function buildList(days, extraClass) {
      const list = document.createElement("ol");
      list.className = `weekdays ${extraClass}`;
      for (const day of days) {
        const li = document.createElement("li");
        const node = document.createElement(day.enabled ? "a" : "span");
        node.className = "day" + (day.selected ? " is-selected" : "") + (day.is_today ? " is-today" : "") + (day.enabled ? "" : " is-disabled");
        if (day.enabled) node.href = `?date=${day.date}`;
        if (day.selected) node.setAttribute("aria-current", "date");
        if (!day.enabled) node.setAttribute("aria-disabled", "true");
        const name = document.createElement("span");
        name.className = "day-name";
        name.textContent = labels[weekdayIndex(day.date)];
        const number = document.createElement("span");
        number.className = "day-number";
        number.textContent = String(day.day);
        node.appendChild(name);
        node.appendChild(number);
        if (day.is_today) {
          const today = document.createElement("span");
          today.className = "visually-hidden";
          today.textContent = lang === "de" ? "heute" : "today";
          node.appendChild(today);
        }
        li.appendChild(node);
        list.appendChild(li);
      }
      return list;
    }

    nav.appendChild(step(data.week.prev, data.week.can_prev, "←"));
    nav.appendChild(buildList(data.week.days, "weekdays-desktop"));
    nav.appendChild(buildList(data.strip || data.week.days, "weekdays-mobile"));
    nav.appendChild(step(data.week.next, data.week.can_next, "→"));
    const previousScroll = old.querySelector(".weekdays-mobile")?.scrollLeft ?? 0;
    old.replaceWith(nav);
    const newList = nav.querySelector(".weekdays-mobile");
    if (newList) newList.scrollLeft = previousScroll;
    centerWeekSelected("smooth");
    syncTodayLink();
  }

  function isMobileWeek() {
    return window.matchMedia("(max-width: 520px)").matches;
  }

  function activeWeekList() {
    const mobile = document.querySelector(".weekdays-mobile");
    const desktop = document.querySelector(".weekdays-desktop");
    return isMobileWeek() && mobile ? mobile : desktop;
  }

  function centerWeekSelected(behavior = "auto") {
    const list = activeWeekList();
    const selected = list && list.querySelector(".day.is-selected");
    if (!list || !selected || list.scrollWidth <= list.clientWidth + 1) return;
    const listRect = list.getBoundingClientRect();
    const cellRect = selected.getBoundingClientRect();
    const target =
      list.scrollLeft +
      (cellRect.left - listRect.left) -
      (list.clientWidth - cellRect.width) / 2;
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const actual = reduceMotion ? "auto" : behavior;
    list.scrollTo({ left: Math.max(0, target), behavior: actual });
    if (actual === "smooth") {
      // The Today button depends on whether the today cell is inside the
      // scroll viewport, so re-check once the scroll settles.
      let done = false;
      const settle = () => {
        if (done) return;
        done = true;
        syncTodayLink();
      };
      list.addEventListener("scrollend", settle, { once: true });
      window.setTimeout(settle, 450);
    }
  }

  function syncTodayLink() {
    const todayLink = document.getElementById("week-today");
    if (!todayLink) return;
    const list = activeWeekList();
    const todayCell = list && list.querySelector(".day.is-today");
    if (!todayCell || !list) {
      todayLink.hidden = false;
      return;
    }
    const listRect = list.getBoundingClientRect();
    const cellRect = todayCell.getBoundingClientRect();
    todayLink.hidden =
      cellRect.left >= listRect.left - 1 && cellRect.right <= listRect.right + 1;
  }

  function bestTimesText(data) {
    const windows = data.best_windows || {};
    const labels = {
      en: { morning: "Morning", noon: "Noon", evening: "Evening" },
      de: { morning: "Vormittag", noon: "Mittag", evening: "Abend" },
    }[lang];
    const bits = [];
    for (const key of ["morning", "noon", "evening"]) {
      if (windows[key]) bits.push(`${labels[key]} ${windows[key].from}–${windows[key].to}`);
    }
    if (!bits.length) return lang === "de" ? "Keine Prognose verfügbar." : "No forecast available.";
    return `${lang === "de" ? "Beste Trainingszeiten" : "Best times"}: ${bits.join("; ")}.`;
  }

  function updateFaq(data) {
    const items = document.querySelectorAll(".faq-item");
    if (items.length < 2) return;
    const date = longDate(data.date);
    let question;
    let answer;
    if (data.is_today) {
      question = lang === "de" ? "Wie voll ist das RWTH GYM gerade?" : "How busy is the RWTH GYM right now?";
      if (data.current && number(data.current.people) != null) {
        const at = clockLabel(data.current.checked_at) || data.current.at || "—";
        answer = lang === "de"
          ? `Die letzte Messung um ${at} Uhr zeigt ${valueLabel(data.current.people)} Personen. Die Zahlen werden einmal pro Minute aktualisiert.`
          : `The latest reading at ${at} shows ${valueLabel(data.current.people)} people. Our numbers are updated once per minute.`;
      } else {
        answer = lang === "de" ? "Für heute liegt noch keine Messung vor." : "There is no reading for today yet.";
      }
    } else if (data.is_future) {
      question = lang === "de"
        ? `Wie voll wird das RWTH GYM am ${date}?`
        : `How busy will the RWTH GYM be on ${date}?`;
      const forecast = isClosed(data)
        ? []
        : (data.forecast || [])
            .filter((point) => {
              const epoch = number(point[0]);
              return epoch != null && insideOpenHours(epoch, data.date);
            })
            .map((point) => Number(point[2]))
            .filter(Number.isFinite);
      const peak = forecast.length ? Math.round(Math.max(...forecast)) : null;
      answer = peak == null
        ? (lang === "de" ? "Für diesen Tag liegt noch keine Prognose vor." : "There is no forecast for this day yet.")
        : (lang === "de"
          ? `Die Prognose erwartet bis zu etwa ${peak} Personen.`
          : `The forecast expects up to about ${peak} people.`);
    } else {
      question = lang === "de"
        ? `Wie voll war das RWTH GYM am ${date}?`
        : `How busy was the RWTH GYM on ${date}?`;
      answer = data.stats && data.stats.peak != null
        ? (lang === "de"
          ? `Am vollsten war es um ${data.stats.peak_at} Uhr mit ${valueLabel(data.stats.peak)} Personen.`
          : `The day peaked at ${valueLabel(data.stats.peak)} people around ${data.stats.peak_at}.`)
        : (lang === "de" ? "Für diesen Tag liegen keine Messwerte vor." : "There are no readings for this day.");
    }
    items[0].querySelector("h3").textContent = question;
    items[0].querySelector("p").textContent = answer;

    const bestQuestion = data.is_today
      ? (lang === "de" ? "Wann ist die beste Trainingszeit im RWTH GYM?" : "When is the best time to visit the RWTH GYM?")
      : data.is_future
        ? (lang === "de" ? `Wann ist die beste Trainingszeit im RWTH GYM am ${date}?` : `When is the best time to visit the RWTH GYM on ${date}?`)
        : (lang === "de" ? `Wann war am wenigsten los im RWTH GYM am ${date}?` : `When was it quietest at the RWTH GYM on ${date}?`);
    items[1].querySelector("h3").textContent = bestQuestion;
    items[1].querySelector("p").textContent = data.is_today || data.is_future
      ? bestTimesText(data)
      : data.stats && data.stats.quietest != null
        ? (lang === "de"
          ? `Am wenigsten los war es um ${data.stats.quietest_at} Uhr mit ${valueLabel(data.stats.quietest)} Personen.`
          : `It was quietest around ${data.stats.quietest_at}, with about ${valueLabel(data.stats.quietest)} people.`)
        : (lang === "de" ? "Für diesen Tag liegen keine Messwerte vor." : "There are no readings for this day.");
  }

  const daySection = document.getElementById("day");
  let navToken = 0;
  let navController = null;
  let refreshTimer = 0;
  let rollingOver = false;

  function setBusy(busy) {
    if (!daySection) return;
    if (busy) daySection.setAttribute("aria-busy", "true");
    else daySection.removeAttribute("aria-busy");
  }

  function focusSelectedDay() {
    const selected = activeWeekList()?.querySelector(".day.is-selected");
    if (selected) selected.focus({ preventScroll: true });
  }

  function applyDay(data, { push = false, focus = false, animate = false, drawChart = true } = {}) {
    if (!data || !data.date) return;
    const url = new URL(location.href);
    if (data.is_today) url.searchParams.delete("date");
    else url.searchParams.set("date", data.date);
    url.hash = "";
    // One history entry per user action, and none when the URL is unchanged
    // (clicking the already selected day).
    if (push && url.toString() !== location.href) {
      history.pushState({ date: data.date }, "", url);
    }
    update(data, { animate, drawChart });
    updateWeek(data);
    if (focus) focusSelectedDay();
  }

  async function navigateTo(date, { push = true, focus = true } = {}) {
    const token = ++navToken;
    if (navController) navController.abort();
    navController = typeof AbortController === "function" ? new AbortController() : null;
    const cached = cachedDay(date);
    let cachedChart = null;
    if (cached) {
      applyDay(cached, { push, focus, animate: true });
      cachedChart = chartSignature(cached);
      if (!cached.is_today) {
        setBusy(false);
        return;
      }
      // Today's cache paints immediately; the refresh below must not push a
      // second history entry. Keep focus on so it survives the week rebuild.
      push = false;
    }
    setBusy(true);
    const query = date ? `?date=${encodeURIComponent(date)}` : "";
    try {
      const response = await fetch(`/api/day${query}`, {
        cache: "no-store",
        headers: { Accept: "application/json" },
        signal: navController ? navController.signal : undefined,
      });
      if (!response.ok) throw new Error("day request failed");
      const data = await response.json();
      if (token !== navToken) return;
      cacheDay(data);
      // If the cached today paint already ran, update it without replaying the
      // chart reveal; skip the second draw when the series did not change.
      const sameChart = cachedChart !== null && cachedChart === chartSignature(data);
      applyDay(data, {
        push,
        focus,
        animate: !cached,
        drawChart: !sameChart,
      });
    } catch (error) {
      if (token !== navToken || (error && error.name === "AbortError")) return;
      if (cached) return;
      const url = new URL(location.href);
      if (date) url.searchParams.set("date", date);
      else url.searchParams.delete("date");
      location.assign(url.toString());
    } finally {
      if (token === navToken) setBusy(false);
    }
  }

  function rollOver() {
    if (rollingOver) return;
    rollingOver = true;
    // Stop refreshing yesterday before the full reload.
    if (refreshTimer) {
      clearInterval(refreshTimer);
      refreshTimer = 0;
    }
    location.assign(langRoot());
  }

  async function refresh() {
    if (rollingOver || !payload || !payload.is_today) return;
    if (todayString() !== payload.date) {
      rollOver();
      return;
    }
    const date = payload.date;
    try {
      const response = await fetch(`/api/day?date=${encodeURIComponent(date)}`, {
        cache: "no-store",
        headers: { Accept: "application/json" },
      });
      if (!response.ok) return;
      const data = await response.json();
      if (rollingOver || !payload || payload.date !== date) return;
      if (todayString() !== payload.date) {
        rollOver();
        return;
      }
      if (data && data.date === date) {
        cacheDay(data);
        update(data);
      }
    } catch {
      // Keep the last server-rendered state when the refresh fails.
    }
  }

  update(payload, { animate: true });
  bindBestWindows();
  centerWeekSelected();
  syncTodayLink();
  window.addEventListener("resize", () => {
    centerWeekSelected();
    syncTodayLink();
  });
  document.addEventListener(
    "scroll",
    (event) => {
      if (
        event.target instanceof Element &&
        event.target.classList.contains("weekdays-mobile")
      ) {
        syncTodayLink();
      }
    },
    true,
  );

  if (svg) {
    svg.addEventListener("focus", focusPoint);
    svg.addEventListener("blur", () => {
      selectedEpoch = null;
      hideSelection();
    });
    svg.addEventListener("keydown", (event) => {
      if (!chart || !chart.points.length) return;
      if (
        !["ArrowLeft", "ArrowRight", "Home", "End", "PageUp", "PageDown", "Escape"].includes(
          event.key,
        )
      ) {
        return;
      }
      if (event.key === "Escape") {
        hideSelection();
        return;
      }
      event.preventDefault();
      const active = selectedEpoch == null ? -1 : nearestIndex(selectedEpoch);
      let index = active;
      if (event.key === "Home") index = 0;
      else if (event.key === "End") index = chart.points.length - 1;
      else if (event.key === "PageUp") index = Math.max(0, active - 6);
      else if (event.key === "PageDown") index = Math.min(chart.points.length - 1, active + 6);
      else if (event.key === "ArrowLeft") index = Math.max(0, active < 0 ? 0 : active - 1);
      else if (event.key === "ArrowRight") {
        index = Math.min(chart.points.length - 1, active < 0 ? 0 : active + 1);
      }
      showSelection(index, "keyboard");
    });
  }

  if (typeof ResizeObserver === "function") {
    let frame = 0;
    const observer = new ResizeObserver(() => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        if (svg.clientWidth !== lastWidth || svg.clientHeight !== lastHeight) {
          draw(payload);
        }
      });
    });
    observer.observe(svg);
  }

  if (payload.is_today) {
    refresh();
    refreshTimer = setInterval(() => {
      if (!document.hidden) refresh();
    }, 60_000);
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) refresh();
    });
    document.addEventListener("gymstats:refresh", refresh);
  }

  document.addEventListener("click", (event) => {
    if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const link = event.target.closest("a.day, a.week-step, a.today-jump");
    if (!link) return;
    const url = new URL(link.href, location.href);
    event.preventDefault();
    navigateTo(url.searchParams.get("date"));
  });

  window.addEventListener("popstate", () => {
    const date = new URL(location.href).searchParams.get("date");
    navigateTo(date, { push: false, focus: true });
  });
})();
