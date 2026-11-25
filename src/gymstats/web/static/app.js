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

  const svg = document.getElementById("chart-svg");
  const reading = document.querySelector(".reading");
  const tooltip = document.getElementById("chart-tooltip");
  const live = document.getElementById("chart-live");
  const lang = document.documentElement.lang === "de" ? "de" : "en";
  const locale = lang === "de" ? "de-DE" : "en-GB";
  const strings = {
    en: {
      peopleInGym: "people in the gym",
      peopleAtForecastPeak: "people at the forecast peak",
      peakHeadcount: "peak headcount",
      noReadings: "no readings",
      lastReading: "Last reading",
      at: "at",
      around: "Around",
      people: "people",
      observed: "people observed",
      expected: "people expected",
      range: "80% range",
      modelForecast: "Model forecast generated at",
      baselineForecast: "Seasonal baseline generated at",
      recentForecast: "Forecast generated from recent data.",
      closed: "outside opening hours",
      typical: (weekday) => `about typical for a ${weekday} at this time`,
      busier: (percent, weekday) => `busier than ${percent} of recent ${weekday} readings at this time`,
      quieter: (percent, weekday) => `quieter than ${percent} of recent ${weekday} readings at this time`,
      stale: "reading may be out of date",
      noData: "There is no data for this day.",
    },
    de: {
      peopleInGym: "Personen im Gym",
      peopleAtForecastPeak: "Personen zur erwarteten Spitze",
      peakHeadcount: "Personen zur Tagesspitze",
      noReadings: "keine Messwerte",
      lastReading: "Letzte Messung",
      at: "um",
      around: "Gegen",
      people: "Personen",
      observed: "Personen gemessen",
      expected: "Personen erwartet",
      range: "80-%-Spanne",
      modelForecast: "Modellprognose, erstellt um",
      baselineForecast: "Saisonale Basisprognose, erstellt um",
      recentForecast: "Prognose aus aktuellen Daten.",
      closed: "außerhalb der Öffnungszeiten",
      typical: (weekday) => `etwa wie üblich am ${weekday} um diese Zeit`,
      busier: (percent, weekday) => `voller als ${percent} der letzten Messwerte am ${weekday} um diese Zeit`,
      quieter: (percent, weekday) => `ruhiger als ${percent} der letzten Messwerte am ${weekday} um diese Zeit`,
      stale: "Messung eventuell veraltet",
      noData: "Für diesen Tag liegen keine Daten vor.",
    },
  }[lang];

  const fmtTime = new Intl.DateTimeFormat(locale, {
    timeZone: TIME_ZONE,
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  });
  const fmtNumber = new Intl.NumberFormat(locale, { maximumFractionDigits: 0 });
  const fmtWeekday = new Intl.DateTimeFormat(locale, {
    timeZone: TIME_ZONE,
    weekday: "long",
  });
  const fmtParts = new Intl.DateTimeFormat("en-GB", {
    timeZone: TIME_ZONE,
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  });
  const weekday = fmtWeekday.format(new Date(`${payload.date}T12:00:00Z`));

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

  function insideOpenHours(epoch, dateString) {
    const parts = fmtParts.formatToParts(new Date(epoch));
    const hour = Number(parts.find((part) => part.type === "hour")?.value ?? "0");
    const minute = Number(parts.find((part) => part.type === "minute")?.value ?? "0");
    const [start, end] = openHours(dateString);
    const value = hour + minute / 60;
    return value >= start && value < end;
  }

  function forecastSummary(data) {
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
    let quiet = points[0];
    let peak = points[0];
    let total = 0;
    for (const point of points) {
      if (point[1] < quiet[1]) quiet = point;
      if (point[1] > peak[1]) peak = point;
      total += point[1];
    }
    return {
      quiet_at: timeLabel(quiet[0]),
      quiet_value: quiet[1],
      peak_at: timeLabel(peak[0]),
      peak_value: peak[1],
      average: total / points.length,
    };
  }

  function quietestActual(data) {
    let best = null;
    for (const entry of data.actual || []) {
      const epoch = number(entry[0]);
      const value = number(entry[1]);
      if (epoch == null || value == null) continue;
      if (!insideOpenHours(epoch, data.date)) continue;
      if (!best || value < best.value) best = { epoch, value };
    }
    return best
      ? { quiet_at: timeLabel(best.epoch), quiet_value: best.value }
      : null;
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

  function percentileLine(current) {
    const verdict = current.verdict || "typical";
    const percentile = number(current.percentile);
    if (verdict === "closed") return strings.closed;
    if (percentile == null) {
      if (verdict === "busier") return strings.typical(weekday);
      if (verdict === "quieter") return strings.typical(weekday);
      return strings.typical(weekday);
    }
    const percent = lang === "de" ? `${percentile} %` : `${percentile}%`;
    if (verdict === "busier") return strings.busier(percent, weekday);
    if (verdict === "quieter") {
      const inverse = lang === "de" ? `${100 - percentile} %` : `${100 - percentile}%`;
      return strings.quieter(inverse, weekday);
    }
    return strings.typical(weekday);
  }

  function readingFor(data) {
    const current = data.current || null;
    const stats = data.stats || {};
    const forecast = forecastSummary(data);
    if (data.is_today && current && number(current.people) != null) {
      let meta = `${strings.lastReading} ${current.at || "—"}, ${percentileLine(current)}`;
      if (current.stale) meta += `, ${strings.stale}`;
      return { kind: "current", value: valueLabel(current.people), unit: strings.peopleInGym, meta };
    }
    if ((data.is_today || data.is_future) && forecast) {
      return {
        kind: "forecast",
        value: valueLabel(forecast.peak_value),
        unit: strings.peopleAtForecastPeak,
        meta: `${strings.around} ${forecast.peak_at}`,
      };
    }
    if (number(stats.peak) != null) {
      const average = number(stats.average);
      let meta = `${strings.at} ${stats.peak_at || "—"}`;
      if (average != null) meta += `, ${strings.peakHeadcount} ${valueLabel(average)}`;
      return {
        kind: "past",
        value: valueLabel(stats.peak),
        unit: strings.peakHeadcount,
        meta,
      };
    }
    return { kind: "none", value: "—", unit: strings.noReadings, meta: strings.noData };
  }

  function updateReading(data) {
    if (!reading) return;
    const view = readingFor(data);
    reading.className = `reading is-${view.kind}`;
    setText("current-count", view.value);
    setText("current-unit", view.unit);
    setText("current-meta", view.meta);
  }

  function updateLiveTag(data) {
    const line = document.querySelector(".date-line");
    if (!line) return;
    let tag = line.querySelector(".live-tag");
    const shouldShow = Boolean(data.is_today && data.current);
    if (shouldShow && reading) {
      reading.setAttribute("aria-live", "polite");
      reading.setAttribute("aria-atomic", "true");
    }
    if (shouldShow && !tag) {
      tag = document.createElement("span");
      tag.className = "live-tag";
      tag.textContent = "Live";
      line.appendChild(tag);
    } else if (!shouldShow && tag) {
      tag.remove();
    }
  }

  function updateStats(data) {
    const stats = data.stats || {};
    const forecast = forecastSummary(data);
    const forecastOnly = Boolean(forecast) && (data.is_future || (data.is_today && !data.current));
    const observed = number(stats.peak);
    const peak = forecastOnly ? forecast.peak_value : observed;
    const peakAt = forecastOnly ? forecast.peak_at : stats.peak_at;
    setText(
      "stat-peak",
      peak == null ? "—" : `${valueLabel(peak)} ${strings.at} ${peakAt || "—"}`,
    );
    const average = forecastOnly ? forecast.average : number(stats.average);
    setText("stat-average", average == null ? "—" : valueLabel(average));
    const lastWeek = data.last_week || {};
    setText(
      "stat-last-week",
      number(lastWeek.average) == null ? "—" : valueLabel(lastWeek.average),
    );
    const quiet = forecastOnly ? forecast : quietestActual(data);
    setText(
      "stat-quiet",
      quiet == null ? "—" : `${valueLabel(quiet.quiet_value)} ${strings.at} ${quiet.quiet_at}`,
    );
  }

  function updateBest(data) {
    const line = document.querySelector(".quiet-line");
    if (!line) return;
    const forecast = forecastSummary(data);
    const visible = Boolean(forecast) && (data.is_today || data.is_future);
    line.hidden = !visible;
    if (!visible) return;
    const text = document.getElementById("best-text");
    if (text) {
      text.textContent = `${forecast.quiet_at}, ${
        lang === "de" ? "etwa" : "about"
      } ${valueLabel(forecast.quiet_value)} ${strings.people}`;
    }
  }

  function forecastNote(data) {
    const meta = data.forecast_meta;
    const hasForecast = Array.isArray(data.forecast) && data.forecast.length > 0;
    if (!hasForecast || !meta) return "";
    const generated = meta.generated_at ? timeLabel(new Date(meta.generated_at).getTime()) : null;
    if (meta.kind === "baseline" && generated) {
      return `${strings.baselineForecast} ${generated}.`;
    }
    if (meta.kind === "model" && generated) {
      return `${strings.modelForecast} ${generated}.`;
    }
    return strings.recentForecast;
  }

  function updateNotes(data) {
    const stats = data.stats || {};
    const observed = number(stats.observed) || 0;
    const coverage = number(stats.coverage);
    let statsNote = "";
    if (observed > 0) {
      statsNote = `${fmtNumber.format(observed)} ${lang === "de" ? "Messwerte" : "readings"}`;
      if (coverage != null) {
        statsNote +=
          lang === "de"
            ? `, ${Math.round(coverage * 100)} % des Tages abgedeckt`
            : `, ${Math.round(coverage * 100)}% of the day covered`;
      }
    }
    const note = document.getElementById("stats-note");
    const statsNode = document.getElementById("stats-note-text");
    const forecastNode = document.getElementById("forecast-meta");
    if (statsNode) statsNode.textContent = statsNote;
    if (forecastNode) forecastNode.textContent = forecastNote(data);
    if (note) note.hidden = !statsNote && !forecastNote(data);
  }

  function updateTable(data) {
    const actualByTime = new Map();
    for (const point of data.actual || []) {
      const epoch = number(point[0]);
      const value = number(point[1]);
      if (epoch != null && value != null) actualByTime.set(timeLabel(epoch), value);
    }
    const forecastByTime = new Map();
    for (const point of data.forecast || []) {
      const epoch = number(point[0]);
      const value = number(point[2]);
      if (epoch != null && value != null) forecastByTime.set(timeLabel(epoch), value);
    }
    document.querySelectorAll(".data-table tbody tr").forEach((row) => {
      const time = row.querySelector("th");
      const cells = row.querySelectorAll("td");
      if (!time || cells.length < 2) return;
      const key = time.textContent.trim();
      const actual = actualByTime.get(key);
      const forecast = forecastByTime.get(key);
      cells[0].textContent = actual == null ? "—" : valueLabel(actual);
      cells[1].textContent = forecast == null ? "—" : valueLabel(forecast);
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
      if (point.p10 != null && point.p90 != null) {
        details.push(`${strings.range} ${valueLabel(point.p10)}–${valueLabel(point.p90)}`);
      }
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
    const fallback = chart.points[chart.points.length - 1].epoch;
    const index = nearestIndex(selectedEpoch == null ? fallback : selectedEpoch);
    if (index >= 0) showSelection(index, "keyboard");
  }

  function draw(data) {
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
      data.window && data.window.end > data.window.start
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
    for (const point of data.forecast || []) {
      const epoch = number(point[0]);
      const p10 = number(point[1]);
      const p50 = number(point[2]);
      const p90 = number(point[3]);
      if (
        epoch != null &&
        p50 != null &&
        epoch >= range.start &&
        epoch <= range.end
      ) {
        forecastPoints.push([epoch, p10 == null ? p50 : p10, p50, p90 == null ? p50 : p90]);
      }
    }

    const values = actualPoints.map((point) => point[1]);
    for (const point of forecastPoints) values.push(point[3]);
    const maxValue = Math.max(50, ...values);
    const yMax = Math.max(100, Math.ceil(maxValue / 50) * 50);
    const xForTime = (epoch) =>
      x0 + Math.max(0, Math.min(1, (epoch - range.start) / (range.end - range.start))) * (x1 - x0);
    const yForValue = (value) =>
      y1 - (Math.max(0, Math.min(yMax, value)) / yMax) * (y1 - y0);

    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    while (svg.firstChild) svg.removeChild(svg.firstChild);

    const defs = el("defs");
    const clip = el("clipPath", { id: "chart-plot-clip" });
    clip.appendChild(el("rect", { x: x0, y: y0, width: x1 - x0, height: y1 - y0 }));
    defs.appendChild(clip);
    svg.appendChild(defs);

    const grid = el("g", { "aria-hidden": "true" });
    for (let value = 0; value <= yMax; value += 50) {
      const y = yForValue(value);
      grid.appendChild(el("line", { class: "grid-line", x1: x0, x2: x1, y1: y, y2: y }));
      const label = el("text", { class: "axis-label axis-label-y", x: x0 - 8, y: y + 4 });
      label.textContent = String(value);
      grid.appendChild(label);
    }
    const hourStep = compact ? 6 : 3;
    const hours = (range.end - range.start) / 3600e3;
    for (let offset = 0; offset <= hours + 0.01; offset += hourStep) {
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
    svg.appendChild(grid);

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
        xForTime,
        yForValue,
      };
      return;
    }

    if (forecastPoints.length >= 2) {
      const band = el("path", { class: "forecast-band", "clip-path": "url(#chart-plot-clip)" });
      const lower = forecastPoints.map((point) => `${xForTime(point[0])},${yForValue(point[1])}`);
      const upper = forecastPoints
        .slice()
        .reverse()
        .map((point) => `${xForTime(point[0])},${yForValue(point[3])}`);
      band.setAttribute("d", `M${lower.join("L")}L${upper.join("L")}Z`);
      svg.appendChild(band);

      const line = el("path", { class: "forecast-path", "clip-path": "url(#chart-plot-clip)" });
      line.setAttribute(
        "d",
        forecastPoints
          .map((point, index) => `${index ? "L" : "M"}${xForTime(point[0])},${yForValue(point[2])}`)
          .join(""),
      );
      svg.appendChild(line);
    } else if (forecastPoints.length === 1) {
      const point = forecastPoints[0];
      svg.appendChild(
        el("circle", {
          class: "forecast-dot",
          cx: xForTime(point[0]),
          cy: yForValue(point[2]),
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
    svg.appendChild(actualGroup);

    if (data.is_today && number(data.now) != null && data.now >= range.start && data.now <= range.end) {
      const nowX = xForTime(data.now);
      svg.appendChild(el("line", { class: "now-line", x1: nowX, x2: nowX, y1: y0, y2: y1 }));
      const before = actualPoints.filter((point) => point[0] <= data.now);
      if (before.length) {
        const last = before[before.length - 1];
        svg.appendChild(
          el("circle", {
            class: "now-dot",
            cx: xForTime(last[0]),
            cy: yForValue(last[1]),
            r: 4,
          }),
        );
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

    const merged = new Map();
    for (const point of actualPoints) {
      merged.set(point[0], { epoch: point[0], actual: point[1], p10: null, p50: null, p90: null });
    }
    for (const point of forecastPoints) {
      const existing = merged.get(point[0]);
      if (existing) {
        existing.p10 = point[1];
        existing.p50 = point[2];
        existing.p90 = point[3];
      } else {
        merged.set(point[0], {
          epoch: point[0],
          actual: null,
          p10: point[1],
          p50: point[2],
          p90: point[3],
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
      xForTime,
      yForValue,
      hoverLine,
      hoverDot,
      tooltip,
      svg,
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

  function update(data) {
    if (!data || data.date !== payload.date) return;
    payload = data;
    updateLiveTag(data);
    updateReading(data);
    updateStats(data);
    updateBest(data);
    updateNotes(data);
    updateTable(data);
    draw(data);
  }

  async function refresh() {
    if (!payload || !payload.is_today) return;
    try {
      const response = await fetch(`/api/day?date=${encodeURIComponent(payload.date)}`, {
        cache: "no-store",
        headers: { Accept: "application/json" },
      });
      if (!response.ok) return;
      const data = await response.json();
      if (data && data.date === payload.date) update(data);
    } catch {
      // Keep the last server-rendered state when the refresh fails.
    }
  }

  draw(payload);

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
    setInterval(() => {
      if (!document.hidden) refresh();
    }, 60_000);
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) refresh();
    });
    document.addEventListener("gymstats:refresh", refresh);
  }
})();
