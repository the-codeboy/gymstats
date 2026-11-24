(() => {
  "use strict";

  const NS = "http://www.w3.org/2000/svg";
  const TIME_ZONE = "Europe/Berlin";
  const initial = document.getElementById("initial-data");
  if (!initial) return;
  let payload;
  try {
    payload = JSON.parse(initial.textContent);
  } catch (error) {
    console.error("Could not parse initial data", error);
    return;
  }

  const lang = document.documentElement.lang === "de" ? "de" : "en";
  const svg = document.getElementById("chart-svg");
  const figure = document.getElementById("chart");
  const tooltip = document.getElementById("chart-tooltip");
  const fmtTime = new Intl.DateTimeFormat(lang === "de" ? "de-DE" : "en-GB", {
    timeZone: TIME_ZONE,
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  });
  const fmtDate = new Intl.DateTimeFormat(lang === "de" ? "de-DE" : "en-GB", {
    timeZone: TIME_ZONE,
    weekday: "long",
    day: "numeric",
    month: "long",
    year: "numeric",
  });

  function el(name, attrs = {}) {
    const node = document.createElementNS(NS, name);
    for (const [key, value] of Object.entries(attrs)) {
      node.setAttribute(key, String(value));
    }
    return node;
  }

  function number(value) {
    return Number.isFinite(Number(value)) ? Number(value) : null;
  }

  function timeLabel(epoch) {
    return fmtTime.format(new Date(epoch));
  }

  function valueLabel(value) {
    return value == null ? "—" : `${Math.round(value)}`;
  }

  function xFor(epoch, x0, x1, range) {
    const ratio = (epoch - range.start) / (range.end - range.start);
    return x0 + Math.max(0, Math.min(1, ratio)) * (x1 - x0);
  }

  function draw(data) {
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    const width = 1000;
    const height = 360;
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    const margins = { left: 42, right: 16, top: 18, bottom: 30 };
    const x0 = margins.left;
    const x1 = width - margins.right;
    const y0 = margins.top;
    const y1 = height - margins.bottom;
    const range = data.window || { start: Date.now() - 6 * 3600e3, end: Date.now() + 18 * 3600e3 };
    const maxValue = Math.max(
      200,
      ...(data.actual || []).map((p) => number(p[1]) || 0),
      ...(data.forecast || []).map((p) => number(p[3]) || 0),
    );
    const yMax = Math.min(240, Math.ceil(maxValue / 50) * 50);
    const yFor = (value) => y1 - (Math.max(0, Math.min(yMax, value)) / yMax) * (y1 - y0);
    const xForTime = (epoch) => xFor(epoch, x0, x1, range);

    const grid = el("g", { "aria-hidden": "true" });
    for (let value = 0; value <= yMax; value += 50) {
      const y = yFor(value);
      grid.appendChild(el("line", { class: "grid-line", x1: x0, x2: x1, y1: y, y2: y }));
      const label = el("text", { class: "axis-label axis-label-y", x: x0 - 9, y: y + 4 });
      label.textContent = String(value);
      grid.appendChild(label);
    }
    for (let i = 0; i <= 6; i += 1) {
      const epoch = range.start + ((range.end - range.start) * i) / 6;
      const x = xForTime(epoch);
      grid.appendChild(el("line", { class: "grid-line", x1: x, x2: x, y1: y0, y2: y1, opacity: i === 0 || i === 6 ? 1 : 0.4 }));
      const label = el("text", { class: "axis-label axis-label-x", x, y: y1 + 19 });
      label.textContent = timeLabel(epoch);
      grid.appendChild(label);
    }
    svg.appendChild(grid);

    const actualPoints = (data.actual || [])
      .map((p) => [Number(p[0]), number(p[1])])
      .filter((p) => Number.isFinite(p[0]) && p[1] != null && p[0] >= range.start && p[0] <= range.end);
    const forecastPoints = (data.forecast || [])
      .map((p) => [Number(p[0]), number(p[1]), number(p[2]), number(p[3])])
      .filter((p) => Number.isFinite(p[0]) && p[2] != null && p[0] >= range.start && p[0] <= range.end);

    if (!actualPoints.length && !forecastPoints.length) {
      const note = el("text", { class: "empty-note", x: (x0 + x1) / 2, y: (y0 + y1) / 2 });
      note.textContent = lang === "de" ? "Keine Messwerte" : "No readings";
      svg.appendChild(note);
      bindHover([], []);
      return;
    }

    if (forecastPoints.length) {
      const band = el("path", { class: "forecast-band" });
      const forward = forecastPoints.map((p) => `${xForTime(p[0])},${yFor(p[1])}`);
      const backward = forecastPoints.slice().reverse().map((p) => `${xForTime(p[0])},${yFor(p[3])}`);
      band.setAttribute("d", `M${forward.join("L")}L${backward.join("L")}Z`);
      svg.appendChild(band);

      const linePath = el("path", { class: "forecast-path" });
      linePath.setAttribute("d", forecastPoints.map((p, i) => `${i ? "L" : "M"}${xForTime(p[0])},${yFor(p[2])}`).join(""));
      svg.appendChild(linePath);
    }

    // Break the observed line on missing 5-minute slots.
    const segments = [];
    let current = [];
    for (const point of actualPoints) {
      current.push(point);
      const nextIndex = actualPoints.indexOf(point) + 1;
      const next = actualPoints[nextIndex];
      if (!next || next[0] - point[0] > 20 * 60e3) {
        if (current.length) segments.push(current);
        current = [];
      }
    }
    const actualGroup = el("g");
    for (const segment of segments) {
      if (segment.length === 1) {
        actualGroup.appendChild(el("circle", { cx: xForTime(segment[0][0]), cy: yFor(segment[0][1]), r: 2.5, fill: "var(--ink)" }));
        continue;
      }
      const path = el("path", { class: "actual-path" });
      path.setAttribute("d", segment.map((p, i) => `${i ? "L" : "M"}${xForTime(p[0])},${yFor(p[1])}`).join(""));
      actualGroup.appendChild(path);
    }
    svg.appendChild(actualGroup);

    if (data.is_today && data.now >= range.start && data.now <= range.end) {
      const nowX = xForTime(data.now);
      svg.appendChild(el("line", { class: "now-line", x1: nowX, x2: nowX, y1: y0, y2: y1 }));
      const before = actualPoints.filter((p) => p[0] <= data.now);
      if (before.length) {
        const last = before[before.length - 1];
        svg.appendChild(el("circle", { class: "now-dot", cx: xForTime(last[0]), cy: yFor(last[1]), r: 4.5 }));
      }
      const nowLabel = el("text", { class: "axis-label axis-label-y", x: nowX + 5, y: y0 + 10, "text-anchor": "start" });
      nowLabel.textContent = lang === "de" ? "jetzt" : "now";
      svg.appendChild(nowLabel);
    }

    bindHover(actualPoints, forecastPoints);
  }

  function nearestPoint(points, epoch) {
    let best = null;
    let bestDistance = Infinity;
    for (const point of points) {
      const distance = Math.abs(point[0] - epoch);
      if (distance < bestDistance) {
        bestDistance = distance;
        best = point;
      }
    }
    return bestDistance <= 16 * 60e3 ? best : null;
  }

  function bindHover(actual, forecast) {
    const old = svg.querySelector(".hover-layer");
    if (old) old.remove();
    if (!actual.length && !forecast.length) return;
    const layer = el("g", { class: "hover-layer" });
    const line = el("line", { class: "hover-line", y1: 18, y2: 330 });
    line.setAttribute("visibility", "hidden");
    const dot = el("circle", { class: "hover-dot", r: 4 });
    dot.setAttribute("visibility", "hidden");
    layer.appendChild(line);
    layer.appendChild(dot);
    svg.appendChild(layer);
    const rect = el("rect", { x: 42, y: 18, width: 942, height: 312, fill: "transparent" });
    rect.style.pointerEvents = "all";
    layer.appendChild(rect);

    function update(event) {
      const bounds = svg.getBoundingClientRect();
      const scale = 1000 / bounds.width;
      const x = (event.clientX - bounds.left) * scale;
      const range = payload.window;
      const epoch = range.start + ((x - 42) / 942) * (range.end - range.start);
      const observed = nearestPoint(actual, epoch);
      const predicted = nearestPoint(forecast, epoch);
      const chosen = observed || predicted;
      if (!chosen) {
        line.setAttribute("visibility", "hidden");
        dot.setAttribute("visibility", "hidden");
        tooltip.hidden = true;
        return;
      }
      const px = xFor(chosen[0], 42, 984, range);
      line.setAttribute("x1", px);
      line.setAttribute("x2", px);
      line.setAttribute("visibility", "visible");
      dot.setAttribute("cx", px);
      dot.setAttribute("cy", observed ? yForValue(observed[1]) : yForValue(chosen[2]));
      dot.setAttribute("visibility", "visible");
      tooltip.hidden = false;
      tooltip.replaceChildren();
      const title = document.createElement("strong");
      title.textContent = timeLabel(chosen[0]);
      tooltip.appendChild(title);
      const detail = document.createElement("span");
      if (observed) {
        detail.textContent = `${valueLabel(observed[1])} ${lang === "de" ? "Personen" : "people"}`;
      } else {
        const band = `${valueLabel(chosen[1])}–${valueLabel(chosen[3])}`;
        detail.textContent = `${valueLabel(chosen[2])} ${lang === "de" ? "erwartet" : "expected"} (${band})`;
      }
      tooltip.appendChild(detail);
      const figureBounds = figure.getBoundingClientRect();
      const left = Math.min(Math.max(8, event.clientX - figureBounds.left + 12), figureBounds.width - 150);
      const top = Math.max(8, event.clientY - figureBounds.top - 52);
      tooltip.style.left = `${left}px`;
      tooltip.style.top = `${top}px`;
    }

    function yForValue(value) {
      const yMax = Math.min(240, Math.ceil(Math.max(200, ...actual.map((p) => p[1] || 0), ...forecast.map((p) => p[3] || 0)) / 50) * 50);
      return 330 - (Math.max(0, Math.min(yMax, value)) / yMax) * 312;
    }

    rect.addEventListener("pointermove", update);
    rect.addEventListener("pointerdown", update);
    rect.addEventListener("pointerleave", () => {
      line.setAttribute("visibility", "hidden");
      dot.setAttribute("visibility", "hidden");
      tooltip.hidden = true;
    });
  }

  function updateUI(data) {
    payload = data;
    const current = data.current;
    const count = document.getElementById("current-count");
    const verdict = document.getElementById("current-verdict");
    const at = document.getElementById("current-at");
    if (current) {
      if (count) count.textContent = String(Math.round(current.people));
      if (verdict) {
        const labels = {
          busier: lang === "de" ? "voller als üblich" : "busier than usual",
          quieter: lang === "de" ? "ruhiger als üblich" : "quieter than usual",
          typical: lang === "de" ? "etwa wie üblich" : "about typical",
          closed: lang === "de" ? "geschlossen" : "closed",
        };
        verdict.textContent = labels[current.verdict] || labels.typical;
      }
      if (at) at.textContent = `${lang === "de" ? "Letzte Messung" : "Last reading"} ${current.at}`;
    }
    const stats = data.stats || {};
    const set = (id, value) => {
      const node = document.getElementById(id);
      if (node) node.textContent = value;
    };
    set("stat-peak", stats.peak == null ? "—" : `${Math.round(stats.peak)} ${lang === "de" ? "um" : "at"} ${stats.peak_at || "—"}`);
    set("stat-average", stats.average == null ? "—" : String(Math.round(stats.average)));
    const lastWeek = data.last_week || {};
    set("stat-last-week", lastWeek.average == null ? "—" : String(Math.round(lastWeek.average)));
    set("stat-quiet", stats.quietest_at || "—");
    const best = data.best_time;
    set("best-text", best ? `${best.quiet_at} · ${lang === "de" ? "ca." : "about"} ${best.quiet_value} ${lang === "de" ? "Personen" : "people"}` : (lang === "de" ? "Keine Prognose verfügbar" : "No forecast available yet"));
    const meta = data.forecast_meta;
    set("forecast-meta", meta ? `${meta.kind} · ${String(meta.generated_at).slice(0, 16).replace("T", " ")} · ${meta.model_version}` : (lang === "de" ? "Noch keine Prognose" : "No forecast yet"));
    const dateLine = document.getElementById("pretty-date");
    if (dateLine) {
      const d = new Date(`${data.date}T12:00:00`);
      dateLine.textContent = `${fmtDate.format(d)}${data.is_today ? " · " : ""}`;
      if (data.is_today) {
        const live = document.createElement("span");
        live.className = "live-mark";
        live.textContent = "live";
        dateLine.appendChild(live);
      }
    }
    draw(data);
  }

  function refresh() {
    if (!payload.is_today) return;
    fetch(`/api/day?date=${encodeURIComponent(payload.date)}`, { cache: "no-cache", headers: { Accept: "application/json" } })
      .then((response) => (response.ok ? response.json() : null))
      .then((data) => {
        if (data) updateUI(data);
      })
      .catch(() => {});
  }

  draw(payload);
  if (payload.is_today) {
    setInterval(refresh, 60_000);
  }
})();
