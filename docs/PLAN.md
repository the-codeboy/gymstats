# Gymstats v2 — implementation plan

## Goal

Make the RWTH GYM site fast, pleasant to use, searchable, and genuinely
predictive:

1. Serve day views from cache; forecasts are recomputed hourly when idle and
   every 5 minutes while someone is using the site.
2. Replace the Bootstrap/chart.js page with a small, intentional,
   typography-led site that does not read as a template.
3. Replace the GAN with a quantile gradient-boosting model using the full
   historical series, weather, RWTH term dates and holidays.  Keep an optional
   GPU/PyTorch candidate for the server; retraining must be low-priority and
   bounded.
4. Technical + on-page SEO, structured data, sitemap/robots, social cards.
5. Verify with unit tests, backtests and Playwright.

## Working agreements

- Base branch: `improve/gymstats-v2`
- Each feature gets a worktree + branch. Commit early, commit often.
- Do not touch another feature's files. If an interface must change, keep it
  backwards compatible or call it out in the final message.
- Run `uv sync` once per worktree; use `uv run ...` (uv is at
  `~/.local/bin/uv`). Do not commit `.venv`, databases, model binaries or
  `var/`.
- Python package lives under `src/gymstats`. Tests under `tests/`.
- Use the local skills in `.agents/skills/` (frontend-design, apple-design,
  seo) where relevant.
- Acceptance: `uv run pytest`, `uv run ruff check .`, and a local smoke run of
  the web app.

## Shared foundation (already committed)

- `src/gymstats/config.py` — env-driven settings, paths, timezone.
- `src/gymstats/db.py` — SQLite access, weather tables, indexes, watermark,
  dedupe/compaction.
- `src/gymstats/data.py` — 5/10-minute series, robust seasonal profiles,
  day summaries.
- `src/gymstats/calendar.py` — RWTH lecture periods, NRW holidays, closures,
  carnival, exam/break features.
- `src/gymstats/weather.py` — Open-Meteo archive + forecast sync and aligned
  features.
- `src/gymstats/features.py` — calendar/time/weather/lag/nowcast feature
  builder with leakage guards.
- `src/gymstats/forecast/*` — GBM quantile artifact, baseline fallback,
  prediction service, trainer, low-priority retrain loop.
- `src/gymstats/web/*` — Flask factory, day payload, forecast cache/scheduler,
  SEO copy/JSON-LD, template, SVG chart, CSS.
- `src/gymstats/scraper.py`, `cli.py`.
- `main.py` / `server.py` are compatibility wrappers.
- `legacy/` keeps the old GAN and template for reference only.

### API contract (`GET /api/day?date=YYYY-MM-DD`)

```json
{
  "date": "2026-11-24",
  "weekday": "Tuesday",
  "weekday_short": "Tue",
  "is_today": true,
  "is_future": false,
  "window": {"start": 0, "end": 0},
  "now": 0,
  "actual": [[epoch_ms, 12.5], [epoch_ms, null]],
  "forecast": [[epoch_ms, p10, p50, p90]],
  "forecast_meta": {
    "generated_at": "...", "model_version": "...", "kind": "model|baseline", "origin": "..."
  },
  "current": {"people": 87.0, "at": "18:37", "percentile": 82, "verdict": "busier", "stale": false},
  "stats": {"peak": 143.0, "peak_at": "18:20", "average": 88.1, "quietest": 12.0, "quietest_at": "07:00", "observed": 210, "coverage": 0.73},
  "last_week": {"average": 81.0, ...},
  "best_time": {"quiet_at": "21:30", "quiet_value": 34, "peak_at": "18:30", "peak_value": 140, "window_end": "23:50"},
  "week": {"start": "...", "end": "...", "days": [{"date": "...", "weekday": "Mon", "day": 23, "selected": false, "is_today": false, "enabled": true, "has_data": true}], "prev": "...", "next": "...", "can_prev": true, "can_next": false},
  "range": {"first": "...", "last": "...", "forecast_through": "..."},
  "updated_at": "...",
  "latest_value": 24,
  "source": "https://..."
}
```

Keep this shape stable. Additive fields are fine.

## Feature workstreams

### 1. Frontend + SEO (`feat/frontend-seo`)

Files you own:
`src/gymstats/web/templates/*`, `src/gymstats/web/static/*`,
`src/gymstats/web/seo.py`, `tests/test_seo.py`, `tests/e2e/*`.

Requirements:
- Read `.agents/skills/frontend-design/SKILL.md`,
  `.agents/skills/apple-design/SKILL.md`,
  `.agents/skills/seo/SKILL.md` and the structured-data reference.
- Mobile-first, accessible, no external CDN. Self-hosted Archivo already in
  `static/fonts`.
- Keep the current server-rendered content and the JSON-LD/FAQ/canonical/
  hreflang/OG work; improve it. Add `og.png` (1200×630) and an SVG favicon if
  useful.
- Visual direction: subject is a university weight room, not a SaaS product.
  Avoid cream+serif+terracotta, dark+acid green, rounded card grids, shadows,
  all-caps eyebrows, gradients and other common generated-design tells.
- The chart is hand-built SVG in `static/app.js`; refine it. Support keyboard
  and touch, reduced motion, dark/light if you decide it is justified.
- Server-rendered `<h1>`, intro, stats, FAQ and half-hour table must remain
  crawlable. No JS-only content for the main copy.
- Playwright: desktop + mobile screenshots, day/week navigation, German page,
  current reading, chart paths/band, console errors, no horizontal overflow,
  JSON-LD parses, canonical/hreflang present.
- Lighthouse SEO ≥ 95 and accessibility ≥ 95 if runnable; report any
  remaining issues honestly.

### 2. Forecast + data enrichment (`feat/forecast-model`)

Files you own:
`src/gymstats/features.py`, `weather.py`, `calendar.py`, `data.py`,
`src/gymstats/forecast/*`, `tests/test_features.py`,
`tests/test_forecast*.py`, `reports/backtest.json`, `docs/model.md`.

Requirements:
- Read `docs/RESEARCH.md`.
- Fix and extend weather sync: archive, recent forecast, previous-runs for
  lead-time-honest backtests, daily aggregates, missing-data flags.
- Calendar: verify the semester table and holidays; keep it easy to update.
- Features: weather forecast (not observed future) for production, origin
  nowcast, same-slot 1/2/3/7/14/21/28-day lags masked correctly, RWTH
  calendar, holidays, exam periods, carnival, closures. Prevent leakage.
- Model: quantile GBM (P10/P50/P90) as the production baseline; calibrate the
  80% interval with split-conformal residuals. Aim to beat both the seasonal
  profile and same-weekday-last-week baseline on MAE and MASE.
- Add an optional PyTorch quantile MLP or sequence model with `torch` imported
  lazily. Device selection: CUDA → XPU (Intel iGPU) → MPS → CPU. Training on
  CPU must remain useful; GPU must be automatic when present. Use limited
  threads, nice priority, bounded epochs and early stopping. Ensemble only if
  validation says it helps.
- Retrainer: `gymstats retrain --once` / `--daemon`, incremental-friendly,
  atomic artifact writes, metrics report, CPU-time cap, no more than ~2
  threads and low priority by default.
- Backtest: rolling-origin holdout, by horizon, weekday/weekend, lecture/break,
  with weather ablation and weather-lead ablation. Report MAE, RMSE, MASE,
  pinball loss, interval coverage/width. Save `reports/backtest.json` and a
  short `docs/model.md` with methodology and numbers.
- Tests for lag masking, calendar flags, weather alignment, training smoke,
  prediction quantile order and artifact reload.

### 3. Cache, infra and scraper (`feat/cache-infra`)

Files you own:
`src/gymstats/web/cache.py`, `web/day.py`, `web/app.py`,
`src/gymstats/scraper.py`, `cli.py`, `deploy/*`, `scripts/benchmark.py`,
`tests/test_cache.py`, `tests/test_web.py`, `docs/performance.md`.

Requirements:
- Implement and test the requested policy precisely: during the day, idle
  refresh at most hourly; if there was a request in the last 5 minutes, refresh
  at most every 5 minutes; at night a long TTL. Requests must be served from
  cache immediately; stale-while-revalidate in a background thread.
- One computation at a time across threads/processes, atomic disk cache,
  invalidation on model version/data watermark, cold-start behavior.
- HTTP: ETag/304, gzip, Cache-Control for HTML/API/static, security headers,
  fast range queries, no per-request full-history load/model reload.
- Benchmark: cold vs warm `/`, `/api/day`, p50/p95 over e.g. 100 requests;
  document before/after. Use the existing full DB and a trained artifact.
- Fix scraper issues: OCR validation, atomic image cache, duplicate handling,
  timestamp clock, SIGTERM, testable fetch/parse functions, systemd unit.
- Add `deploy/gymstats-web.service`, `gymstats-scraper.service`,
  `gymstats-retrain.service` + timer with CPUQuota/MemoryMax/Nice.
- Ensure `web/day.py` fixes for future-day weeks and payload `window`/`now`.
- Tests use Flask test client and a temporary SQLite DB.

### 4. QA / integration (`feat/qa-e2e` after merges)

- Playwright against the merged app: desktop/mobile, EN/DE, today/past/future,
  week navigation, no console errors, chart/band/tooltip, accessible names,
  SEO meta/JSON-LD/sitemap/robots, 404 API/HTML.
- Lighthouse (SEO, accessibility, performance) and a report.
- Run full pytest + ruff; flag flaky/slow tests.
- No feature edits unless fixing a clear bug; commit fixes separately.

## Merge order

1. `feat/cache-infra` (touches app/day; keeps API stable)
2. `feat/forecast-model` (artifact + training; no web template changes)
3. `feat/frontend-seo` (template/static/seo; rebase on merged app)
4. `feat/qa-e2e`
5. Final: update README, generate requirements/export, run all checks, merge
   into `master` only after tests.

## Definition of done

- `uv run pytest` green, `uv run ruff check .` green.
- `gymstats train --quick` and a full `gymstats train` both produce a loadable
  artifact; `/api/day` uses it.
- Warm `/api/day` p95 < 50 ms on this machine; cold path documented.
- Forecast backtest beats the last-week/seasonal baselines on MAE and MASE.
- Playwright passes desktop + mobile + DE; Lighthouse SEO high; no console
  errors.
- README documents local dev, scraping, weather sync, training, retraining,
  deployment, and GPU/CPU behavior.
