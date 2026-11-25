# Gymstats

Live occupancy and forecasts for the **RWTH GYM** at the Sportzentrum
Königshügel in Aachen.

The Hochschulsport publishes the current headcount as an image. Gymstats reads
that image every minute, stores the observations in SQLite, and turns the
history into a fast, search-friendly website with an honest forecast for the
rest of the day.

- Live site: <https://gymstats.the-codeboy.com/>
- Source data: [Hochschulsport Auslastung](https://buchung.hsz.rwth-aachen.de/angebote/aktueller_zeitraum/_Auslastung.html)
- Gym: [RWTH GYM](https://hochschulsport.rwth-aachen.de/cms/hsz/sport/sportanlagen/sportzentrum-koenigshuegel/~jpwb/rwth-gym/)

## What changed in v2

- **Fast responses.** Day views are served from memory/disk caches; forecasts
  are recomputed hourly while the site is idle and every five minutes while
  someone is using it. HTTP responses are compressed and ETagged.
- **A real forecast.** The old GAN was replaced by a gradient-boosted quantile
  model (P10/P50/P90) using recent observations, weekly seasonality, RWTH term
  dates, NRW holidays and Open-Meteo weather. The page shows the median curve;
  calibrated quantiles are kept for evaluation, not as a chart band.
- **A calmer site.** A chart-first layout with light and dark themes, a small
  language/theme switch at the top, Archivo display type and one restrained
  green accent. Server-rendered content, a hand-drawn SVG chart, no CDN, proper
  semantics, JSON-LD, canonical/hreflang, sitemap and robots. Verified with
  Playwright and Lighthouse: mobile 100/100/100/100
  (performance/accessibility/best-practices/SEO), desktop 100/100/100/100.
- **Maintainable data.** A proper `uv` project, indexed SQLite queries, weather
  sync, a low-priority retrainer and a scraper that is safe to run as a service.

## Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- `tesseract-ocr` for the scraper (OCR)
- Optional: a GPU and PyTorch for the neural forecast candidate. The site and
  the GBM model work on CPU only.

```bash
# Debian/Ubuntu
sudo apt-get install tesseract-ocr

# Optional neural candidate on the server
uv sync --extra gpu
# CPU-only PyTorch instead:
# uv pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Docker

```bash
# Set your public origin, then build and start the web server and scraper.
GYMSTATS_SITE_URL=https://gymstats.example.com docker compose up -d --build
```

The site is then available on <http://localhost:8081>. The `web` and `scraper`
services share the `gymstats-data` volume, which holds the SQLite database and
the model/cache directory. Data survives `docker compose down`; use
`docker compose down -v` only when you want to delete it.

To use an existing database, copy it into the running stack:

```bash
docker compose cp ./people_at_the_gym.db web:/data/people_at_the_gym.db
docker compose restart web scraper
```

Train a model inside the running stack (the web server picks it up without a
restart):

```bash
docker compose exec web gymstats-retrain --once
```

For the optional PyTorch candidate, use the GPU build:

```bash
INSTALL_GPU=1 docker compose --profile gpu run --rm --build train
```

That builds an image with PyTorch, runs one training pass with GPU access, and
writes the model to the shared volume. The default image is CPU-only and needs
no GPU setup.

## Quick start

```bash
uv sync
# The defaults work from the repository root; see .env.example for deployment
# overrides. The app reads environment variables, not a .env file.

# One reading (creates the DB/indexes on first run)
uv run gymstats scrape --once

# Backfill weather, then train a model
uv run gymstats weather --backfill
uv run gymstats train --days 730

# Run the site
./scripts/serve.sh             # binds 0.0.0.0:8081; uses ~/.venvs/gymstats
# or
uv run gymstats-web
```

The legacy `people_at_the_gym.db` is read as-is. The scraper only appends when
the value changes; the web layer deduplicates timestamps and resamples to
5-minute bins.

## Commands

| Command | Purpose |
|---|---|
| `uv run gymstats scrape --once` | Fetch and store one reading |
| `uv run gymstats scrape` | Run the scraper loop (default 60 s) |
| `uv run gymstats weather --backfill` | Download the Open-Meteo archive + forecast |
| `uv run gymstats weather --forecast-only` | Refresh only the forecast |
| `uv run gymstats train --days 730` | Train and save `var/models/current.joblib` |
| `uv run gymstats train --quick` | Fast smoke model |
| `uv run gymstats retrain --once` | One low-priority retrain |
| `uv run gymstats retrain --daemon` | Retrain every `GYMSTATS_RETRAIN_INTERVAL_HOURS` |
| `uv run gymstats serve` | Waitress web server |
| `uv run gymstats db stats` | Data watermark and row count |
| `uv run gymstats db compact` | Drop duplicate timestamps and vacuum (stop the scraper first) |
| `uv run pytest` | Unit + integration tests |
| `uv run ruff check .` | Lint |

## Configuration

All settings are environment variables; see `.env.example`.

| Variable | Default | Notes |
|---|---|---|
| `GYMSTATS_DB` | `./people_at_the_gym.db` | SQLite path |
| `GYMSTATS_VAR` | `./var` | Cache, models, metrics |
| `GYMSTATS_SITE_URL` | `https://gymstats.the-codeboy.com` | Canonical/OG/sitemap URLs |
| `GYMSTATS_PORT` | `8081` | Web port |
| `GYMSTATS_SCHEDULER` | `0` | Set `1` to run the forecast scheduler inside the web process (the `gymstats-web` entry point does this) |
| `GYMSTATS_FORECAST_ACTIVE_SECONDS` | `300` | Refresh interval while requests are recent |
| `GYMSTATS_FORECAST_IDLE_SECONDS` | `3600` | Refresh interval when idle during the day |
| `GYMSTATS_FORECAST_NIGHT_SECONDS` | `21600` | Refresh interval at night |
| `GYMSTATS_TRAIN_DAYS` | `730` | Training window |
| `GYMSTATS_TRAIN_THREADS` | `2` | Thread cap for training |
| `GYMSTATS_TORCH_DEVICE` | `auto` | `cuda`, `xpu`, `mps` or `cpu` |
| `GYMSTATS_WEATHER` | `1` | Toggle weather features/sync |

## Forecast design

1. **Data cleaning.** Deduplicate timestamps, clip OCR outliers, resample to
   5-minute observations and 10-minute modelling slots, keep short gaps and
   mark long gaps.
2. **Seasonal profile.** Robust medians/quantiles for the same weekday and
   time slot over the previous eight weeks. This is the fallback and a feature.
3. **Features.** Time-of-day harmonics, weekday, day-of-year, RWTH lecture /
   exam / break flags, NRW holidays, carnival, closures; same-slot lags at
   1/2/3/7/14/21/28 days; recent level and slope; today's deviation from the
   seasonal profile; forecast weather (temperature, anomaly, rain, snow,
   sunshine, wind, severe weather). Lags are NaN when their source timestamp
   is after the forecast origin.
4. **Model.** Histogram gradient boosting with quantile loss (0.1/0.5/0.9) and
   recency weights. The median is chosen between the quantile-0.5 and
   squared-error candidates on holdout data. Split-conformal residual
   quantiles widen the interval to the target 80% coverage for evaluation.
5. **Evaluation.** Rolling-origin holdout, not random CV. Report MAE, RMSE,
   MASE vs same-weekday last week, pinball loss, interval coverage/width, by
   horizon, weekday/weekend and lecture/break. The training command prints the
   holdout metrics and writes `var/models/metrics.json`; the optional
   `scripts/benchmark.py` writes response-time numbers.
6. **Optional neural candidate.** If `torch` is installed, a compact quantile
   MLP can train on CUDA/XPU/MPS/CPU. It is used only when it improves the
   validation score; the server always works with the GBM artifact alone.

### Measured results

Holdout is the last seven days, with a rolling-origin gap before it:

| Predictor | MAE | RMSE | MASE |
|---|---:|---:|---:|
| Quantile GBM (residual target) | **8.19** | **10.67** | **0.812** |
| Seasonal profile | 15.11 | 18.34 | 1.499 |
| Same weekday last week | 10.08 | 13.14 | 1.000 |

The CQR evaluation interval covers **88.0%** of holdout rows (width 30.9); on the
stricter four-season rolling-origin backtest coverage is **78.9%** (target 80%),
with MAE **10.35 / MASE 0.691** versus 14.60 / 0.975 for the seasonal profile
and 14.63 / 0.978 for last week. These intervals are not shown on the site. Removing forecast weather costs about +0.95
MAE, so it earns its place; the calendar is retained for term/holiday coverage
even though its marginal ablation was neutral. `reports/backtest.json` has the
full fold, ablation and calibration data.

A full 730-day production fit takes about 8.5 minutes of wall time with two
threads (within the 900 CPU-second retrain cap). Warm cached requests are
around 10–20 ms in the Python benchmark; an uncached forecast takes ~130–150 ms.

## Caching and response times

- `/api/day?date=…` returns the observed curve, stats and a forecast.
- HTML embeds the initial payload so the first paint needs no API round-trip.
- Forecasts are cached per day on disk and in memory. During the day the
  scheduler refreshes at most once per hour when idle, or every five minutes
  if a request arrived in the last five minutes. At night the TTL is six hours.
- ETag + `304` and gzip keep repeat requests small; static assets are
  fingerprinted with `?v=` and served with a long-lived immutable cache.
- Warm `/api/day` measures ~12–20 ms p50 and ~16–25 ms p95 on the development
  machine with the full 618k-row database and a 7.7 MB model. A cold page is
  bounded by a short wait and filled by the background refresh.
  `scripts/benchmark.py` reproduces the numbers.

## Deployment

The `deploy/` directory contains systemd units for the web app, scraper and
retrain timer. They use `CPUQuota`, `MemoryMax`, `Nice` and idle I/O so
retraining does not affect the site.

```bash
sudo cp deploy/*.service deploy/*.timer /etc/systemd/system/
sudo systemctl enable --now gymstats-web gymstats-scraper gymstats-retrain.timer
```

The web service is designed to sit behind a TLS reverse proxy; set
`GYMSTATS_SITE_URL` and ensure `X-Forwarded-Proto` is handled by the proxy.

## Project layout

```text
src/gymstats/
  config.py       settings + paths
  db.py           SQLite schema, indexes, weather tables, caches
  data.py         cleaning, resampling, seasonal profiles, stats
  calendar.py     RWTH periods, NRW holidays, closures
  weather.py      Open-Meteo sync + aligned features
  features.py     leakage-safe feature builder
  scraper.py      image fetch + OCR + append
  cli.py          `gymstats` command
  forecast/       model, baseline, service, trainer, retrainer
  web/            Flask app, day payload, cache, SEO, template, static
tests/            unit, integration, Playwright
legacy/           old GAN/template kept for reference; not imported
reports/          backtest output (JSON)
```

## Data and attribution

- Occupancy: RWTH Aachen Hochschulsport. The image is read with Tesseract; the
  numeric history is subject to OCR noise and occasional sensor gaps.
- Weather: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0), ERA5 data by
  Copernicus. Historical forecasts are available through Open-Meteo's
  previous-runs API.
- Term dates: [RWTH Aachen semester dates](https://www.rwth-aachen.de/go/id/egv).
  Public holidays: `holidays` package, NRW.

Gymstats is an independent project and is not affiliated with RWTH Aachen.

## License

MIT. See the repository for details.
