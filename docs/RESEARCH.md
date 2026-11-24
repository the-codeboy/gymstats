# Forecast research notes

Sources consulted for the v2 data enrichment.  Keep this file updated if a
source or endpoint changes.

## Weather (Aachen 50.7797 N, 6.0806 E)

Open-Meteo, no API key, CC BY 4.0. Attribution: “Weather data by
Open-Meteo.com”, ERA5 data by Copernicus.

| Purpose | Endpoint |
|---|---|
| Observed history (ERA5/ERA5-Land, ~5-day lag) | `https://archive-api.open-meteo.com/v1/archive` |
| Operational forecast + recent past | `https://api.open-meteo.com/v1/forecast` |
| Seamless archived forecasts | `https://historical-forecast-api.open-meteo.com/v1/forecast` |
| Forecast at a fixed lead (from Jan 2024) | `https://previous-runs-api.open-meteo.com/v1/forecast` |
| Specific model run | `https://single-runs-api.open-meteo.com/v1/forecast` |

Example:

```text
https://archive-api.open-meteo.com/v1/archive?latitude=50.7797&longitude=6.0806
 &start_date=2024-05-01&end_date=2026-11-23
 &hourly=temperature_2m,apparent_temperature,precipitation,rain,snowfall,
         cloud_cover,wind_speed_10m,weather_code,sunshine_duration
 &daily=temperature_2m_max,temperature_2m_min,precipitation_sum,sunshine_duration
 &timezone=Europe/Berlin
```

Forecast:

```text
https://api.open-meteo.com/v1/forecast?latitude=50.7797&longitude=6.0806
 &hourly=temperature_2m,apparent_temperature,precipitation,precipitation_probability,
         rain,snowfall,cloud_cover,wind_speed_10m,weather_code,sunshine_duration
 &daily=temperature_2m_max,temperature_2m_min,precipitation_sum,sunshine_duration
 &forecast_days=7&past_days=2&models=icon_seamless&timezone=Europe/Berlin
```

Lead-time-honest backtest variables:

```text
https://previous-runs-api.open-meteo.com/v1/forecast?latitude=50.7797&longitude=6.0806
 &hourly=temperature_2m_previous_day1,precipitation_previous_day1,temperature_2m_previous_day2,
         precipitation_previous_day2
 &past_days=7&forecast_days=1&timezone=Europe/Berlin
```

Notes:
- Units: °C, mm, cm snow, %, km/h, W/m², sunshine seconds (0–3600 per hour).
- `timezone=Europe/Berlin` returns local ISO timestamps; DST days have 23/25
  hours.  The code stores naive local strings, matching the SQLite history.
- Limits: <10,000 calls/day, 5,000/hour, 600/minute; one multi-year request is
  better than daily loops.
- Archive has a ~5-day lag; fill recent days from the forecast `past_days`.
- Weather gains are usually modest; test with ablation (rain, temperature
  anomaly, sunshine, severe weather, forecast lead).

## RWTH academic calendar

Official semester dates: <https://www.rwth-aachen.de/go/id/egv>

| Semester | Lecture period |
|---|---|
| SS 2024 | 08.04.–19.07.2024 |
| WS 2024/25 | 07.10.2024–31.01.2025 |
| SS 2025 | 07.04.–18.07.2025 |
| WS 2025/26 | 13.10.2025–06.02.2026 |
| SS 2026 | 13.04.–24.07.2026 |
| WS 2026/27 | 12.10.2026–05.02.2027 |
| SS 2027 | 05.04.–16.07.2027 |

RWTH free days / breaks (from RWTH pages; see `calendar.py`):
- Christmas: 23.12.2024–06.01.2025, 24.12.2025–06.01.2026,
  23.12.2026–05.01.2027.
- Pentecost/excursion weeks: 21.–24.05.2024, 10.–13.06.2025,
  25.–29.05.2026, 18.–21.05.2027.
- Exam periods are not centrally published; `calendar.py` uses approximate
  last-three-weeks-of-lectures + three-weeks-after windows.  Do not treat them
  as exact closures.

NRW public holidays: use `holidays.Germany(subdiv="NW")`.  Carnival is not a
statutory holiday; compute from Easter:
- Altweiber = Easter − 52 days, Rosenmontag = −48, Veilchendienstag = −47,
  Aschermittwoch = −46.

Gym hours: Mon–Fri 07:00–23:00, Sat–Sun 10:00–22:00 (official RWTH GYM page).
The sensor sometimes reports people after closing; keep those observations and
let the model learn the tail instead of zeroing them.

## Similar projects / modelling evidence

- ADSC Gym Tracker: <https://data-science-club.de/gym-tracker/>
- Better RWTHGYM Tracker: <https://betterrwthgymtracker.de/> — reports a
  short-term and a 5-day model; treats the feed as a sensor count.
- gym-forecasting (Prophet + weekly/daily seasonality + holidays):
  <https://github.com/AidanCooper/gym-forecasting>
- Prophet 5-minute capacity example:
  <https://tushynski.me/forecasting-timeseries-data-with-prophet-in-python>
- Rafiq et al. 2024, IEEE Access: LGBM feature selection + XGBoost improved
  multi-space occupancy over baselines:
  <https://doi.org/10.1109/ACCESS.2024.3383918>
- POI occupancy GI 2022: XGBoost vs RF vs persistence; short-horizon
  persistence is hard to beat:
  <https://dl.gi.de/server/api/core/bitstreams/19bd079f-c9dd-4759-bd8d-eae3d7f423ef/content>
- Cuffe 2018: intraday rain effects are larger than daily aggregates:
  <https://link.springer.com/article/10.1007/s10824-017-9298-9>
- Suimon 2026: rain negative, temperature weak, weather adds modestly:
  <https://iaiai.org/letters/index.php/lbds/article/view/522>

Takeaways:
- Strong weekly and daily seasonality; robust seasonal profile + same-weekday
  last week are serious baselines.
- Gradient boosting on tabular calendar/lag/weather features is the reliable
  default.
- Report MAE/RMSE and MASE vs seasonal naive; avoid MAPE (zeros at night).
- Quantile predictions + conformal calibration are better than a single point.
- Use rolling-origin validation with a gap ≥ horizon; never random K-fold.
- Watch concept drift after New Year, semester start, exams, holidays,
  closures/renovation, and OCR noise.  Retrain with recency weights and
  monitor residual drift.
- Weather benefits are small; keep only features that improve holdout MAE by
  more than noise.

## Feature checklist

Target-time (known at origin):
- calendar/time harmonics, weekday, semester/lecture/exam/break, holiday
  adjacency, carnival, New Year, opening hours
- forecast weather: temperature, apparent, precipitation amount/probability,
  rain, snow, cloud, sunshine, wind, weather-code group, temperature anomaly
  vs a 30-day normal, severe-weather flag, 1–3 h rain lags

Origin/nowcast (only data ≤ T):
- last reading, 30/60/120-min means, deltas, ratio vs seasonal profile
- today's running ratio/max, time since opening, time since last observation
- same-slot 1/2/3/7/14/21/28-day lags and their medians, masked when
  `target - lag > origin`
- horizon (minutes/hours/sqrt) and lead days

Do not use observed future weather, full-day daily aggregates before the day is
over, target encodings fitted on the full dataset, or recursively fed model
outputs as if they were observations.
