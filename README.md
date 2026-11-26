# Gymstats

Live occupancy and forecast for the **RWTH GYM**

![Gymstats screenshot](docs/screenshot.png)

- Live site: <https://gymstats.the-codeboy.com/>
- Source data: [Hochschulsport Auslastung](https://buchung.hsz.rwth-aachen.de/angebote/aktueller_zeitraum/_Auslastung.html)

## Run with Docker

```bash
mkdir -p data
docker compose up -d --build
```

The site is then available on <http://localhost:8081>. `GYMSTATS_SITE_URL`
defaults to `https://gymstats.the-codeboy.com`; set it to your own origin for a
self-hosted instance. The containers run as UID/GID 1000 and mount
`${GYMSTATS_DATA_DIR:-./data}` at `/data`, so that directory must be writable by
the same UID/GID (override with `GYMSTATS_UID`/`GYMSTATS_GID` if needed).

Train a model inside the running stack (the web server picks it up without a
restart):

```bash
docker compose exec web gymstats-retrain --once
```

For the optional PyTorch candidate, use the GPU build:

```bash
INSTALL_GPU=1 docker compose --profile gpu run --rm --build train
```

## Data

Occupancy data comes from the RWTH Aachen Hochschulsport. Weather data is from
[Open-Meteo](https://open-meteo.com/) (CC BY 4.0), ERA5 by Copernicus.

Gymstats is an independent project by [the-codeboy](https://the-codeboy.com/)
and is not affiliated with RWTH Aachen. MIT licensed; the bundled Archivo font
is licensed under the SIL Open Font License 1.1
(`src/gymstats/web/static/fonts/OFL.txt`).
