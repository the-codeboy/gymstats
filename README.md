# Gymstats

Live occupancy and a five-minute forecast for the **RWTH GYM** at the
Sportzentrum Königshügel in Aachen. A scraper reads the public Hochschulsport
display once per minute; the site turns the history into a chart, a forecast
and the best training windows for the day.

![Gymstats screenshot](docs/screenshot.png)

- Live site: <https://gymstats.the-codeboy.com/>
- Source data: [Hochschulsport Auslastung](https://buchung.hsz.rwth-aachen.de/angebote/aktueller_zeitraum/_Auslastung.html)
- Gym: [RWTH GYM](https://hochschulsport.rwth-aachen.de/cms/hsz/sport/sportanlagen/sportzentrum-koenigshuegel/~jpwb/rwth-gym/)

## Run with Docker

```bash
GYMSTATS_SITE_URL=https://gymstats.example.com docker compose up -d --build
```

The site is then available on <http://localhost:8081>. The `web` and `scraper`
services share the `gymstats-data` volume, which holds the SQLite database and
the model/cache directory.

To use an existing database:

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

## Data

Occupancy data comes from the RWTH Aachen Hochschulsport. Weather data is from
[Open-Meteo](https://open-meteo.com/) (CC BY 4.0), ERA5 by Copernicus.

Gymstats is an independent project by [the-codeboy](https://the-codeboy.com/)
and is not affiliated with RWTH Aachen. MIT licensed.
