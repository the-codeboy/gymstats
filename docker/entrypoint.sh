#!/bin/sh
set -eu

# Both the web server and the scraper may start at the same time; create the
# schema once before either process opens the database.
python - <<'PY'
from gymstats import db
from gymstats.config import get_settings

db.init_db(get_settings().db_path)
PY

exec "$@"
