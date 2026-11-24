"""SQLite access layer.

The legacy database stores naive local timestamps (Europe/Berlin) as
``YYYY-MM-DD HH:MM:SS`` strings.  We keep that format for compatibility and
convert to timezone-aware values only at the presentation boundary.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path

DB_TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"

WEATHER_COLUMNS = (
    "temperature_2m",
    "apparent_temperature",
    "precipitation",
    "precipitation_probability",
    "rain",
    "snowfall",
    "cloud_cover",
    "sunshine_duration",
    "wind_speed_10m",
    "weather_code",
)
DAILY_WEATHER_COLUMNS = (
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "sunshine_duration",
    "weather_code",
)

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS gym (
    timestamp DATETIME NOT NULL,
    people INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_gym_timestamp ON gym(timestamp);

CREATE TABLE IF NOT EXISTS weather (
    timestamp TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('observed', 'forecast')),
    {", ".join(f"{c} REAL" for c in WEATHER_COLUMNS)},
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (timestamp, kind)
);
CREATE INDEX IF NOT EXISTS ix_weather_timestamp ON weather(timestamp);

CREATE TABLE IF NOT EXISTS weather_daily (
    date TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('observed', 'forecast')),
    {", ".join(f"{c} REAL" for c in DAILY_WEATHER_COLUMNS)},
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (date, kind)
);

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def parse_timestamp(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        return value.replace(tzinfo=None, microsecond=0)
    return datetime.strptime(value[:19], DB_TIMESTAMP_FORMAT)


def format_timestamp(value: datetime) -> str:
    return value.replace(tzinfo=None, microsecond=0).strftime(DB_TIMESTAMP_FORMAT)


def day_bounds(day: date | datetime) -> tuple[str, str]:
    start = datetime(day.year, day.month, day.day)
    return format_timestamp(start), format_timestamp(start + timedelta(days=1))


@contextmanager
def connect(path: str | Path, *, write: bool = False, timeout: float = 15.0) -> Iterator[sqlite3.Connection]:
    path = str(path)
    if write:
        conn = sqlite3.connect(path, timeout=timeout)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=15000")
    else:
        uri = f"file:{path}?mode=ro"
        try:
            conn = sqlite3.connect(uri, uri=True, timeout=timeout)
        except sqlite3.OperationalError:
            conn = sqlite3.connect(path, timeout=timeout)
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA busy_timeout=5000")
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with connect(path, write=True) as conn:
        conn.executescript(SCHEMA)
        conn.commit()


def watermark(path: str | Path, *, include_count: bool = False) -> dict[str, object]:
    """A cheap version marker for caches.

    ``MAX(rowid)`` changes on every insert, even when an older timestamp is
    backfilled; that is exactly what cache invalidation needs.  The individual
    aggregate queries use the timestamp/rowid indexes, while a combined
    ``MIN(timestamp), MAX(timestamp)`` or a ``COUNT(*)`` would scan the whole
    table.  Counting is therefore opt-in for CLI/diagnostics.
    """
    with connect(path) as conn:
        max_rowid = conn.execute("SELECT MAX(rowid) FROM gym").fetchone()[0]
        max_ts = conn.execute("SELECT MAX(timestamp) FROM gym").fetchone()[0]
        rows = None
        if include_count:
            rows = conn.execute("SELECT COUNT(*) FROM gym").fetchone()[0]
    result: dict[str, object] = {
        "max_rowid": int(max_rowid or 0),
        "max_timestamp": max_ts,
    }
    if rows is not None:
        result["rows"] = int(rows)
    return result


def latest_observation(path: str | Path) -> tuple[datetime | None, int | None]:
    with connect(path) as conn:
        row = conn.execute("SELECT timestamp, people FROM gym ORDER BY timestamp DESC LIMIT 1").fetchone()
    if row is None:
        return None, None
    return parse_timestamp(row["timestamp"]), int(row["people"])


def fetch_observations(path: str | Path, start: datetime, end: datetime) -> list[tuple[datetime, int]]:
    """Raw rows in [start, end), ordered."""
    with connect(path) as conn:
        rows = conn.execute(
            "SELECT timestamp, people FROM gym WHERE timestamp >= ? AND timestamp < ? ORDER BY timestamp",
            (format_timestamp(start), format_timestamp(end)),
        ).fetchall()
    return [(parse_timestamp(r["timestamp"]), int(r["people"])) for r in rows]


def fetch_observations_range(path: str | Path, start: datetime, end: datetime) -> list[tuple[datetime, int]]:
    return fetch_observations(path, start, end)


def fetch_all_observations(path: str | Path, start: datetime | None = None) -> list[tuple[datetime, int]]:
    query = "SELECT timestamp, people FROM gym"
    params: tuple[str, ...] = ()
    if start is not None:
        query += " WHERE timestamp >= ?"
        params = (format_timestamp(start),)
    query += " ORDER BY timestamp"
    with connect(path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [(parse_timestamp(r["timestamp"]), int(r["people"])) for r in rows]


def observation_range(path: str | Path) -> tuple[datetime | None, datetime | None]:
    # Two independent aggregate lookups can each use the timestamp index;
    # SQLite turns a combined MIN/MAX on this table into a full index scan.
    with connect(path) as conn:
        lo, hi = conn.execute(
            "SELECT (SELECT MIN(timestamp) FROM gym), (SELECT MAX(timestamp) FROM gym)"
        ).fetchone()
    if lo is None:
        return None, None
    return parse_timestamp(lo), parse_timestamp(hi)


def last_observation_before(path: str | Path, moment: datetime) -> tuple[datetime | None, int | None]:
    with connect(path) as conn:
        row = conn.execute(
            "SELECT timestamp, people FROM gym WHERE timestamp <= ? ORDER BY timestamp DESC LIMIT 1",
            (format_timestamp(moment),),
        ).fetchone()
    if row is None:
        return None, None
    return parse_timestamp(row["timestamp"]), int(row["people"])


def insert_observation(path: str | Path, moment: datetime, people: int) -> bool:
    """Insert unless the exact timestamp already exists. Returns whether inserted."""
    with connect(path, write=True) as conn:
        cur = conn.execute(
            "INSERT INTO gym (timestamp, people) SELECT ?, ? "
            "WHERE NOT EXISTS (SELECT 1 FROM gym WHERE timestamp = ?)",
            (format_timestamp(moment), int(people), format_timestamp(moment)),
        )
        conn.commit()
        return cur.rowcount > 0


def insert_observations(path: str | Path, rows: Iterable[tuple[datetime, int]]) -> int:
    values = [(format_timestamp(moment), int(people)) for moment, people in rows]
    if not values:
        return 0
    with connect(path, write=True) as conn:
        cur = conn.executemany(
            "INSERT INTO gym (timestamp, people) SELECT ?, ? "
            "WHERE NOT EXISTS (SELECT 1 FROM gym WHERE timestamp = ?)",
            [(ts, people, ts) for ts, people in values],
        )
        conn.commit()
        return cur.rowcount


def upsert_weather(path: str | Path, rows: Iterable[dict[str, object]], kind: str) -> int:
    rows = list(rows)
    if not rows:
        return 0
    columns = ("timestamp", "kind", *WEATHER_COLUMNS, "fetched_at")
    placeholders = ", ".join("?" for _ in columns)
    updates = ", ".join(f"{c}=excluded.{c}" for c in (*WEATHER_COLUMNS, "fetched_at"))
    sql = (
        f"INSERT INTO weather ({', '.join(columns)}) VALUES ({placeholders}) "
        f"ON CONFLICT(timestamp, kind) DO UPDATE SET {updates}"
    )
    values = []
    for row in rows:
        values.append(
            (
                row["timestamp"],
                kind,
                *(row.get(c) for c in WEATHER_COLUMNS),
                row["fetched_at"],
            )
        )
    with connect(path, write=True) as conn:
        conn.executemany(sql, values)
        conn.commit()
    return len(values)


def upsert_daily_weather(path: str | Path, rows: Iterable[dict[str, object]], kind: str) -> int:
    rows = list(rows)
    if not rows:
        return 0
    columns = ("date", "kind", *DAILY_WEATHER_COLUMNS, "fetched_at")
    placeholders = ", ".join("?" for _ in columns)
    updates = ", ".join(f"{c}=excluded.{c}" for c in (*DAILY_WEATHER_COLUMNS, "fetched_at"))
    sql = (
        f"INSERT INTO weather_daily ({', '.join(columns)}) VALUES ({placeholders}) "
        f"ON CONFLICT(date, kind) DO UPDATE SET {updates}"
    )
    values = []
    for row in rows:
        values.append(
            (
                row["date"],
                kind,
                *(row.get(c) for c in DAILY_WEATHER_COLUMNS),
                row["fetched_at"],
            )
        )
    with connect(path, write=True) as conn:
        conn.executemany(sql, values)
        conn.commit()
    return len(values)


def fetch_weather(path: str | Path, start: datetime, end: datetime, kind: str | None = None) -> list[dict[str, object]]:
    query = "SELECT * FROM weather WHERE timestamp >= ? AND timestamp < ?"
    params: list[object] = [format_timestamp(start), format_timestamp(end)]
    if kind:
        query += " AND kind = ?"
        params.append(kind)
    query += " ORDER BY timestamp, kind"
    with connect(path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def fetch_daily_weather(path: str | Path, start: date, end: date, kind: str | None = None) -> list[dict[str, object]]:
    query = "SELECT * FROM weather_daily WHERE date >= ? AND date <= ?"
    params: list[object] = [start.isoformat(), end.isoformat()]
    if kind:
        query += " AND kind = ?"
        params.append(kind)
    query += " ORDER BY date, kind"
    with connect(path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def get_meta(path: str | Path, key: str) -> str | None:
    with connect(path) as conn:
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else None


def set_meta(path: str | Path, key: str, value: str) -> None:
    with connect(path, write=True) as conn:
        conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )
        conn.commit()


def compact(path: str | Path) -> dict[str, int]:
    """Remove exact duplicate timestamps (keep the first) and vacuum.

    This is deliberately a manual operation: it rewrites the legacy table and
    should not run while the scraper is writing.
    """
    with connect(path, write=True) as conn:
        before = conn.execute("SELECT COUNT(*) FROM gym").fetchone()[0]
        conn.executescript(
            """
            BEGIN IMMEDIATE;
            CREATE TABLE gym_compact (
                timestamp TEXT PRIMARY KEY,
                people INTEGER NOT NULL
            );
            INSERT OR IGNORE INTO gym_compact (timestamp, people)
                SELECT timestamp, people FROM gym ORDER BY rowid;
            DROP TABLE gym;
            ALTER TABLE gym_compact RENAME TO gym;
            CREATE INDEX IF NOT EXISTS ix_gym_timestamp ON gym(timestamp);
            COMMIT;
            """
        )
        after = conn.execute("SELECT COUNT(*) FROM gym").fetchone()[0]
        conn.execute("VACUUM")
    return {"before": int(before), "after": int(after), "removed": int(before - after)}
