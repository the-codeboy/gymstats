"""Application settings.

All runtime configuration comes from environment variables so the same package
works for local development, tests and the production server.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

TIMEZONE = "Europe/Berlin"
SITE_URL_DEFAULT = "https://gymstats.the-codeboy.com"


def _repo_root() -> Path:
    env = os.getenv("GYMSTATS_HOME")
    if env:
        return Path(env).expanduser().resolve()
    cwd = Path.cwd()
    if (cwd / "pyproject.toml").exists():
        return cwd
    return Path(__file__).resolve().parents[2]


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    return int(raw)


@dataclass(frozen=True)
class Settings:
    home: Path = field(default_factory=_repo_root)
    db_path: Path = field(default_factory=lambda: Path(_repo_root() / "people_at_the_gym.db"))
    var_dir: Path = field(default_factory=lambda: Path(_repo_root() / "var"))
    site_url: str = SITE_URL_DEFAULT
    tz_name: str = TIMEZONE
    host: str = "0.0.0.0"
    port: int = 8081
    threads: int = 8
    scheduler_enabled: bool = True
    forecast_active_seconds: int = 300
    forecast_idle_seconds: int = 3600
    forecast_night_seconds: int = 6 * 3600
    forecast_cold_wait_seconds: float = 0.35
    forecast_scheduler_interval: float = 30.0
    day_start_hour: int = 6
    day_end_hour: int = 23
    max_capacity: int = 200
    forecast_days_ahead: int = 6
    weather_enabled: bool = True
    weather_lat: float = 50.7797
    weather_lon: float = 6.0806
    weather_archive_lag_days: int = 5
    train_days: int = 730
    retrain_interval_hours: int = 6
    retrain_cpu_seconds: int = 900
    torch_device: str = "auto"
    log_level: str = "INFO"
    admin_token: str | None = None

    @property
    def cache_dir(self) -> Path:
        return self.var_dir / "cache"

    @property
    def model_dir(self) -> Path:
        return self.var_dir / "models"

    @property
    def images_cache_path(self) -> Path:
        return self.home / "images.pickle"

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.tz_name)

    def ensure_dirs(self) -> None:
        for path in (self.var_dir, self.cache_dir, self.model_dir):
            path.mkdir(parents=True, exist_ok=True)


def load_settings() -> Settings:
    home = _repo_root()
    default_db = home / "people_at_the_gym.db"
    return Settings(
        home=home,
        db_path=Path(os.getenv("GYMSTATS_DB", str(default_db))).expanduser(),
        var_dir=Path(os.getenv("GYMSTATS_VAR", str(home / "var"))).expanduser(),
        site_url=os.getenv("GYMSTATS_SITE_URL", SITE_URL_DEFAULT).rstrip("/"),
        tz_name=os.getenv("GYMSTATS_TZ", TIMEZONE),
        host=os.getenv("GYMSTATS_HOST", "0.0.0.0"),
        port=_env_int("GYMSTATS_PORT", 8081),
        threads=_env_int("GYMSTATS_THREADS", 8),
        scheduler_enabled=_env_bool("GYMSTATS_SCHEDULER", True),
        forecast_active_seconds=_env_int("GYMSTATS_FORECAST_ACTIVE_SECONDS", 300),
        forecast_idle_seconds=_env_int("GYMSTATS_FORECAST_IDLE_SECONDS", 3600),
        forecast_night_seconds=_env_int("GYMSTATS_FORECAST_NIGHT_SECONDS", 6 * 3600),
        forecast_cold_wait_seconds=float(os.getenv("GYMSTATS_FORECAST_COLD_WAIT_SECONDS", "0.35")),
        forecast_scheduler_interval=float(os.getenv("GYMSTATS_SCHEDULER_INTERVAL_SECONDS", "30")),
        day_start_hour=_env_int("GYMSTATS_DAY_START_HOUR", 6),
        day_end_hour=_env_int("GYMSTATS_DAY_END_HOUR", 23),
        max_capacity=_env_int("GYMSTATS_MAX_CAPACITY", 200),
        forecast_days_ahead=_env_int("GYMSTATS_FORECAST_DAYS_AHEAD", 6),
        weather_enabled=_env_bool("GYMSTATS_WEATHER", True),
        weather_lat=float(os.getenv("GYMSTATS_WEATHER_LAT", "50.7797")),
        weather_lon=float(os.getenv("GYMSTATS_WEATHER_LON", "6.0806")),
        train_days=_env_int("GYMSTATS_TRAIN_DAYS", 730),
        retrain_interval_hours=_env_int("GYMSTATS_RETRAIN_INTERVAL_HOURS", 6),
        retrain_cpu_seconds=_env_int("GYMSTATS_RETRAIN_CPU_SECONDS", 900),
        torch_device=os.getenv("GYMSTATS_TORCH_DEVICE", "auto"),
        log_level=os.getenv("GYMSTATS_LOG_LEVEL", "INFO").upper(),
        admin_token=os.getenv("GYMSTATS_ADMIN_TOKEN") or None,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = load_settings()
    settings.ensure_dirs()
    return settings
