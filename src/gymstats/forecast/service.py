"""Forecast service: model loading, recent-series caching and prediction."""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .. import calendar as rwth_calendar
from .. import data as gym_data
from .. import db
from ..config import Settings
from ..features import build_context, build_prediction_frame
from .baseline import baseline_predictions

if TYPE_CHECKING:
    from .model import ModelBundle

log = logging.getLogger(__name__)


@dataclass
class SeriesSnapshot:
    gym: gym_data.GymSeries
    loaded_at: float
    max_rowid: int


class SeriesStore:
    """Cache the recent observations for prediction.

    Predictions need at most eight weeks of history for the seasonal profile
    plus a month for lags.  We intentionally keep this small instead of loading
    the full 2.5 year archive on every request.
    """

    def __init__(self, settings: Settings, days: int = 70, ttl: int = 300):
        self.settings = settings
        self.days = days
        self.ttl = ttl
        self._snapshot: SeriesSnapshot | None = None
        self._lock = threading.Lock()

    def get(self, now: datetime) -> gym_data.GymSeries:
        watermark = db.watermark(self.settings.db_path)
        max_rowid = int(watermark["max_rowid"])
        with self._lock:
            snapshot = self._snapshot
            fresh = snapshot is not None and time.monotonic() - snapshot.loaded_at < self.ttl
            if fresh and snapshot is not None and snapshot.max_rowid == max_rowid:
                return snapshot.gym
            start = now - timedelta(days=self.days)
            gym = gym_data.load_series(self.settings, start=start.replace(hour=0, minute=0, second=0, microsecond=0))
            self._snapshot = SeriesSnapshot(gym=gym, loaded_at=time.monotonic(), max_rowid=max_rowid)
            return gym


class ForecastService:
    def __init__(
        self,
        settings: Settings,
        *,
        model_path: Path | None = None,
        series_store: SeriesStore | None = None,
    ):
        self.settings = settings
        self.model_path = Path(model_path or settings.model_dir / "current.joblib")
        self.series_store = series_store or SeriesStore(settings)
        self._bundle: ModelBundle | None = None
        self._bundle_mtime: float | None = None
        self._lock = threading.RLock()
        self._reload_lock = threading.Lock()

    @property
    def model_version(self) -> str:
        """Cheap version for cache validation.

        Reading the metadata file avoids importing scikit-learn on the request
        path; the background warm-up owns the expensive model load.
        """
        if self._bundle is not None:
            return self._bundle.version
        try:
            return str(json.loads(self.model_path.with_suffix(".json").read_text())["version"])
        except Exception:
            return "baseline"

    def _maybe_reload(self) -> ModelBundle | None:
        if not self.model_path.exists():
            self._bundle = None
            self._bundle_mtime = None
            return None
        mtime = self.model_path.stat().st_mtime
        with self._reload_lock:
            if self._bundle is not None and mtime == self._bundle_mtime:
                return self._bundle
            try:
                # Importing the sklearn-backed model here keeps it off the web
                # server's startup path; the warm-up thread loads it concurrently.
                from .model import ModelBundle

                self._bundle = ModelBundle.load(self.model_path)
                self._bundle_mtime = mtime
                log.info("loaded forecast model %s", self._bundle.version)
            except Exception:
                log.exception("could not load forecast model")
                self._bundle = None
                self._bundle_mtime = None
        return self._bundle

    def warm(self, now: datetime | None = None) -> None:
        with self._lock:
            self._maybe_reload()
            self.series_store.get(self._local_naive(now))

    def _local_naive(self, now: datetime | None) -> datetime:
        value = now or datetime.now(self.settings.tz)
        return value.replace(tzinfo=None, second=0, microsecond=0)

    def predict_day(self, target_day: date, now: datetime | None = None) -> dict[str, Any] | None:
        local_now = self._local_naive(now)
        today = local_now.date()
        if target_day < today:
            return None
        if (target_day - today).days > self.settings.forecast_days_ahead:
            return None
        with self._lock:
            bundle = self._maybe_reload()
            gym = self.series_store.get(local_now)
            if gym.raw.empty:
                return None
            # Only the target day's feature rows are needed for prediction;
            # lags and baseline come from the recent series directly.  A
            # compact context keeps inference well below a second.
            profile_days = {target_day, local_now.date()}
            context = build_context(
                self.settings,
                gym,
                target_day,
                target_day,
                now=local_now,
                profile_days=profile_days,
            )
            frame = build_prediction_frame(context, target_day, local_now)
            if frame.empty:
                return self._payload([], target_day, local_now, bundle, "empty")
            kind = "model"
            if bundle is not None:
                try:
                    pred = bundle.predict(frame)
                except Exception:
                    log.exception("model prediction failed; using seasonal fallback")
                    pred = baseline_predictions(self.settings, gym, target_day, local_now)
            else:
                pred = baseline_predictions(self.settings, gym, target_day, local_now)
                kind = "baseline"
            pred = pred.reindex(frame.index).ffill().bfill()
            values = np.sort(
                np.vstack(
                    [
                        pred["q10"].to_numpy(dtype=float),
                        pred["q50"].to_numpy(dtype=float),
                        pred["q90"].to_numpy(dtype=float),
                    ]
                ),
                axis=0,
            )
            values = np.clip(values, 0, self.settings.max_capacity)
            # Before opening the gym is closed regardless of what a black-box
            # model extrapolates.  After closing we keep the tail because the
            # sensor genuinely reports people leaving; before opening there is
            # no such signal.
            open_hour, _ = rwth_calendar.opening_hours_for(target_day)
            minutes = frame.index.hour * 60 + frame.index.minute
            values[:, minutes < open_hour * 60] = 0.0
            if target_day in rwth_calendar.GYM_CLOSURES:
                values[:, :] = 0.0
            points = []
            tz = self.settings.tz
            for i, timestamp in enumerate(frame.index):
                epoch = int(timestamp.replace(tzinfo=tz).timestamp() * 1000)
                points.append(
                    [
                        epoch,
                        round(float(values[0, i]), 1),
                        round(float(values[1, i]), 1),
                        round(float(values[2, i]), 1),
                    ]
                )
            return self._payload(points, target_day, local_now, bundle, kind)

    def _payload(
        self,
        points: list[list[float]],
        target_day: date,
        origin: datetime,
        bundle: ModelBundle | None,
        kind: str,
    ) -> dict[str, Any]:
        return {
            "points": points,
            "origin": origin.isoformat(timespec="minutes"),
            "target_date": target_day.isoformat(),
            "model_version": bundle.version if bundle is not None else "baseline",
            "kind": kind,
            "generated_at": datetime.now(self.settings.tz).isoformat(timespec="seconds"),
            "feature_count": len(bundle.feature_names) if bundle is not None else 0,
        }
