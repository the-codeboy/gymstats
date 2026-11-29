"""Quantile gradient-boosting model, calibration and artifact handling."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import stat
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from ..features import FEATURE_COLUMNS, feature_matrix

log = logging.getLogger(__name__)

QUANTILES = (("q10", 0.1), ("q50", 0.5), ("q90", 0.9))
HORIZON_BUCKETS = (
    ("0-60", lambda h: h <= 60),
    ("60-180", lambda h: (h > 60) & (h <= 180)),
    ("180-360", lambda h: (h > 180) & (h <= 360)),
    ("360+", lambda h: h > 360),
)


@dataclass
class ModelMetrics:
    mae: float
    rmse: float
    mase: float
    pinball: float
    coverage: float
    interval_width: float
    rows: int
    by_horizon: dict[str, dict[str, float]] = field(default_factory=dict)
    by_weekday: dict[str, dict[str, float]] = field(default_factory=dict)
    by_lecture: dict[str, dict[str, float]] = field(default_factory=dict)
    by_weather: dict[str, dict[str, float]] = field(default_factory=dict)
    mase_rows: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "mae": self.mae,
            "rmse": self.rmse,
            "mase": self.mase,
            "pinball": self.pinball,
            "coverage": self.coverage,
            "interval_width": self.interval_width,
            "rows": self.rows,
            "mase_rows": self.mase_rows,
            "by_horizon": self.by_horizon,
            "by_weekday": self.by_weekday,
            "by_lecture": self.by_lecture,
            "by_weather": self.by_weather,
        }


def _fit_one(
    frame: pd.DataFrame,
    quantile: float,
    *,
    columns: tuple[str, ...] | list[str] | None = None,
    max_iter: int,
    learning_rate: float,
    max_leaf_nodes: int,
    min_samples_leaf: int,
    l2_regularization: float,
    threads: int,
    seed: int,
    max_bins: int = 128,
) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=quantile,
        max_iter=max_iter,
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        max_bins=max_bins,
        early_stopping=False,
        random_state=seed,
    )
    x = feature_matrix(frame, columns)
    y = frame["y"].to_numpy(dtype=float)
    weight = frame["weight"].to_numpy(dtype=float) if "weight" in frame else None
    with threadpool_limits(limits=threads or None):
        model.fit(x, y, sample_weight=weight)
    return model


def _tuning(quick: bool) -> dict[str, float | int]:
    if quick:
        return dict(
            max_iter=100,
            learning_rate=0.09,
            max_leaf_nodes=31,
            min_samples_leaf=80,
            l2_regularization=1.0,
        )
    return dict(
        max_iter=320,
        learning_rate=0.05,
        max_leaf_nodes=63,
        min_samples_leaf=50,
        l2_regularization=1.0,
    )


def train_quantile_models(
    frame: pd.DataFrame,
    *,
    columns: tuple[str, ...] | list[str] | None = None,
    quantiles: tuple[tuple[str, float], ...] = QUANTILES,
    quick: bool = False,
    threads: int = 2,
    seed: int = 0,
) -> dict[str, Any]:
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=["y"])
    if frame.empty:
        raise ValueError("no training rows")
    tuning = _tuning(quick)
    models: dict[str, Any] = {}
    for key, quantile in quantiles:
        models[key] = _fit_one(
            frame,
            quantile,
            columns=columns,
            threads=threads,
            seed=seed,
            **tuning,
        )
    return models


def _pinball(y: np.ndarray, prediction: np.ndarray, quantile: float) -> float:
    delta = y - prediction
    return float(np.mean(np.maximum(quantile * delta, (quantile - 1) * delta)))


def baseline_offset(frame: pd.DataFrame, *, fill_zero: bool = True) -> np.ndarray:
    """Robust fallback level for residual targets.

    The seasonal profile is the primary baseline; the same-slot last-week value
    fills gaps.  ``fill_zero=True`` is used for fitting so that missing early
    history behaves like an absolute model.
    """
    n = len(frame)
    values = (
        pd.to_numeric(frame["baseline"], errors="coerce").to_numpy(dtype=float)
        if "baseline" in frame
        else np.full(n, np.nan)
    )
    if "lag7d" in frame:
        last_week = pd.to_numeric(frame["lag7d"], errors="coerce").to_numpy(dtype=float)
        values = np.where(np.isfinite(values), values, last_week)
    if fill_zero:
        values = np.where(np.isfinite(values), values, 0.0)
    return values


def residual_target_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Copy whose target is ``y - baseline`` for residual GBM training."""
    out = frame.copy()
    out["y"] = out["y"].to_numpy(dtype=float) - baseline_offset(frame)
    return out


def _mase_denominator(frame: pd.DataFrame, mask: np.ndarray) -> float:
    y = frame["y"].to_numpy(dtype=float)
    naive = frame["lag7d"].to_numpy(dtype=float) if "lag7d" in frame else np.full_like(y, np.nan)
    valid = mask & np.isfinite(naive)
    if not valid.any():
        return float("nan")
    return float(np.mean(np.abs(y[valid] - naive[valid])))


def _group_metrics(
    frame: pd.DataFrame,
    mask: np.ndarray,
    labels: np.ndarray,
    *,
    quantiles: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, dict[str, float]]:
    y = frame["y"].to_numpy(dtype=float)
    q10, q50, q90 = quantiles
    out: dict[str, dict[str, float]] = {}
    for label in pd.unique(labels[mask]):
        if label is None:
            continue
        group = mask & (labels == label)
        if not group.any():
            continue
        rows = int(group.sum())
        mae = float(np.mean(np.abs(y[group] - q50[group])))
        rmse = float(np.sqrt(np.mean((y[group] - q50[group]) ** 2)))
        coverage = float(np.mean((y[group] >= q10[group]) & (y[group] <= q90[group])))
        width = float(np.mean(q90[group] - q10[group]))
        denom = _mase_denominator(frame, group)
        mase = mae / denom if np.isfinite(denom) and denom > 1e-9 else float("nan")
        out[str(label)] = {
            "mae": mae,
            "rmse": rmse,
            "mase": mase,
            "coverage": coverage,
            "interval_width": width,
            "rows": rows,
        }
    return out


def evaluate_predictions(frame: pd.DataFrame, predictions: pd.DataFrame) -> ModelMetrics:
    y = frame["y"].to_numpy(dtype=float)
    q10 = predictions["q10"].to_numpy(dtype=float)
    q50 = predictions["q50"].to_numpy(dtype=float)
    q90 = predictions["q90"].to_numpy(dtype=float)
    valid = np.isfinite(y) & np.isfinite(q50) & np.isfinite(q10) & np.isfinite(q90)
    if not valid.any():
        raise ValueError("no finite predictions")
    mae = float(np.mean(np.abs(y[valid] - q50[valid])))
    rmse = float(np.sqrt(np.mean((y[valid] - q50[valid]) ** 2)))
    denom = _mase_denominator(frame, valid)
    mase = mae / denom if np.isfinite(denom) and denom > 1e-9 else float("nan")
    mase_rows = int(np.sum(valid & np.isfinite(frame.get("lag7d", pd.Series(np.nan, index=frame.index)).to_numpy(dtype=float))))
    pinball = float(
        np.mean([_pinball(y[valid], q10[valid], 0.1), _pinball(y[valid], q50[valid], 0.5), _pinball(y[valid], q90[valid], 0.9)])
    )
    coverage = float(np.mean((y[valid] >= q10[valid]) & (y[valid] <= q90[valid])))
    width = float(np.mean(q90[valid] - q10[valid]))

    def horizon_labels() -> np.ndarray:
        horizon = frame["horizon_min"].to_numpy(dtype=float) if "horizon_min" in frame else np.zeros(len(frame))
        labels = np.full(len(frame), "0-60", dtype=object)
        for name, predicate in HORIZON_BUCKETS:
            labels[predicate(horizon)] = name
        return labels

    by_horizon = _group_metrics(frame, valid, horizon_labels(), quantiles=(q10, q50, q90))
    weekday = frame["is_weekend"].to_numpy(dtype=float) if "is_weekend" in frame else np.zeros(len(frame))
    by_weekday = _group_metrics(
        frame, valid, np.where(weekday >= 0.5, "weekend", "weekday"), quantiles=(q10, q50, q90)
    )
    lecture = frame["in_lecture"].to_numpy(dtype=float) if "in_lecture" in frame else np.ones(len(frame))
    by_lecture = _group_metrics(
        frame, valid, np.where(lecture >= 0.5, "lecture", "break"), quantiles=(q10, q50, q90)
    )
    rain = frame["is_raining"].to_numpy(dtype=float) if "is_raining" in frame else np.zeros(len(frame))
    by_weather = _group_metrics(
        frame, valid, np.where(rain >= 0.5, "rain", "dry"), quantiles=(q10, q50, q90)
    )
    return ModelMetrics(
        mae=mae,
        rmse=rmse,
        mase=mase,
        pinball=pinball,
        coverage=coverage,
        interval_width=width,
        rows=int(valid.sum()),
        by_horizon=by_horizon,
        by_weekday=by_weekday,
        by_lecture=by_lecture,
        by_weather=by_weather,
        mase_rows=mase_rows,
    )


def evaluate_point(frame: pd.DataFrame, prediction: np.ndarray) -> dict[str, float]:
    y = frame["y"].to_numpy(dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    valid = np.isfinite(y) & np.isfinite(prediction)
    if not valid.any():
        return {"mae": float("nan"), "rmse": float("nan"), "mase": float("nan"), "rows": 0}
    mae = float(np.mean(np.abs(y[valid] - prediction[valid])))
    rmse = float(np.sqrt(np.mean((y[valid] - prediction[valid]) ** 2)))
    naive = frame["lag7d"].to_numpy(dtype=float) if "lag7d" in frame else np.full(len(frame), np.nan)
    naive_valid = valid & np.isfinite(naive)
    denom = (
        float(np.mean(np.abs(y[naive_valid] - naive[naive_valid]))) if naive_valid.any() else float("nan")
    )
    return {
        "mae": mae,
        "rmse": rmse,
        "mase": mae / denom if np.isfinite(denom) and denom > 1e-9 else float("nan"),
        "rows": int(valid.sum()),
    }


def _ensure_private_dir(path: Path) -> None:
    """Create ``path`` if needed with mode 0700 (leave existing modes alone)."""
    path.mkdir(parents=True, exist_ok=True, mode=0o700)


def _restrict_dir(path: Path) -> None:
    """Create ``path`` and force mode 0700 for the service runtime UID."""
    _ensure_private_dir(path)
    os.chmod(path, 0o700)


def _atomic_temp(path: Path) -> tuple[int, str]:
    """Unpredictable temp file next to ``path``, keeping the target's mode."""
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    if path.exists():
        os.fchmod(fd, stat.S_IMODE(path.stat().st_mode))
    return fd, name


@dataclass
class ModelBundle:
    models: dict[str, Any]
    metrics: dict[str, Any]
    version: str
    trained_at: str
    data_watermark: dict[str, Any]
    trained_through: str | None = None
    feature_names: tuple[str, ...] = field(default_factory=lambda: tuple(FEATURE_COLUMNS))
    calibration: dict[str, Any] = field(default_factory=dict)
    torch_model: dict[str, Any] | None = None
    torch_ensemble_weight: float | None = None
    target_mode: str = "absolute"
    training: dict[str, Any] = field(default_factory=dict)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        # Artifacts written by the early v2 quick model may miss newer fields.
        if not getattr(self, "feature_names", None):
            self.feature_names = tuple(FEATURE_COLUMNS)
        if not hasattr(self, "calibration"):
            self.calibration = {}
        if not hasattr(self, "torch_model"):
            self.torch_model = None
        if not hasattr(self, "torch_ensemble_weight"):
            self.torch_ensemble_weight = None
        if not hasattr(self, "target_mode"):
            self.target_mode = "absolute"
        if not hasattr(self, "training"):
            self.training = {}

    def _gbm_predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        x = feature_matrix(frame, self.feature_names)
        out = pd.DataFrame(index=frame.index)
        # HistGradientBoosting's per-tree predictor has a large parallel-region
        # overhead for small frames; two threads is both faster and politer.
        with threadpool_limits(limits=2):
            for key, _ in QUANTILES:
                model = self.models[key]
                out[key] = model.predict(x)
        return out

    def _torch_predict(self, frame: pd.DataFrame) -> pd.DataFrame | None:
        if not self.torch_model:
            return None
        try:
            from .torch_model import predict_quantiles, runtime_available

            if not runtime_available():
                return None
            values = predict_quantiles(
                self.torch_model,
                frame,
                tuple(self.torch_model.get("feature_names") or self.feature_names),
            )
            if values is None:
                return None
            return pd.DataFrame(values, index=frame.index, columns=["q10", "q50", "q90"])
        except Exception:
            log.warning("torch candidate unavailable; using GBM only", exc_info=True)
            self.torch_model = None
            self.torch_ensemble_weight = None
            return None

    def predict(self, frame: pd.DataFrame, *, calibrated: bool = True) -> pd.DataFrame:
        out = self._gbm_predict(frame)
        offset = (
            baseline_offset(frame)
            if self.target_mode == "residual"
            else None
        )
        if offset is not None:
            for key in ("q10", "q50", "q90"):
                out[key] = out[key].to_numpy(dtype=float) + offset
        if self.torch_model:
            torch_out = self._torch_predict(frame)
            if torch_out is not None:
                weight = self.torch_ensemble_weight
                if weight is None:
                    weight = 0.0
                if weight > 0:
                    for key in ("q10", "q50", "q90"):
                        out[key] = (1.0 - weight) * out[key] + weight * torch_out[key]
        values = np.sort(out[["q10", "q50", "q90"]].to_numpy(dtype=float), axis=1)
        out["q10"], out["q50"], out["q90"] = values[:, 0], values[:, 1], values[:, 2]
        if calibrated and self.calibration:
            self._apply_calibration(out, frame)
            values = np.sort(out[["q10", "q50", "q90"]].to_numpy(dtype=float), axis=1)
            out["q10"], out["q50"], out["q90"] = values[:, 0], values[:, 1], values[:, 2]
        return out

    def _apply_calibration(self, out: pd.DataFrame, frame: pd.DataFrame) -> None:
        calibration = self.calibration
        q50 = out["q50"].to_numpy(dtype=float)
        if calibration.get("method") == "cqr":
            horizon = frame["horizon_min"].to_numpy(dtype=float) if "horizon_min" in frame else np.zeros(len(out))
            offsets = {"0-60": None, "60-180": None, "180-360": None, "360+": None}
            buckets = calibration.get("buckets", {})
            default = buckets.get("all", {}).get("offset")
            masks = {name: predicate(horizon) for name, predicate in HORIZON_BUCKETS}
            for name in masks:
                offset = buckets.get(name, {}).get("offset", default)
                offsets[name] = offset
            offset_values = np.full(len(out), default if default is not None else 0.0)
            for name, mask in masks.items():
                if offsets[name] is not None:
                    offset_values[mask] = offsets[name]
            out["q10"] = out["q10"].to_numpy(dtype=float) - offset_values
            out["q90"] = out["q90"].to_numpy(dtype=float) + offset_values
            return
        # Backwards compatibility with the first quick artifact: additive
        # residual quantiles around the median.
        horizon = frame["horizon_min"].to_numpy(dtype=float) if "horizon_min" in frame else np.zeros(len(out))
        lower = np.zeros(len(out))
        upper = np.zeros(len(out))
        for label, predicate in (
            ("0-60", lambda h: h <= 60),
            ("60-180", lambda h: (h > 60) & (h <= 180)),
            ("180+", lambda h: h > 180),
        ):
            mask = predicate(horizon)
            bucket = calibration.get(label) or calibration.get("all")
            if bucket:
                lower[mask] = bucket.get("lower", 0.0)
                upper[mask] = bucket.get("upper", 0.0)
        out["q10"] = np.minimum(out["q10"].to_numpy(dtype=float), q50 + lower)
        out["q90"] = np.maximum(out["q90"].to_numpy(dtype=float), q50 + upper)

    def save(self, path: str | Path, metadata_path: str | Path | None = None) -> None:
        path = Path(path)
        _ensure_private_dir(path.parent)
        fd, temp_name = _atomic_temp(path)
        try:
            with os.fdopen(fd, "wb") as handle:
                joblib.dump(self, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, path)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(temp_name)
            raise
        if metadata_path is not None:
            metadata = {
                "version": self.version,
                "trained_at": self.trained_at,
                "data_watermark": self.data_watermark,
                "trained_through": self.trained_through,
                "metrics": self.metrics,
                "calibration": self.calibration,
                "feature_names": list(self.feature_names),
                "target_mode": self.target_mode,
                "torch": {
                    "available": self.torch_model is not None,
                    "ensemble_weight": self.torch_ensemble_weight,
                },
                "training": self.training,
            }
            _atomic_write_json(Path(metadata_path), metadata)

    @classmethod
    def load(cls, path: str | Path) -> ModelBundle:
        # joblib uses pickle and executes code on load.  Artifacts are a local
        # trust boundary: the model directory is 0700 and owned by the service
        # UID, so only that UID (or root) can supply a file.
        return joblib.load(path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    _ensure_private_dir(path.parent)
    fd, temp_name = _atomic_temp(path)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, default=str)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(temp_name)
        raise


def make_bundle(
    models: dict[str, Any],
    metrics: dict[str, Any],
    *,
    data_watermark: dict[str, Any],
    trained_through: str | None,
    feature_names: tuple[str, ...] | list[str] | None = None,
    training: dict[str, Any] | None = None,
    target_mode: str = "absolute",
) -> ModelBundle:
    version = datetime.now().strftime("%Y%m%dT%H%M%S")
    return ModelBundle(
        models=models,
        metrics=metrics,
        version=version,
        trained_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        data_watermark=data_watermark,
        trained_through=trained_through,
        feature_names=tuple(feature_names or FEATURE_COLUMNS),
        training=training or {},
        target_mode=target_mode,
    )


def conformal_offsets(
    frame: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    target_coverage: float = 0.8,
    min_rows: int = 40,
) -> dict[str, Any]:
    """Split-conformal CQR correction for a two-sided interval.

    The nonconformity score is ``max(q10 - y, y - q90)``.  A positive quantile
    of that score widens the base interval; a negative one narrows it.  The
    finite-sample ``(n + 1)`` correction keeps marginal coverage at or above
    the target on exchangeable data.
    """
    y = frame["y"].to_numpy(dtype=float)
    q10 = predictions["q10"].to_numpy(dtype=float)
    q90 = predictions["q90"].to_numpy(dtype=float)
    valid = np.isfinite(y) & np.isfinite(q10) & np.isfinite(q90)
    score = np.maximum(q10 - y, y - q90)
    horizon = frame["horizon_min"].to_numpy(dtype=float) if "horizon_min" in frame else np.zeros(len(frame))
    buckets: dict[str, dict[str, float]] = {}
    for name, predicate in HORIZON_BUCKETS:
        mask = predicate(horizon) & valid
        if mask.sum() < min_rows:
            continue
        values = np.sort(score[mask])
        rank = int(np.ceil((len(values) + 1) * target_coverage)) - 1
        rank = min(max(rank, 0), len(values) - 1)
        offset = float(values[rank])
        coverage_before = float(np.mean((y[mask] >= q10[mask]) & (y[mask] <= q90[mask])))
        buckets[name] = {
            "offset": offset,
            "rows": int(mask.sum()),
            "coverage_before": coverage_before,
            "width_before": float(np.mean(q90[mask] - q10[mask])),
        }
    if valid.sum() >= min_rows:
        values = np.sort(score[valid])
        rank = int(np.ceil((len(values) + 1) * target_coverage)) - 1
        rank = min(max(rank, 0), len(values) - 1)
        buckets["all"] = {
            "offset": float(values[rank]),
            "rows": int(valid.sum()),
            "coverage_before": float(np.mean((y[valid] >= q10[valid]) & (y[valid] <= q90[valid]))),
            "width_before": float(np.mean(q90[valid] - q10[valid])),
        }
    return {
        "method": "cqr",
        "target_coverage": target_coverage,
        "buckets": buckets,
    }


def calibrate_intervals(bundle: ModelBundle, validation_frame: pd.DataFrame) -> dict[str, Any]:
    predictions = bundle.predict(validation_frame, calibrated=False)
    bundle.calibration = conformal_offsets(validation_frame, predictions)
    return bundle.calibration
