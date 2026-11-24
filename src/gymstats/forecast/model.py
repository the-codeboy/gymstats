"""Gradient-boosted quantile model and model artifact handling."""

from __future__ import annotations

import json
import os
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

    def as_dict(self) -> dict[str, Any]:
        return {
            "mae": self.mae,
            "rmse": self.rmse,
            "mase": self.mase,
            "pinball": self.pinball,
            "coverage": self.coverage,
            "interval_width": self.interval_width,
            "rows": self.rows,
            "by_horizon": self.by_horizon,
        }


def _fit_one(
    x: pd.DataFrame,
    y: np.ndarray,
    weight: np.ndarray | None,
    *,
    quantile: float | None,
    max_iter: int,
    learning_rate: float,
    max_leaf_nodes: int,
    min_samples_leaf: int,
    l2_regularization: float,
    threads: int,
    seed: int,
) -> HistGradientBoostingRegressor:
    if threads:
        os.environ.setdefault("OMP_NUM_THREADS", str(threads))
        os.environ.setdefault("OPENBLAS_NUM_THREADS", str(threads))
        os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    loss = "squared_error" if quantile is None else "quantile"
    model = HistGradientBoostingRegressor(
        loss=loss,
        quantile=quantile,
        max_iter=max_iter,
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        max_bins=128,
        early_stopping=False,
        random_state=seed,
    )
    with threadpool_limits(limits=threads or None):
        model.fit(x, y, sample_weight=weight)
    return model


def train_quantile_models(
    frame: pd.DataFrame,
    *,
    quick: bool = False,
    threads: int = 2,
    seed: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit median/point and P10/P90 models.

    The median model uses absolute loss (the same loss as the P50 quantile);
    this is deliberately robust to the OCR noise in the archive.
    """
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=["y"])
    if frame.empty:
        raise ValueError("no training rows")
    tuning = (
        dict(max_iter=120, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=60, l2_regularization=1.0)
        if quick
        else dict(max_iter=360, learning_rate=0.055, max_leaf_nodes=63, min_samples_leaf=40, l2_regularization=1.0)
    )
    x_full = feature_matrix(frame)
    # HistGradientBoosting fails when a feature has only one distinct value in
    # the training window (e.g. a holiday flag during a quiet period).  Drop
    # those columns and persist the selected list in the artifact.
    active = [column for column in x_full.columns if x_full[column].nunique(dropna=True) > 1]
    if not active:
        raise ValueError("all features are constant")
    x = x_full[active]
    y = frame["y"].to_numpy(dtype=float)
    weight = frame["weight"].to_numpy(dtype=float) if "weight" in frame else None
    models: dict[str, Any] = {}
    for key, quantile in (("q10", 0.1), ("q50", 0.5), ("q90", 0.9)):
        models[key] = _fit_one(x, y, weight, quantile=quantile, threads=threads, seed=seed, **tuning)
    # A squared-error model is a useful candidate for the point forecast; keep
    # it out of the artifact unless it wins on validation.
    point = _fit_one(x, y, weight, quantile=None, threads=threads, seed=seed, **tuning)
    return models, {"point": point, "tuning": tuning, "feature_names": active}


def _pinball(y: np.ndarray, prediction: np.ndarray, quantile: float) -> float:
    delta = y - prediction
    return float(np.mean(np.maximum(quantile * delta, (quantile - 1) * delta)))


def _mase(y: np.ndarray, prediction: np.ndarray, naive: np.ndarray) -> float:
    denom = float(np.mean(np.abs(y - naive)))
    if not np.isfinite(denom) or denom <= 1e-9:
        return float("nan")
    return float(np.mean(np.abs(y - prediction)) / denom)


def evaluate_predictions(frame: pd.DataFrame, predictions: pd.DataFrame) -> ModelMetrics:
    y = frame["y"].to_numpy(dtype=float)
    q10 = predictions["q10"].to_numpy(dtype=float)
    q50 = predictions["q50"].to_numpy(dtype=float)
    q90 = predictions["q90"].to_numpy(dtype=float)
    baseline = frame["baseline"].to_numpy(dtype=float) if "baseline" in frame else np.full_like(y, np.nan)
    naive = frame["lag7d"].to_numpy(dtype=float) if "lag7d" in frame else np.full_like(y, np.nan)
    # Use the robust seasonal profile as the naive fallback when last-week is
    # missing; MASE is only reported on rows with a finite naive value.
    naive = np.where(np.isfinite(naive), naive, baseline)
    valid = np.isfinite(y) & np.isfinite(q50)
    if not valid.any():
        raise ValueError("no finite predictions")
    mae = float(np.mean(np.abs(y[valid] - q50[valid])))
    rmse = float(np.sqrt(np.mean((y[valid] - q50[valid]) ** 2)))
    mase = _mase(y[valid], q50[valid], naive[valid])
    pinball = float(np.mean([_pinball(y, q10, 0.1), _pinball(y, q50, 0.5), _pinball(y, q90, 0.9)]))
    coverage = float(np.mean((y[valid] >= q10[valid]) & (y[valid] <= q90[valid])))
    width = float(np.mean(q90[valid] - q10[valid]))
    by_horizon: dict[str, dict[str, float]] = {}
    if "horizon_min" in frame:
        horizon = frame["horizon_min"].to_numpy(dtype=float)
        for label, mask in (
            ("0-60", horizon <= 60),
            ("60-180", (horizon > 60) & (horizon <= 180)),
            ("180-360", horizon > 180),
        ):
            mask = mask & valid
            if mask.any():
                by_horizon[label] = {
                    "mae": float(np.mean(np.abs(y[mask] - q50[mask]))),
                    "rows": int(mask.sum()),
                }
    return ModelMetrics(
        mae=mae,
        rmse=rmse,
        mase=mase,
        pinball=pinball,
        coverage=coverage,
        interval_width=width,
        rows=int(valid.sum()),
        by_horizon=by_horizon,
    )


@dataclass
class ModelBundle:
    models: dict[str, Any]
    maes: dict[str, float]
    metrics: dict[str, Any]
    version: str
    trained_at: str
    data_watermark: dict[str, Any]
    trained_through: str | None = None
    feature_names: tuple[str, ...] = field(default_factory=lambda: tuple(FEATURE_COLUMNS))
    calibration: dict[str, dict[str, float]] = field(default_factory=dict)

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        x = feature_matrix(frame, list(self.feature_names))
        out = pd.DataFrame(index=frame.index)
        for key, model in self.models.items():
            out[key] = model.predict(x)
        # Sort quantiles pointwise; a tree ensemble can occasionally cross.
        values = np.sort(out[["q10", "q50", "q90"]].to_numpy(), axis=1)
        out["q10"], out["q50"], out["q90"] = values[:, 0], values[:, 1], values[:, 2]
        if self.calibration and "horizon_min" in frame:
            horizon = frame["horizon_min"].to_numpy(dtype=float)
            lower = np.zeros(len(out))
            upper = np.zeros(len(out))
            for label, mask in (
                ("0-60", horizon <= 60),
                ("60-180", (horizon > 60) & (horizon <= 180)),
                ("180+", horizon > 180),
            ):
                bucket = self.calibration.get(label) or self.calibration.get("all")
                if bucket:
                    lower[mask] = bucket["lower"]
                    upper[mask] = bucket["upper"]
            out["q10"] = np.minimum(out["q10"].to_numpy(), out["q50"].to_numpy() + lower)
            out["q90"] = np.maximum(out["q90"].to_numpy(), out["q50"].to_numpy() + upper)
        return out

    def save(self, path: str | Path, metadata_path: str | Path | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".tmp")
        joblib.dump(self, temp)
        temp.replace(path)
        if metadata_path is not None:
            metadata = {
                "version": self.version,
                "trained_at": self.trained_at,
                "data_watermark": self.data_watermark,
                "trained_through": self.trained_through,
                "metrics": self.metrics,
                "calibration": self.calibration,
                "feature_names": list(self.feature_names),
            }
            metadata_path = Path(metadata_path)
            metadata_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
            tmp.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
            tmp.replace(metadata_path)

    @classmethod
    def load(cls, path: str | Path) -> ModelBundle:
        return joblib.load(path)


def make_bundle(
    models: dict[str, Any],
    metrics: dict[str, Any],
    *,
    data_watermark: dict[str, Any],
    trained_through: str | None,
    feature_names: list[str] | None = None,
) -> ModelBundle:
    version = datetime.now().strftime("%Y%m%dT%H%M%S")
    return ModelBundle(
        models=models,
        maes={},
        metrics=metrics,
        version=version,
        trained_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        data_watermark=data_watermark,
        trained_through=trained_through,
        feature_names=tuple(feature_names or FEATURE_COLUMNS),
    )


def calibrate_intervals(bundle: ModelBundle, validation_frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Split-conformal-style residual quantiles for the 80% interval.

    Tree quantile models are often under-covered on rare busy days.  Widening
    the interval so that the validation residuals have 10% mass on each side
    fixes the marginal coverage without making the median less accurate.
    """
    predictions = bundle.predict(validation_frame)
    y = validation_frame["y"].to_numpy(dtype=float)
    residual = y - predictions["q50"].to_numpy(dtype=float)
    horizon = validation_frame["horizon_min"].to_numpy(dtype=float) if "horizon_min" in validation_frame else np.zeros(len(validation_frame))
    calibration: dict[str, dict[str, float]] = {}
    for label, mask in (
        ("0-60", horizon <= 60),
        ("60-180", (horizon > 60) & (horizon <= 180)),
        ("180+", horizon > 180),
    ):
        if mask.sum() < 30:
            continue
        r = residual[mask]
        r = r[np.isfinite(r)]
        if len(r) < 30:
            continue
        calibration[label] = {
            "lower": float(np.quantile(r, 0.1)),
            "upper": float(np.quantile(r, 0.9)),
        }
    r = residual[np.isfinite(residual)]
    if len(r) >= 30:
        calibration["all"] = {
            "lower": float(np.quantile(r, 0.1)),
            "upper": float(np.quantile(r, 0.9)),
        }
    bundle.calibration = calibration
    return calibration


def model_metrics_dict(metrics: ModelMetrics) -> dict[str, Any]:
    return metrics.as_dict()


def choose_median_model(
    models: dict[str, Any],
    point: Any,
    validation_frame: pd.DataFrame,
    feature_names: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Choose between quantile-0.5 and squared-error point models on validation."""
    x = feature_matrix(validation_frame, feature_names or list(FEATURE_COLUMNS))
    y = validation_frame["y"].to_numpy(dtype=float)
    candidates = {"q50": models["q50"], "point": point}
    scores = {name: float(np.mean(np.abs(model.predict(x) - y))) for name, model in candidates.items()}
    if scores["point"] < scores["q50"] - 0.05:
        models["q50"] = point
    return models, scores
