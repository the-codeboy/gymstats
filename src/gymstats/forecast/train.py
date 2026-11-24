"""Train the occupancy model.

Usage::

    uv run gymstats train --days 730
    uv run gymstats train --quick           # fast smoke model
    uv run gymstats train --out var/models/current.joblib
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .. import data as gym_data
from .. import db
from ..config import get_settings
from ..features import build_context, build_training_frame, training_days
from .model import (
    ModelBundle,
    calibrate_intervals,
    choose_median_model,
    evaluate_predictions,
    make_bundle,
    train_quantile_models,
)


def _baseline_metrics(frame: pd.DataFrame) -> dict[str, float]:
    y = frame["y"].to_numpy(dtype=float)
    prediction = frame["baseline"].to_numpy(dtype=float)
    last_week = frame["lag7d"].to_numpy(dtype=float)
    prediction = np.where(np.isfinite(prediction), prediction, last_week)
    valid = np.isfinite(y) & np.isfinite(prediction)
    if not valid.any():
        return {"mae": float("nan"), "rows": 0}
    mae = float(np.mean(np.abs(y[valid] - prediction[valid])))
    seasonal_naive = last_week[valid]
    naive_valid = np.isfinite(seasonal_naive)
    if naive_valid.any():
        denom = float(np.mean(np.abs(y[valid][naive_valid] - seasonal_naive[naive_valid])))
    else:
        denom = float("nan")
    return {
        "mae": mae,
        "mase": mae / denom if np.isfinite(denom) and denom > 1e-9 else float("nan"),
        "rows": int(valid.sum()),
    }


def train_model(
    *,
    days: int = 730,
    quick: bool = False,
    output: Path | None = None,
    seed: int = 0,
) -> tuple[ModelBundle, dict[str, object]]:
    settings = get_settings()
    db.init_db(settings.db_path)
    now = datetime.now(settings.tz)
    today = now.date()
    first_train_day = today - timedelta(days=days)
    series_start = first_train_day - timedelta(days=63)
    gym = gym_data.load_series(settings, start=datetime.combine(series_start, datetime.min.time()))
    if gym.raw.empty:
        raise RuntimeError("no observations in the database")
    context = build_context(settings, gym, first_train_day, today, now=now.replace(tzinfo=None))
    available_days = [d for d in training_days(context) if d < today]
    if len(available_days) < 14:
        raise RuntimeError(f"not enough history to train ({len(available_days)} days)")
    validation_days = 3 if quick else 7
    validation_days = min(validation_days, max(1, len(available_days) // 4))
    train_days = available_days[:-validation_days]
    valid_days = available_days[-validation_days:]
    origins = (7, 9, 11, 13, 15, 17, 19, 21)
    quick_origins = (8, 12, 16, 20)
    frame_train = build_training_frame(
        context,
        train_days,
        origins=quick_origins if quick else origins,
        horizon_min=360 if not quick else 240,
    )
    frame_valid = build_training_frame(
        context,
        valid_days,
        origins=(8, 10, 12, 14, 16, 18, 20, 22) if quick else tuple(range(7, 23)),
        horizon_min=360,
    )
    if frame_train.empty or frame_valid.empty:
        raise RuntimeError("could not build training/validation frames (check weather and history)")
    threads = int(os.getenv("GYMSTATS_TRAIN_THREADS", "2"))
    models, extra = train_quantile_models(frame_train, quick=quick, threads=threads, seed=seed)
    feature_names = list(extra["feature_names"])
    models, point_scores = choose_median_model(models, extra["point"], frame_valid, feature_names)
    bundle = make_bundle(
        models,
        {},
        data_watermark=db.watermark(settings.db_path),
        trained_through=valid_days[-1].isoformat(),
        feature_names=feature_names,
    )
    predictions = bundle.predict(frame_valid)
    metrics_before = evaluate_predictions(frame_valid, predictions)
    calibration = calibrate_intervals(bundle, frame_valid)
    predictions_calibrated = bundle.predict(frame_valid)
    metrics = evaluate_predictions(frame_valid, predictions_calibrated)
    baseline = _baseline_metrics(frame_valid)
    bundle.metrics = {
        "holdout": metrics.as_dict(),
        "coverage_before_calibration": metrics_before.coverage,
        "baseline": baseline,
        "median_candidates": point_scores,
        "calibration": calibration,
        "train_rows": int(len(frame_train)),
        "validation_rows": int(len(frame_valid)),
        "train_days": len(train_days),
        "validation_days": len(valid_days),
        "quick": quick,
    }

    # Refit on all available days so the production artifact sees the latest
    # observations; the reported metrics remain an honest holdout.
    if not quick:
        frame_all = pd.concat([frame_train, frame_valid], axis=0)
        final_models, final_extra = train_quantile_models(frame_all, quick=False, threads=threads, seed=seed)
        final_features = list(final_extra["feature_names"])
        final_models, _ = choose_median_model(final_models, final_extra["point"], frame_valid, final_features)
    else:
        final_models = models
        final_features = feature_names
    bundle.models = final_models
    bundle.feature_names = tuple(final_features)
    bundle.calibration = calibration
    bundle.trained_through = today.isoformat()
    bundle.data_watermark = db.watermark(settings.db_path)

    target = Path(output) if output else settings.model_dir / "current.joblib"
    metadata_path = target.with_suffix(".json")
    bundle.save(target, metadata_path)
    versioned = settings.model_dir / "versions" / f"{bundle.version}.joblib"
    versioned.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(target, versioned)
    (settings.model_dir / "metrics.json").write_text(
        json.dumps(bundle.metrics, indent=2, default=str), encoding="utf-8"
    )
    return bundle, bundle.metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the gym occupancy model")
    parser.add_argument("--days", type=int, default=None, help="days of history (default: env/730)")
    parser.add_argument("--quick", action="store_true", help="small smoke model")
    parser.add_argument("--out", type=Path, default=None, help="artifact output path")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true", help="print metrics as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    days = args.days or get_settings().train_days
    try:
        bundle, metrics = train_model(days=days, quick=args.quick, output=args.out, seed=args.seed)
    except Exception as exc:
        print(f"training failed: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(metrics, indent=2, default=str))
    else:
        print(f"model {bundle.version} saved to {get_settings().model_dir / 'current.joblib'}")
        print(json.dumps(metrics, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
