"""Train the occupancy model.

Usage::

    uv run gymstats train --days 730
    uv run gymstats train --quick           # fast smoke model
    uv run gymstats train --quick --no-torch
    uv run gymstats train --out var/models/current.joblib

The evaluation split is chronological: train | calibration | test.  The
calibration block fits the split-conformal interval; the test block is reported
once and never used to select features or hyperparameters.  The production
artifact is then refit on all available days with recency weights.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import data as gym_data
from .. import db
from ..config import Settings, get_settings
from ..features import (
    CALENDAR_FEATURES,
    QUICK_ORIGIN_RULES,
    TIME_FEATURES,
    WEATHER_FEATURES,
    build_context,
    build_training_frame,
    select_active_features,
    set_recency_weights,
    training_days,
)
from .model import (
    ModelBundle,
    _atomic_temp,
    _ensure_private_dir,
    _restrict_dir,
    calibrate_intervals,
    evaluate_point,
    evaluate_predictions,
    make_bundle,
    residual_target_frame,
    train_quantile_models,
)


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _atomic_write(path: Path, text: str) -> None:
    path = Path(path)
    _ensure_private_dir(path.parent)
    fd, temp_name = _atomic_temp(path)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(temp_name)
        raise


def _copy_atomic(source: Path, target: Path) -> None:
    target = Path(target)
    _restrict_dir(target.parent)
    fd, temp_name = _atomic_temp(target)
    try:
        with os.fdopen(fd, "wb") as dst, source.open("rb") as src:
            shutil.copyfileobj(src, dst)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(temp_name, target)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(temp_name)
        raise


def _baseline_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    seasonal = frame["baseline"].to_numpy(dtype=float) if "baseline" in frame else np.full(len(frame), np.nan)
    last_week = frame["lag7d"].to_numpy(dtype=float) if "lag7d" in frame else np.full(len(frame), np.nan)
    fallback = np.where(np.isfinite(seasonal), seasonal, last_week)
    out: dict[str, Any] = {}
    out["seasonal_profile"] = evaluate_point(frame, fallback)
    out["last_week"] = evaluate_point(frame, last_week)
    return out


def _ensemble_weight(
    frame: pd.DataFrame,
    gbm: pd.DataFrame,
    torch_values: np.ndarray,
) -> tuple[float, dict[str, float]]:
    """Choose a torch blend weight on the calibration block."""
    best_weight = 0.0
    best_mae = evaluate_point(frame, gbm["q50"].to_numpy(dtype=float))["mae"]
    scores = {"0.0": best_mae}
    for weight in (0.2, 0.35, 0.5, 0.65, 0.8, 1.0):
        blended = (1.0 - weight) * gbm["q50"].to_numpy(dtype=float) + weight * torch_values[:, 1]
        mae = evaluate_point(frame, blended)["mae"]
        scores[f"{weight:.2f}"] = mae
        if mae < best_mae - 0.01:
            best_mae = mae
            best_weight = weight
    return best_weight, scores


def train_model(
    *,
    days: int = 730,
    quick: bool = False,
    output: Path | None = None,
    seed: int = 0,
    settings: Settings | None = None,
    threads: int | None = None,
    use_torch: bool | None = None,
    torch_device: str = "auto",
    max_seconds: float | None = None,
) -> tuple[ModelBundle, dict[str, Any]]:
    settings = settings or get_settings()
    db.init_db(settings.db_path)
    started = time.monotonic()
    threads = int(threads if threads is not None else os.getenv("GYMSTATS_TRAIN_THREADS", "2"))
    now = datetime.now(settings.tz)
    today = now.date()
    first_train_day = today - timedelta(days=days)
    series_start = first_train_day - timedelta(days=63)
    gym = gym_data.load_series(settings, start=datetime.combine(series_start, datetime.min.time()))
    if gym.raw.empty:
        raise RuntimeError("no observations in the database")
    context = build_context(
        settings,
        gym,
        first_train_day,
        today,
        now=now.replace(tzinfo=None),
        weather_mode="lead",
    )
    available_days = [d for d in training_days(context) if d < today]
    if len(available_days) < 14:
        raise RuntimeError(f"not enough history to train ({len(available_days)} days)")
    n_test = 3 if quick else 7
    n_calib = 3 if quick else 7
    n_test = min(n_test, max(1, len(available_days) // 6))
    n_calib = min(n_calib, max(1, len(available_days) // 6))
    test_days = available_days[-n_test:]
    calib_days = available_days[-(n_test + n_calib) : -n_test]
    train_days = available_days[: -(n_test + n_calib)]
    if len(train_days) < 14:
        raise RuntimeError("not enough training days after the chronological split")

    frame_all = build_training_frame(
        context, available_days, rules=QUICK_ORIGIN_RULES
    )
    if frame_all.empty:
        raise RuntimeError("could not build a training frame (check history and weather)")
    frame_all = frame_all[frame_all["y"].notna()]
    train_all = frame_all[frame_all["day"].isin(train_days)]
    calib_frame = frame_all[frame_all["day"].isin(calib_days)]
    test_frame = frame_all[frame_all["day"].isin(test_days)]
    if train_all.empty or calib_frame.empty or test_frame.empty:
        raise RuntimeError("empty train/calibration/test split")
    train_all = set_recency_weights(train_all, train_days[-1])
    calib_frame = set_recency_weights(calib_frame, calib_days[-1])
    test_frame = set_recency_weights(test_frame, test_days[-1])

    timings: dict[str, float] = {}
    active_features = select_active_features(train_all)
    if not active_features:
        raise RuntimeError("no usable feature columns in the training split")
    fit_started = time.monotonic()
    models = train_quantile_models(
        residual_target_frame(train_all),
        columns=active_features,
        quick=quick,
        threads=threads,
        seed=seed,
    )
    timings["gbm_fit_seconds"] = round(time.monotonic() - fit_started, 2)
    bundle = make_bundle(
        models,
        {},
        data_watermark=db.watermark(settings.db_path),
        trained_through=test_days[-1].isoformat(),
        feature_names=active_features,
        training={"days": days, "quick": quick, "threads": threads},
        target_mode="residual",
    )

    torch_info: dict[str, Any] = {"available": False, "trained": False}
    if use_torch is None:
        use_torch = os.getenv("GYMSTATS_DISABLE_TORCH", "").lower() not in {"1", "true", "yes"}
    if use_torch:
        try:
            from .torch_model import runtime_available, train_quantile_mlp

            if runtime_available():
                torch_started = time.monotonic()
                artifact, info = train_quantile_mlp(
                    train_all,
                    calib_frame,
                    active_features,
                    threads=threads,
                    device=torch_device,
                    seed=seed,
                    max_epochs=10 if quick else 30,
                    patience=3 if quick else 5,
                    max_seconds=(max_seconds or 180) if quick else (max_seconds or 360),
                )
                torch_info = dict(info)
                if artifact is not None:
                    raw = bundle.predict(calib_frame, calibrated=False)
                    from .torch_model import predict_quantiles

                    values = predict_quantiles(artifact, calib_frame, active_features)
                    if values is not None:
                        weight, scores = _ensemble_weight(calib_frame, raw, values)
                        torch_info["ensemble_weight"] = weight
                        torch_info["mae_candidates"] = scores
                        if weight > 0:
                            bundle.torch_model = artifact
                            bundle.torch_ensemble_weight = weight
                        else:
                            torch_info["trained"] = False
                            torch_info["reason"] = "no calibration improvement"
                timings["torch_seconds"] = round(time.monotonic() - torch_started, 2)
            else:
                torch_info = {"available": False, "trained": False, "reason": "torch not installed"}
        except Exception as exc:  # optional path must never break training
            torch_info = {"available": True, "trained": False, "reason": f"{type(exc).__name__}: {exc}"}

    calib_started = time.monotonic()
    calibration = calibrate_intervals(bundle, calib_frame)
    metrics_before = evaluate_predictions(test_frame, bundle.predict(test_frame, calibrated=False))
    predictions = bundle.predict(test_frame)
    metrics = evaluate_predictions(test_frame, predictions)
    timings["calibration_seconds"] = round(time.monotonic() - calib_started, 2)

    # Production artifact: refit on the complete history with recency weights.
    refit_started = time.monotonic()
    frame_prod = set_recency_weights(frame_all, available_days[-1])
    production_features = select_active_features(frame_prod)
    if production_features:
        active_features = production_features
    final_models = train_quantile_models(
        residual_target_frame(frame_prod),
        columns=active_features,
        quick=quick,
        threads=threads,
        seed=seed,
    )
    timings["refit_seconds"] = round(time.monotonic() - refit_started, 2)
    bundle.models = final_models
    bundle.feature_names = active_features
    bundle.calibration = calibration
    bundle.trained_through = today.isoformat()
    bundle.data_watermark = db.watermark(settings.db_path)
    timings["total_seconds"] = round(time.monotonic() - started, 2)
    timings["process_cpu_seconds"] = round(time.process_time(), 2)

    bundle.metrics = {
        "holdout": metrics.as_dict(),
        "holdout_before_calibration": metrics_before.as_dict(),
        "baseline": _baseline_metrics(test_frame),
        "calibration": calibration,
        "splits": {
            "train_days": len(train_days),
            "calibration_days": len(calib_days),
            "test_days": len(test_days),
            "train_start": train_days[0].isoformat(),
            "train_end": train_days[-1].isoformat(),
            "calibration_start": calib_days[0].isoformat(),
            "calibration_end": calib_days[-1].isoformat(),
            "test_start": test_days[0].isoformat(),
            "test_end": test_days[-1].isoformat(),
        },
        "rows": {
            "train": int(len(train_all)),
            "calibration": int(len(calib_frame)),
            "test": int(len(test_frame)),
            "production": int(len(frame_prod)),
        },
        "torch": torch_info,
        "timing": timings,
        "quick": quick,
        "threads": threads,
        "target_mode": bundle.target_mode,
        "feature_count": len(active_features),
        "feature_names": list(active_features),
        "feature_groups": {
            "time": sum(c in TIME_FEATURES for c in active_features),
            "calendar": sum(c in CALENDAR_FEATURES for c in active_features),
            "weather": sum(c in WEATHER_FEATURES for c in active_features),
        },
    }
    bundle.training = {
        "quick": quick,
        "days": days,
        "threads": threads,
        "timing": timings,
        "torch": torch_info,
        "target_mode": bundle.target_mode,
    }

    target = Path(output) if output else settings.model_dir / "current.joblib"
    _restrict_dir(settings.model_dir)
    metadata_path = target.with_suffix(".json")
    bundle.save(target, metadata_path)
    versioned = settings.model_dir / "versions" / f"{bundle.version}.joblib"
    _copy_atomic(target, versioned)
    _atomic_write(
        settings.model_dir / "metrics.json",
        json.dumps(_json_safe(bundle.metrics), indent=2),
    )
    return bundle, bundle.metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the gym occupancy model")
    parser.add_argument("--days", type=int, default=None, help="days of history (default: env/730)")
    parser.add_argument("--quick", action="store_true", help="small smoke model")
    parser.add_argument("--out", type=Path, default=None, help="artifact output path")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=None, help="BLAS threads (default: 2)")
    parser.add_argument("--device", default=None, help="torch device: auto/cuda/xpu/mps/cpu")
    parser.add_argument("--torch", dest="use_torch", action="store_true", default=None)
    parser.add_argument("--no-torch", dest="use_torch", action="store_false")
    parser.add_argument("--max-seconds", type=float, default=None, help="torch training cap")
    parser.add_argument("--json", action="store_true", help="print metrics as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()
    days = args.days or settings.train_days
    try:
        bundle, metrics = train_model(
            days=days,
            quick=args.quick,
            output=args.out,
            seed=args.seed,
            settings=settings,
            threads=args.threads,
            use_torch=args.use_torch,
            torch_device=args.device or settings.torch_device,
            max_seconds=args.max_seconds,
        )
    except Exception as exc:
        print(f"training failed: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(metrics, indent=2, default=str))
    else:
        print(f"model {bundle.version} saved to {settings.model_dir / 'current.joblib'}")
        print(json.dumps(metrics, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
