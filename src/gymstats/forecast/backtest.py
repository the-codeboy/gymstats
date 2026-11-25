"""Rolling-origin backtest with horizon, calendar and weather ablations.

Each fold has three chronological blocks:

``train | calibration | test``

The model is fit on train, the 80% interval is calibrated on the unseen
calibration block, and the test block is scored once.  Test blocks of different
folds do not overlap.  Weather for every row comes from the archived
previous-run forecast for that row's lead, so this is a lead-time-honest
evaluation.  The ``observed_weather_proxy`` ablation deliberately uses
reanalysis weather (including the target day) as an upper bound and quantifies
how much an optimistic evaluation would overstate the result.

Run with::

    uv run gymstats backtest --json

This is intentionally not part of the web request path.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import data as gym_data
from .. import db
from ..config import Settings, get_settings
from ..features import (
    CALENDAR_FEATURES,
    FEATURE_COLUMNS,
    WEATHER_FEATURES,
    build_context,
    build_training_frame,
    feature_matrix,
    select_active_features,
    set_recency_weights,
    training_days,
)
from .model import (
    baseline_offset,
    calibrate_intervals,
    evaluate_point,
    evaluate_predictions,
    make_bundle,
    residual_target_frame,
    train_quantile_models,
)

NO_WEATHER_COLUMNS = tuple(c for c in FEATURE_COLUMNS if c not in set(WEATHER_FEATURES))
NO_CALENDAR_COLUMNS = tuple(c for c in FEATURE_COLUMNS if c not in set(CALENDAR_FEATURES))


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    temp.write_text(json.dumps(_json_safe(payload), indent=2), encoding="utf-8")
    os.replace(temp, path)


def _point_metrics(frame: pd.DataFrame, prediction: np.ndarray) -> dict[str, Any]:
    base = evaluate_point(frame, prediction)
    horizon = frame["horizon_min"].to_numpy(dtype=float)
    by_horizon: dict[str, dict[str, float]] = {}
    for label, mask in (
        ("0-60", horizon <= 60),
        ("60-180", (horizon > 60) & (horizon <= 180)),
        ("180-360", (horizon > 180) & (horizon <= 360)),
        ("360+", horizon > 360),
    ):
        if mask.any():
            by_horizon[label] = evaluate_point(frame[mask], prediction[mask])
    base["by_horizon"] = by_horizon
    return base


def _split_frames(
    frame: pd.DataFrame,
    *,
    first_day: date,
    test_start: date,
    test_end: date,
    calibration_start: date,
    calibration_end: date,
    train_end: date,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = frame[(frame["day"] >= first_day) & (frame["day"] <= train_end)]
    calibration = frame[(frame["day"] >= calibration_start) & (frame["day"] <= calibration_end)]
    test = frame[(frame["day"] >= test_start) & (frame["day"] <= test_end)]
    return train, calibration, test


def _fit_full(train: pd.DataFrame, *, quick: bool, threads: int, seed: int) -> tuple[dict[str, Any], tuple[str, ...]]:
    columns = select_active_features(train)
    models = train_quantile_models(
        residual_target_frame(train),
        columns=columns,
        quick=quick,
        threads=threads,
        seed=seed,
    )
    return models, columns


def _predict_q50(models: dict[str, Any], frame: pd.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
    from ..features import feature_matrix

    return models["q50"].predict(feature_matrix(frame, columns))


def run_backtest(
    *,
    settings: Settings | None = None,
    folds: int = 4,
    test_days: int = 7,
    calibration_days: int = 7,
    gap_days: int = 1,
    fold_stride_days: int = 90,
    days: int = 900,
    quick: bool = True,
    threads: int = 2,
    seed: int = 0,
    output: Path | None = None,
    include_observed_proxy: bool = True,
) -> dict[str, Any]:
    settings = settings or get_settings()
    started = time.monotonic()
    now = datetime.now(settings.tz)
    today = now.date()
    first_day = today - timedelta(days=days)
    gym = gym_data.load_series(
        settings, start=datetime.combine(first_day - timedelta(days=63), datetime.min.time())
    )
    if gym.raw.empty:
        raise RuntimeError("no observations to backtest")
    context = build_context(
        settings,
        gym,
        first_day,
        today - timedelta(days=1),
        now=now.replace(tzinfo=None),
        weather_mode="lead",
    )
    available_days = [d for d in training_days(context) if d < today]
    if len(available_days) < folds * (test_days + calibration_days) + 60:
        # Keep the last usable history instead of failing on a short database.
        test_days = max(2, min(test_days, len(available_days) // 8))
        calibration_days = max(2, min(calibration_days, len(available_days) // 8))
        folds = max(1, min(folds, len(available_days) // 40))
    build_started = time.monotonic()
    frame_all = build_training_frame(context, available_days, quick=quick)
    frame_all = frame_all.replace([np.inf, -np.inf], np.nan)
    frame_all = frame_all[frame_all["y"].notna()]
    if frame_all.empty:
        raise RuntimeError("empty backtest frame")
    build_seconds = time.monotonic() - build_started

    observed_frame: pd.DataFrame | None = None
    observed_build_seconds = 0.0
    if include_observed_proxy:
        observed_context = build_context(
            settings,
            gym,
            first_day,
            today - timedelta(days=1),
            now=now.replace(tzinfo=None),
            weather_mode="observed",
        )
        observed_started = time.monotonic()
        observed_frame = build_training_frame(observed_context, available_days, quick=quick)
        observed_frame = observed_frame.replace([np.inf, -np.inf], np.nan)
        observed_frame = observed_frame[observed_frame["y"].notna()]
        observed_build_seconds = time.monotonic() - observed_started

    folds_out: list[dict[str, Any]] = []
    test_frames: list[pd.DataFrame] = []
    test_predictions: list[pd.DataFrame] = []
    ablation_frames: dict[str, list[pd.DataFrame]] = {
        "full_q50": [],
        "no_weather": [],
        "no_calendar": [],
        "observed_weather_proxy": [],
    }
    fit_seconds = 0.0
    last_day = available_days[-1]
    used_folds = 0
    latest_features: tuple[str, ...] = tuple(FEATURE_COLUMNS)
    for fold_index in range(folds):
        # Seasonal rolling origin: test blocks are spaced across the year so
        # lecture, exam/break and weekend/weekday effects are all represented.
        test_end = last_day - timedelta(days=fold_index * fold_stride_days)
        test_start = test_end - timedelta(days=test_days - 1)
        calibration_end = test_start - timedelta(days=gap_days + 1)
        calibration_start = calibration_end - timedelta(days=calibration_days - 1)
        train_end = calibration_start - timedelta(days=gap_days + 1)
        if train_end < first_day + timedelta(days=45):
            continue
        train, calibration, test = _split_frames(
            frame_all,
            first_day=first_day,
            test_start=test_start,
            test_end=test_end,
            calibration_start=calibration_start,
            calibration_end=calibration_end,
            train_end=train_end,
        )
        if len(train) < 500 or len(calibration) < 100 or len(test) < 100:
            continue
        used_folds += 1
        fold_started = time.monotonic()
        train = set_recency_weights(train, train_end)
        calibration = set_recency_weights(calibration, calibration_end)
        models, active_features = _fit_full(train, quick=quick, threads=threads, seed=seed)
        latest_features = active_features
        bundle = make_bundle(
            models,
            {},
            data_watermark=db.watermark(settings.db_path),
            trained_through=test_end.isoformat(),
            feature_names=active_features,
            target_mode="residual",
        )
        calibration_info = calibrate_intervals(bundle, calibration)
        before = evaluate_predictions(test, bundle.predict(test, calibrated=False))
        predictions = bundle.predict(test)
        metrics = evaluate_predictions(test, predictions)
        test_with_fold = test.copy()
        test_with_fold["fold"] = fold_index
        predictions = predictions.copy()
        predictions["fold"] = fold_index
        test_frames.append(test_with_fold)
        test_predictions.append(predictions)

        # Feature ablation baseline: the production residual target without
        # calibration, so weather/calendar deltas are like-for-like.
        q50_full = _predict_q50(models, test, active_features) + baseline_offset(test)
        full_q50_metrics = _point_metrics(test, q50_full)
        ablation_frames["full_q50"].append(
            pd.DataFrame(
                {
                    "y": test["y"].to_numpy(),
                    "prediction": q50_full,
                    "horizon": test["horizon_min"].to_numpy(),
                    "lag7d": test["lag7d"].to_numpy(),
                }
            )
        )

        ablation_models: dict[str, Any] = {}
        for name, base_columns in (
            ("no_weather", NO_WEATHER_COLUMNS),
            ("no_calendar", NO_CALENDAR_COLUMNS),
        ):
            columns = select_active_features(train, base_columns)
            ablation_models[name] = train_quantile_models(
                residual_target_frame(train),
                columns=columns,
                quantiles=(("q50", 0.5),),
                quick=quick,
                threads=threads,
                seed=seed,
            )["q50"]
            prediction = ablation_models[name].predict(feature_matrix(test, columns)) + baseline_offset(test)
            ablation_frames[name].append(
                pd.DataFrame(
                    {
                        "y": test["y"].to_numpy(),
                        "prediction": prediction,
                        "horizon": test["horizon_min"].to_numpy(),
                        "lag7d": test["lag7d"].to_numpy(),
                    }
                )
            )
        if observed_frame is not None:
            obs_train = observed_frame[(observed_frame["day"] >= first_day) & (observed_frame["day"] <= train_end)]
            obs_test = observed_frame[(observed_frame["day"] >= test_start) & (observed_frame["day"] <= test_end)]
            if len(obs_train) >= 500 and len(obs_test) >= 100:
                obs_train = set_recency_weights(obs_train, train_end)
                obs_columns = select_active_features(obs_train)
                obs_model = train_quantile_models(
                    residual_target_frame(obs_train),
                    columns=obs_columns,
                    quantiles=(("q50", 0.5),),
                    quick=quick,
                    threads=threads,
                    seed=seed,
                )["q50"]
                obs_prediction = _predict_q50({"q50": obs_model}, obs_test, obs_columns) + baseline_offset(obs_test)
                ablation_frames["observed_weather_proxy"].append(
                    pd.DataFrame(
                        {
                            "y": obs_test["y"].to_numpy(),
                            "prediction": obs_prediction,
                            "horizon": obs_test["horizon_min"].to_numpy(),
                            "lag7d": obs_test["lag7d"].to_numpy(),
                        }
                    )
                )

        folds_out.append(
            {
                "fold": fold_index,
                "train_start": str(train["day"].min()),
                "train_end": train_end.isoformat(),
                "calibration_start": calibration_start.isoformat(),
                "calibration_end": calibration_end.isoformat(),
                "test_start": test_start.isoformat(),
                "test_end": test_end.isoformat(),
                "rows": {
                    "train": int(len(train)),
                    "calibration": int(len(calibration)),
                    "test": int(len(test)),
                },
                "model": metrics.as_dict(),
                "model_before_calibration": {
                    "coverage": before.coverage,
                    "interval_width": before.interval_width,
                    "pinball": before.pinball,
                },
                "calibration": calibration_info,
                "full_q50": full_q50_metrics,
                "seconds": round(time.monotonic() - fold_started, 2),
            }
        )
        fit_seconds += time.monotonic() - fold_started

    if not folds_out:
        raise RuntimeError("no fold had enough rows; use a longer history")
    test_frame = pd.concat(test_frames, axis=0)
    prediction_frame = pd.concat(test_predictions, axis=0)
    full_metrics = evaluate_predictions(test_frame, prediction_frame)
    baseline_seasonal = test_frame["baseline"].to_numpy(dtype=float)
    baseline_last_week = test_frame["lag7d"].to_numpy(dtype=float)
    baseline_last_week = np.where(
        np.isfinite(baseline_last_week), baseline_last_week, baseline_seasonal
    )

    ablations: dict[str, Any] = {}
    for name, frames in ablation_frames.items():
        if not frames:
            continue
        combined = pd.concat(frames, axis=0)
        prediction = combined["prediction"].to_numpy(dtype=float)
        metrics = evaluate_point(combined, prediction)
        horizon = combined["horizon"].to_numpy(dtype=float)
        by_horizon = {}
        for label, mask in (
            ("0-60", horizon <= 60),
            ("60-180", (horizon > 60) & (horizon <= 180)),
            ("180-360", (horizon > 180) & (horizon <= 360)),
            ("360+", horizon > 360),
        ):
            if mask.any():
                by_horizon[label] = evaluate_point(combined[mask], prediction[mask])
        metrics["by_horizon"] = by_horizon
        ablations[name] = metrics
    full_q50 = ablations.get("full_q50", {})
    if full_q50:
        for name in ("no_weather", "no_calendar", "observed_weather_proxy"):
            if name in ablations and full_q50.get("mae"):
                ablations[name]["mae_delta_vs_full"] = ablations[name]["mae"] - full_q50["mae"]
                ablations[name]["mase_delta_vs_full"] = ablations[name]["mase"] - full_q50["mase"]

    calibration_buckets = {
        name: {
            key: value
            for key, value in bucket.items()
            if key in {"mae", "rmse", "mase", "coverage", "interval_width", "rows"}
        }
        for name, bucket in full_metrics.by_horizon.items()
    }
    before_calibration = {
        "coverage": float(
            np.mean([f["model_before_calibration"]["coverage"] for f in folds_out])
        ),
        "interval_width": float(
            np.mean([f["model_before_calibration"]["interval_width"] for f in folds_out])
        ),
        "pinball": float(np.mean([f["model_before_calibration"]["pinball"] for f in folds_out])),
    }
    report = {
        "generated_at": datetime.now(settings.tz).isoformat(timespec="seconds"),
        "methodology": {
            "validation": "seasonal rolling-origin train|calibration|test, non-overlapping test blocks every ~90 days",
            "gap_days": gap_days,
            "folds": used_folds,
            "test_days_per_fold": test_days,
            "calibration_days_per_fold": calibration_days,
            "fold_stride_days": fold_stride_days,
            "weather": "previous-runs archived forecast at the row's lead (lead-time honest)",
            "weather_proxy": "observed_weather_proxy uses reanalysis at the target time (upper bound, not production)",
            "model": "HistGradientBoosting quantile P10/P50/P90 on baseline residuals with recency weights",
            "calibration": "split-conformal CQR on the calibration block",
            "ablation_target": "ablations use the same residual target as production",
            "hyperparameters": "quick" if quick else "full",
            "mase_denominator": "same-weekday-last-week absolute error",
        },
        "data": {
            "first_day": str(frame_all["day"].min()),
            "last_day": str(frame_all["day"].max()),
            "rows": int(len(frame_all)),
            "weather_missing_rate": float(frame_all["weather_missing"].mean()),
        },
        "model": full_metrics.as_dict(),
        "target_mode": "residual",
        "features": {
            "count": len(latest_features),
            "names": list(latest_features),
            "weather": sum(name in WEATHER_FEATURES for name in latest_features),
            "calendar": sum(name in CALENDAR_FEATURES for name in latest_features),
        },
        "baseline": {
            "seasonal_profile": _point_metrics(test_frame, baseline_seasonal),
            "last_week": _point_metrics(test_frame, baseline_last_week),
        },
        "ablations": ablations,
        "calibration": {
            "target_coverage": 0.8,
            "coverage": full_metrics.coverage,
            "interval_width": full_metrics.interval_width,
            "coverage_before": before_calibration["coverage"],
            "interval_width_before": before_calibration["interval_width"],
            "pinball_before": before_calibration["pinball"],
            "by_horizon": calibration_buckets,
            "offsets": [
                {
                    "fold": fold["fold"],
                    "buckets": fold["calibration"].get("buckets", {}),
                }
                for fold in folds_out
            ],
        },
        "folds": folds_out,
        "timing": {
            "frame_build_seconds": round(build_seconds, 2),
            "observed_proxy_build_seconds": round(observed_build_seconds, 2),
            "fit_and_eval_seconds": round(fit_seconds, 2),
            "total_seconds": round(time.monotonic() - started, 2),
            "threads": threads,
        },
    }
    # Coverage before calibration is only meaningful on the first fold (each
    # fold calibrates its own model); the per-fold block keeps the detail.
    report["model_before_calibration"] = {
        "coverage": float(np.mean([f["model_before_calibration"]["coverage"] for f in folds_out])),
        "interval_width": float(
            np.mean([f["model_before_calibration"]["interval_width"] for f in folds_out])
        ),
        "pinball": float(np.mean([f["model_before_calibration"]["pinball"] for f in folds_out])),
    }
    output = output or Path("reports/backtest.json")
    _atomic_write_json(output, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rolling-origin backtest for the gym model")
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--test-days", type=int, default=7)
    parser.add_argument("--calibration-days", type=int, default=7)
    parser.add_argument("--fold-stride-days", type=int, default=90)
    parser.add_argument("--days", type=int, default=900)
    parser.add_argument("--full", action="store_true", help="use full hyperparameters (slower)")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-observed-proxy", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("reports/backtest.json"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = run_backtest(
            folds=args.folds,
            test_days=args.test_days,
            calibration_days=args.calibration_days,
            days=args.days,
            quick=not args.full,
            threads=args.threads,
            seed=args.seed,
            output=args.out,
            include_observed_proxy=not args.no_observed_proxy,
        )
    except Exception as exc:
        print(f"backtest failed: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(
            json.dumps(
                {
                    "model": report["model"],
                    "baseline": report["baseline"],
                    "ablations": {
                        name: {k: v for k, v in values.items() if k in {"mae", "mase", "rows", "mae_delta_vs_full"}}
                        for name, values in report["ablations"].items()
                    },
                    "timing": report["timing"],
                },
                indent=2,
                default=str,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
