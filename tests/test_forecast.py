"""Forecast model artifact, calibration, service and training smoke tests."""

from __future__ import annotations

import json
from datetime import datetime, time, timedelta

import numpy as np
import pandas as pd

from gymstats import calendar as rwth_calendar
from gymstats import data as gym_data
from gymstats.features import FEATURE_COLUMNS, select_active_features
from gymstats.forecast.baseline import baseline_predictions
from gymstats.forecast.model import (
    ModelBundle,
    baseline_offset,
    calibrate_intervals,
    conformal_offsets,
    evaluate_predictions,
    make_bundle,
    residual_target_frame,
    train_quantile_models,
)
from gymstats.forecast.service import ForecastService
from gymstats.forecast.train import train_model

from .conftest import seed_observations


def _synthetic_frame(n: int = 420, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2026-01-01", periods=n, freq="10min")
    data = {column: rng.normal(size=n) for column in FEATURE_COLUMNS}
    frame = pd.DataFrame(data, index=index)
    frame["tod_sin1"] = np.sin(np.arange(n) / 24)
    frame["baseline"] = rng.uniform(0, 120, n)
    frame["y"] = np.clip(frame["baseline"] + rng.normal(0, 12, n), 0, 200)
    frame["weight"] = 1.0
    frame["horizon_min"] = rng.uniform(0, 400, n)
    frame["is_weekend"] = (np.arange(n) // 144) % 7 >= 5
    frame["in_lecture"] = 1.0
    frame["is_raining"] = 0.0
    frame["lag7d"] = frame["baseline"] + rng.normal(0, 10, n)
    return frame


def test_quantile_models_predict_in_order_and_calibrate():
    frame = _synthetic_frame()
    active = select_active_features(frame, min_non_null=20)
    models = train_quantile_models(frame, columns=active, quick=True, threads=2)
    bundle = make_bundle(
        models,
        {},
        data_watermark={},
        trained_through="2026-01-01",
        feature_names=active,
    )
    raw = bundle.predict(frame, calibrated=False)
    assert (raw["q10"] <= raw["q50"] + 1e-9).all()
    assert (raw["q50"] <= raw["q90"] + 1e-9).all()
    calibration = calibrate_intervals(bundle, frame)
    assert calibration["method"] == "cqr"
    assert "all" in calibration["buckets"]
    calibrated = bundle.predict(frame)
    coverage = float(
        np.mean(
            (frame["y"].to_numpy() >= calibrated["q10"].to_numpy())
            & (frame["y"].to_numpy() <= calibrated["q90"].to_numpy())
        )
    )
    assert coverage >= 0.70
    assert (calibrated["q10"] <= calibrated["q50"] + 1e-9).all()
    metrics = evaluate_predictions(frame, calibrated)
    assert metrics.rows > 0
    assert {"0-60", "60-180", "180-360", "360+"} & set(metrics.by_horizon)
    assert set(metrics.by_weekday) <= {"weekday", "weekend"}


def test_conformal_offsets_use_finite_sample_rank():
    frame = _synthetic_frame(200)
    predictions = pd.DataFrame(
        {
            "q10": frame["y"] - 3.0,
            "q50": frame["y"],
            "q90": frame["y"] + 3.0,
        },
        index=frame.index,
    )
    calibration = conformal_offsets(frame, predictions)
    assert calibration["method"] == "cqr"
    assert calibration["buckets"]["all"]["rows"] == 200
    assert np.isfinite(calibration["buckets"]["all"]["offset"])


def test_residual_target_is_mechanically_sound():
    frame = _synthetic_frame(120)
    offset = baseline_offset(frame)
    assert offset.shape == (len(frame),)
    np.testing.assert_allclose(offset, frame["baseline"].to_numpy())
    residual = residual_target_frame(frame)
    np.testing.assert_allclose(
        residual["y"].to_numpy(), frame["y"].to_numpy() - frame["baseline"].to_numpy()
    )
    np.testing.assert_allclose(residual["baseline"].to_numpy(), frame["baseline"].to_numpy())


def test_artifact_roundtrip_preserves_feature_names_and_calibration(tmp_path):
    frame = _synthetic_frame(300)
    active = select_active_features(frame, min_non_null=20)
    models = train_quantile_models(frame, columns=active, quick=True)
    bundle = make_bundle(
        models,
        {"note": "test"},
        data_watermark={"rows": 1},
        trained_through="2026-01-02",
        feature_names=active,
    )
    calibrate_intervals(bundle, frame)
    path = tmp_path / "model.joblib"
    metadata = tmp_path / "model.json"
    bundle.save(path, metadata)
    loaded = ModelBundle.load(path)
    assert loaded.feature_names == active
    assert loaded.calibration["method"] == "cqr"
    np.testing.assert_allclose(
        loaded.predict(frame).to_numpy(), bundle.predict(frame).to_numpy()
    )
    metadata_payload = json.loads(metadata.read_text())
    assert metadata_payload["version"] == bundle.version
    assert metadata_payload["feature_names"] == list(active)


def test_torch_candidate_is_optional_and_fails_soft(tmp_path):
    frame = _synthetic_frame(260)
    active = select_active_features(frame, min_non_null=20)
    models = train_quantile_models(frame, columns=active, quick=True)
    bundle = make_bundle(
        models, {}, data_watermark={}, trained_through=None, feature_names=active
    )
    baseline = bundle.predict(frame, calibrated=False)
    bundle.torch_model = {"format": "unknown", "feature_names": list(active)}
    bundle.torch_ensemble_weight = 0.5
    after = bundle.predict(frame, calibrated=False)
    pd.testing.assert_frame_equal(baseline, after)


def test_train_model_and_service_use_artifact(settings):
    seed_observations(settings, days=120)
    bundle, metrics = train_model(
        days=100,
        quick=True,
        settings=settings,
        use_torch=False,
        threads=2,
    )
    assert metrics["holdout"]["rows"] > 0
    assert metrics["calibration"]["method"] == "cqr"
    assert metrics["splits"]["train_days"] > 20
    assert bundle.feature_names
    assert bundle.target_mode == "residual"
    assert metrics["feature_count"] == len(bundle.feature_names)
    assert (settings.model_dir / "current.joblib").exists()
    assert (settings.model_dir / "metrics.json").exists()
    versioned = list((settings.model_dir / "versions").glob("*.joblib"))
    assert versioned

    loaded = ModelBundle.load(settings.model_dir / "current.joblib")
    assert loaded.version == bundle.version

    service = ForecastService(settings)
    today = datetime.now(settings.tz).date()
    now = datetime.combine(today, time(12, 0))
    payload = service.predict_day(today + timedelta(days=1), now=now)
    assert payload is not None
    assert payload["kind"] == "model"
    assert payload["model_version"] == bundle.version
    assert len(payload["points"]) > 50
    for _epoch, p10, p50, p90 in payload["points"]:
        assert 0 <= p10 <= p50 <= p90 <= settings.max_capacity
    assert service.model_version == bundle.version


def test_service_falls_back_to_baseline_without_artifact(settings):
    seed_observations(settings, days=100)
    service = ForecastService(settings, model_path=settings.model_dir / "missing.joblib")
    today = datetime.now(settings.tz).date()
    now = datetime.combine(today, time(12, 0))
    payload = service.predict_day(today + timedelta(days=2), now=now)
    assert payload is not None
    assert payload["kind"] == "baseline"
    assert payload["model_version"] == "baseline"
    assert len(payload["points"]) > 50
    assert service.model_version == "baseline"
    assert service.predict_day(today - timedelta(days=1), now=now) is None
    assert service.predict_day(today + timedelta(days=settings.forecast_days_ahead + 1), now=now) is None


def test_service_zeroes_before_opening_and_on_closures(settings, monkeypatch):
    seed_observations(settings, days=90)
    target = datetime.now(settings.tz).date() + timedelta(days=1)
    now = datetime.combine(target - timedelta(days=1), time(12, 0))
    service = ForecastService(settings, model_path=settings.model_dir / "missing.joblib")
    payload = service.predict_day(target, now=now)
    assert payload is not None
    open_hour, _ = rwth_calendar.opening_hours_for(target)
    for epoch, p10, p50, p90 in payload["points"]:
        hour = datetime.fromtimestamp(epoch / 1000, settings.tz).hour
        if hour < open_hour:
            assert (p10, p50, p90) == (0.0, 0.0, 0.0)

    monkeypatch.setattr(rwth_calendar, "GYM_CLOSURES", frozenset({target}))
    closed = service.predict_day(target, now=now)
    assert closed is not None
    assert all(p10 == p50 == p90 == 0.0 for _epoch, p10, p50, p90 in closed["points"])


def test_baseline_predictions_are_ordered(settings):
    seed_observations(settings, days=90)
    gym = gym_data.load_series(settings)
    target = datetime.now(settings.tz).date() + timedelta(days=1)
    frame = baseline_predictions(settings, gym, target, datetime.combine(target, time(8)))
    assert (frame["q10"] <= frame["q50"] + 1e-9).all()
    assert (frame["q50"] <= frame["q90"] + 1e-9).all()
    assert frame["q50"].between(0, settings.max_capacity).all()
