"""Feature construction: lag masking, nowcast safety and lead-honest weather."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from gymstats import data as gym_data
from gymstats.features import (
    FEATURE_COLUMNS,
    FULL_ORIGIN_RULES,
    ORIGIN_FEATURES,
    WEATHER_FEATURES,
    build_context,
    build_prediction_frame,
    build_training_frame,
    mask_lags,
    origin_features,
    select_active_features,
)

from .conftest import seed_observations


@pytest.fixture()
def gym_context(settings):
    first, end = seed_observations(settings, days=140)
    gym = gym_data.load_series(
        settings, start=datetime.combine(first - timedelta(days=63), datetime.min.time())
    )
    context = build_context(
        settings,
        gym,
        end - timedelta(days=70),
        end,
        now=datetime.combine(end, datetime.min.time()).replace(hour=23),
        weather_mode="lead",
    )
    return settings, gym, context, end


def test_mask_lags_masks_only_sources_after_origin():
    index = pd.DatetimeIndex(
        [
            datetime(2026, 1, 10, 10, 0),
            datetime(2026, 1, 10, 10, 30),  # exactly the origin for lag 1d
            datetime(2026, 1, 10, 11, 0),  # after the origin for lag 1d
        ]
    )
    frame = pd.DataFrame(index=index)
    for lag in (1, 2, 7):
        frame[f"lag{lag}d"] = [1.0, 2.0, 3.0]
        frame[f"lag{lag}d_smooth"] = [4.0, 5.0, 6.0]
    frame["baseline"] = 10.0
    # Origin is the previous day: target 10:00/10:30 have lag-1d sources at or
    # before it; target 11:00 has a source one hour after it.
    masked = mask_lags(frame, datetime(2026, 1, 9, 10, 30))
    assert np.isfinite(masked.iloc[0]["lag1d"])
    assert np.isfinite(masked.iloc[1]["lag1d"])  # source == origin is known
    assert np.isnan(masked.iloc[2]["lag1d"])  # source is after origin
    assert np.isnan(masked.iloc[2]["lag1d_smooth"])
    assert np.isfinite(masked.iloc[2]["lag7d"])  # previous week is always past


def test_lag_aggregates_are_recomputed_after_masking():
    frame = pd.DataFrame(index=[datetime(2026, 1, 10, 12)])
    for lag in (7, 14, 21, 28):
        frame[f"lag{lag}d"] = float(lag)
        frame[f"lag{lag}d_smooth"] = float(lag)
    frame["baseline"] = 10.0
    masked = mask_lags(frame, datetime(2026, 1, 10, 12))
    assert masked.iloc[0]["last4w_med"] == pytest.approx(17.5)
    assert masked.iloc[0]["lag7d_delta"] == pytest.approx(7.0 - 10.0)


def test_prediction_frame_never_reads_after_origin(gym_context):
    _, _, context, end = gym_context
    target = end
    origin = datetime.combine(target, datetime.min.time()) + timedelta(hours=12)
    frame = build_prediction_frame(context, target, origin)
    assert not frame.empty
    raw = context.s10_raw
    for lag in (1, 2, 3, 7, 14, 21, 28):
        source = frame.index - timedelta(days=lag)
        after = source > origin
        assert frame.loc[after, f"lag{lag}d"].isna().all()
        before = ~after
        expected = raw.reindex(source[before])
        actual = frame.loc[before, f"lag{lag}d"]
        np.testing.assert_allclose(
            actual.to_numpy(dtype=float),
            expected.to_numpy(dtype=float),
            equal_nan=True,
        )


def test_origin_features_ignore_future_observations(gym_context):
    _, _, context, end = gym_context
    target = end
    origin = datetime.combine(target, datetime.min.time()) + timedelta(hours=12)
    baseline = origin_features(context, target, origin)
    # Put an absurd spike after the origin.  Nowcast features must not move.
    original = context.s10_raw.copy()
    future = context.s10_raw.index > origin
    mutated = original.copy()
    mutated.loc[future] = 9999.0
    context.s10_raw = mutated
    try:
        after = origin_features(context, target, origin)
    finally:
        context.s10_raw = original
    for key in ("last", "mean15", "mean30", "mean60", "mean120", "day_max_so_far", "day_ratio"):
        np.testing.assert_allclose(after[key], baseline[key], equal_nan=True)
    assert baseline["day_max_so_far"] < 9999.0


def test_training_frame_uses_lead_weather_not_observed(gym_context):
    settings, _, context, end = gym_context
    context.settings = replace(settings, weather_enabled=True)
    # The full context has no weather; inject synthetic lead frames where the
    # temperature encodes the lead.  Observed weather would be a leak.
    context.lead_weather = {}
    for lead in range(1, 8):
        frame = pd.DataFrame(index=context.full.index)
        for column in WEATHER_FEATURES:
            frame[column] = 0.0
        frame["temperature_2m"] = float(lead)
        frame["day_temp_max"] = float(lead + 100)
        frame["weather_missing"] = 0.0
        frame["weather_daily_missing"] = 0.0
        context.lead_weather[lead] = frame
    context.weather_mode = "lead"
    days = [end - timedelta(days=2)]
    frame = build_training_frame(context, days, rules=FULL_ORIGIN_RULES)
    assert not frame.empty
    expected_lead = np.clip(np.ceil(frame["horizon_min"].to_numpy() / 1440.0).astype(int), 1, 7)
    np.testing.assert_array_equal(frame["weather_lead_days"].to_numpy(dtype=int), expected_lead)
    np.testing.assert_allclose(frame["temperature_2m"].to_numpy(), expected_lead.astype(float))
    assert (frame["day_temp_max"].to_numpy() == expected_lead + 100).all()


def test_training_frame_horizons_are_multi_day(gym_context):
    _, _, context, end = gym_context
    days = [end - timedelta(days=3)]
    frame = build_training_frame(context, days, quick=True)
    assert frame["horizon_min"].max() > 360
    assert set(frame["lead_days"].unique()) >= {0.0, 1.0}
    assert frame["origin"].nunique() >= 3


def test_profile_days_limits_expensive_profiles(settings):
    first, end = seed_observations(settings, days=40)
    gym = gym_data.load_series(settings, start=datetime.combine(first, datetime.min.time()))
    context = build_context(
        settings,
        gym,
        end - timedelta(days=5),
        end,
        now=datetime.combine(end, datetime.min.time()).replace(hour=23),
        profile_days={end - timedelta(days=1)},
    )
    assert set(context.profiles) == {end - timedelta(days=1)}


def test_select_active_features_drops_constant_and_nan():
    frame = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0],
            "constant": [1.0, 1.0, 1.0],
            "nan": [np.nan, np.nan, np.nan],
            "short": [1.0, np.nan, np.nan],
        }
    )
    active = select_active_features(frame, ["a", "constant", "nan", "short"], min_non_null=2)
    assert active == ("a",)


def test_compact_prediction_context_matches_full_context(settings):
    first, end = seed_observations(settings, days=100)
    gym = gym_data.load_series(
        settings, start=datetime.combine(first - timedelta(days=63), datetime.min.time())
    )
    now = datetime.combine(end, datetime.min.time()).replace(hour=23)
    full = build_context(
        settings, gym, end - timedelta(days=20), end, now=now, weather_mode="lead"
    )
    compact = build_context(
        settings,
        gym,
        end,
        end,
        now=now,
        weather_mode="lead",
        profile_days={end, end - timedelta(days=1)},
    )
    origin = datetime.combine(end, datetime.min.time()) + timedelta(hours=12)
    full_frame = build_prediction_frame(full, end, origin)
    compact_frame = build_prediction_frame(compact, end, origin)
    for column in (
        "baseline",
        "baseline_q10",
        "baseline_q90",
        "lag1d",
        "lag3d",
        "lag7d",
        "last4w_med",
        "last",
        "mean30",
        "origin_day_ratio",
    ):
        np.testing.assert_allclose(
            full_frame[column].to_numpy(dtype=float),
            compact_frame[column].to_numpy(dtype=float),
            equal_nan=True,
        )


def test_feature_matrix_covers_all_declared_features(gym_context):
    _, _, context, end = gym_context
    frame = build_prediction_frame(
        context, end, datetime.combine(end, datetime.min.time()) + timedelta(hours=6)
    )
    assert set(FEATURE_COLUMNS) <= set(frame.columns)
    assert set(ORIGIN_FEATURES) <= set(frame.columns)
