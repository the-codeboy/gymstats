"""Retrainer smoke test using a temporary database and no network."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from gymstats import db

from .conftest import seed_observations


@pytest.mark.slow
def test_retrain_once_spawns_bounded_worker(settings, tmp_path):
    seed_observations(settings, days=90)
    env = os.environ.copy()
    env.update(
        {
            "GYMSTATS_HOME": str(settings.home),
            "GYMSTATS_DB": str(settings.db_path),
            "GYMSTATS_VAR": str(settings.var_dir),
            "GYMSTATS_WEATHER": "0",
            "GYMSTATS_TRAIN_THREADS": "2",
        }
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "gymstats.forecast.retrain",
            "--once",
            "--quick",
            "--days",
            "80",
            "--nice",
            "0",
            "--threads",
            "2",
            "--cpu-seconds",
            "600",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    assert (settings.model_dir / "current.joblib").exists()
    assert (settings.model_dir / "metrics.json").exists()
    assert list((settings.model_dir / "versions").glob("*.joblib"))
    assert db.watermark(settings.db_path, include_count=True)["rows"] > 0
