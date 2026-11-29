"""Atomic, private model artifact writes."""

from __future__ import annotations

import json
import os
import stat

import pytest

from gymstats.forecast import model, train
from gymstats.forecast.model import ModelBundle, _atomic_write_json


def _bundle() -> ModelBundle:
    return ModelBundle(
        models={},
        metrics={"note": "test"},
        version="v1",
        trained_at="2026-01-01T12:00:00+01:00",
        data_watermark={"rows": 0},
    )


def _mode(path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_restrict_dir_limits_existing_model_directory(tmp_path):
    models = tmp_path / "models"
    models.mkdir(mode=0o755)
    os.chmod(models, 0o755)
    model._restrict_dir(models)
    assert _mode(models) == 0o700


def test_save_is_private_atomic_and_preserves_target_mode(tmp_path):
    models = tmp_path / "models"
    path = models / "current.joblib"
    metadata = models / "current.json"

    _bundle().save(path, metadata)

    assert path.exists() and metadata.exists()
    assert _mode(models) == 0o700
    assert _mode(path) == 0o600
    assert _mode(metadata) == 0o600
    assert not list(models.glob(".*.tmp"))
    assert json.loads(metadata.read_text())["version"] == "v1"

    os.chmod(path, 0o640)
    _bundle().save(path)
    assert _mode(path) == 0o640


def test_save_cleans_temp_file_on_failure(tmp_path, monkeypatch):
    path = tmp_path / "models" / "current.joblib"

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(model.joblib, "dump", boom)
    with pytest.raises(OSError, match="disk full"):
        _bundle().save(path)
    assert not path.exists()
    assert not list(path.parent.glob(".*.tmp"))


def test_atomic_json_write_cleans_temp_file_on_failure(tmp_path, monkeypatch):
    path = tmp_path / "model.json"

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(model.os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        _atomic_write_json(path, {"value": 1})
    assert not path.exists()
    assert not list(tmp_path.glob(".*.tmp"))


def test_train_atomic_writers_are_private_and_leave_no_temp_files(tmp_path):
    source = tmp_path / "current.joblib"
    source.write_bytes(b"model-bytes")
    target = tmp_path / "models" / "versions" / "v1.joblib"

    train._copy_atomic(source, target)
    train._atomic_write(tmp_path / "models" / "metrics.json", '{"ok": true}')

    assert target.read_bytes() == b"model-bytes"
    assert _mode(target.parent) == 0o700
    assert json.loads((tmp_path / "models" / "metrics.json").read_text()) == {"ok": True}
    assert not list((tmp_path / "models").rglob(".*.tmp"))
