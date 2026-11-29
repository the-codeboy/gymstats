"""Read paths must fail closed instead of creating a database."""

from __future__ import annotations

import sqlite3

import pytest

from gymstats import db


def test_read_only_connection_to_missing_database_raises_and_creates_nothing(tmp_path):
    path = tmp_path / "missing.db"
    with pytest.raises(sqlite3.OperationalError), db.connect(path):
        pass
    assert not path.exists()


def test_read_helpers_do_not_create_missing_database(tmp_path):
    path = tmp_path / "missing.db"
    with pytest.raises(sqlite3.OperationalError):
        db.watermark(path)
    assert not path.exists()
