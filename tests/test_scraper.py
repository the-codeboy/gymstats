from __future__ import annotations

import hashlib
import io
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from PIL import Image

from gymstats import db, scraper
from gymstats.config import Settings, get_settings


def make_settings(tmp_path: Path) -> Settings:
    settings = Settings(
        home=tmp_path,
        db_path=tmp_path / "test.db",
        var_dir=tmp_path / "var",
        weather_enabled=False,
        max_capacity=200,
    )
    settings.ensure_dirs()
    db.init_db(settings.db_path)
    return settings


def image_bytes(seed: int = 0) -> bytes:
    image = Image.new("RGB", (60, 24), (seed % 256, (seed * 7) % 256, 200))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_parse_ocr_validation() -> None:
    assert scraper.parse_ocr("42", capacity=200) == 42
    assert scraper.parse_ocr(" 042 \n", capacity=200) == 42
    assert scraper.parse_ocr("8 7", capacity=200) == 87
    assert scraper.parse_ocr("0", capacity=200) == 0
    assert scraper.parse_ocr("200", capacity=200) == 200
    with pytest.raises(ValueError):
        scraper.parse_ocr("", capacity=200)
    with pytest.raises(ValueError):
        scraper.parse_ocr("abc", capacity=200)
    with pytest.raises(ValueError):
        scraper.parse_ocr("-12", capacity=200)
    with pytest.raises(ValueError):
        scraper.parse_ocr("201", capacity=200)
    with pytest.raises(ValueError):
        scraper.parse_ocr("12 34", capacity=200)
    with pytest.raises(ValueError):
        scraper.parse_ocr("1234", capacity=200)


def test_image_cache_roundtrip_is_sha256_and_atomic(tmp_path: Path) -> None:
    path = tmp_path / "images.json"
    digest = hashlib.sha256(b"image-bytes").hexdigest()
    scraper.save_image_cache(path, {digest: 42})
    raw = json.loads(path.read_text())
    assert raw["entries"] == {digest: 42}
    assert scraper.load_image_cache(path) == {digest: 42}
    assert not list(tmp_path.glob("*.tmp"))


def test_image_cache_ignores_corrupt_file(tmp_path: Path) -> None:
    path = tmp_path / "images.json"
    path.write_text("{definitely not json", encoding="utf-8")
    assert scraper.load_image_cache(path) == {}


def test_fetch_count_uses_cached_sha256_and_runs_ocr_once(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    content = image_bytes(1)
    cache: dict[str, int] = {}
    ocr_calls: list[tuple[int, int]] = []

    def ocr(image: Image.Image) -> str:
        ocr_calls.append(image.size)
        return "87"

    value, returned = scraper.fetch_count(
        settings, cache, fetcher=lambda: content, ocr=ocr
    )
    assert value == 87
    assert returned == content
    assert cache == {hashlib.sha256(content).hexdigest(): 87}
    assert len(ocr_calls) == 1

    def exploding_ocr(image: Image.Image) -> str:
        raise AssertionError("OCR should not run for a cached image")

    assert scraper.fetch_count(
        settings, cache, fetcher=lambda: content, ocr=exploding_ocr
    )[0] == 87


def test_fetch_count_rejects_invalid_image_and_ocr(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    cache: dict[str, int] = {}
    with pytest.raises(ValueError):
        scraper.fetch_count(settings, cache, fetcher=lambda: b"not an image", ocr=lambda _: "1")
    assert cache == {}

    with pytest.raises(ValueError):
        scraper.fetch_count(
            settings, cache, fetcher=lambda: image_bytes(2), ocr=lambda _: "not digits"
        )
    assert cache == {}


def test_scrape_once_deduplicates_and_handles_clock(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    cache: dict[str, int] = {}
    first = datetime(2026, 1, 1, 12, 0, 0)

    assert scraper.scrape_once(
        settings, cache=cache, now=first, fetcher=lambda: image_bytes(1), ocr=lambda _: "10"
    ) == 10
    rows = db.fetch_observations(
        settings.db_path, datetime(2026, 1, 1), datetime(2026, 1, 2)
    )
    assert rows == [(first, 10)]
    assert len(db.get_meta(settings.db_path, "last_image_sha256") or "") == 64

    # Same value is not inserted again.
    scraper.scrape_once(
        settings,
        cache=cache,
        now=first + timedelta(minutes=1),
        fetcher=lambda: image_bytes(2),
        ocr=lambda _: "10",
    )
    rows = db.fetch_observations(
        settings.db_path, datetime(2026, 1, 1), datetime(2026, 1, 2)
    )
    assert len(rows) == 1

    # A changed value is inserted.
    scraper.scrape_once(
        settings,
        cache=cache,
        now=first + timedelta(minutes=2),
        fetcher=lambda: image_bytes(3),
        ocr=lambda _: "25",
    )
    rows = db.fetch_observations(
        settings.db_path, datetime(2026, 1, 1), datetime(2026, 1, 2)
    )
    assert [value for _, value in rows] == [10, 25]

    # A clock that jumps backwards is clamped so timestamps stay ordered.
    scraper.scrape_once(
        settings,
        cache=cache,
        now=first + timedelta(minutes=1),
        fetcher=lambda: image_bytes(4),
        ocr=lambda _: "30",
    )
    rows = db.fetch_observations(
        settings.db_path, datetime(2026, 1, 1), datetime(2026, 1, 2)
    )
    assert [value for _, value in rows] == [10, 25, 30]
    assert rows[-1][0] == first + timedelta(minutes=2, seconds=1)


def test_scrape_once_stores_unchanged_reading_every_five_minutes(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    cache: dict[str, int] = {}
    start = datetime(2026, 1, 1, 12, 0, 0)

    def scrape(minutes: int, value: str) -> None:
        scraper.scrape_once(
            settings,
            cache=cache,
            now=start + timedelta(minutes=minutes),
            fetcher=lambda: image_bytes(minutes + 10),
            ocr=lambda _: value,
        )

    scrape(0, "10")
    # One row per minute is not needed while the value stays the same.
    scrape(1, "10")
    scrape(4, "10")
    assert len(db.fetch_observations(settings.db_path, start, start + timedelta(days=1))) == 1

    scrape(5, "10")
    scrape(6, "10")
    scrape(10, "10")
    rows = db.fetch_observations(settings.db_path, start, start + timedelta(days=1))
    assert [(moment, value) for moment, value in rows] == [
        (start, 10),
        (start + timedelta(minutes=5), 10),
        (start + timedelta(minutes=10), 10),
    ]


def test_scrape_once_records_failures(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)

    def failing_fetcher() -> bytes:
        raise RuntimeError("network down")

    assert scraper.scrape_once(settings, fetcher=failing_fetcher, now=datetime(2026, 1, 1, 12)) is None
    assert "network down" in (db.get_meta(settings.db_path, "last_scrape_error") or "")
    assert db.fetch_observations(
        settings.db_path, datetime(2026, 1, 1), datetime(2026, 1, 2)
    ) == []


def test_image_cache_is_bounded(tmp_path: Path) -> None:
    path = tmp_path / "images.json"
    entries = {hashlib.sha256(str(index).encode()).hexdigest(): index for index in range(700)}
    scraper.save_image_cache(path, entries)
    loaded = scraper.load_image_cache(path)
    assert len(loaded) == scraper.IMAGE_CACHE_LIMIT
    # The newest entries survive trimming.
    assert loaded[hashlib.sha256(b"699").hexdigest()] == 699


def test_cli_once_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GYMSTATS_DB", str(tmp_path / "cli.db"))
    monkeypatch.setenv("GYMSTATS_VAR", str(tmp_path / "var"))
    monkeypatch.setenv("GYMSTATS_HOME", str(tmp_path))
    get_settings.cache_clear()
    try:
        monkeypatch.setattr(scraper, "scrape_once", lambda settings: 42)
        assert scraper.main(["--once"]) == 0
        monkeypatch.setattr(scraper, "scrape_once", lambda settings: None)
        assert scraper.main(["--once"]) == 1
    finally:
        get_settings.cache_clear()
