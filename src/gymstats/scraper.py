"""Fetch the current occupancy image, OCR it, and store changes.

The scraper is deliberately boring: one HTTP request, one OCR result, one
validated integer, one idempotent SQLite insert.  Everything that touches the
network or Tesseract can be injected for tests, and the image cache is keyed
by the SHA-256 of the response body instead of the whole image bytes.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import io
import json
import logging
import os
import re
import signal
import tempfile
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageOps

from . import db
from .config import Settings, get_settings

log = logging.getLogger("gymstats.scraper")

SOURCE_URL = "https://buchung.hsz.rwth-aachen.de/cgi/studio.cgi?size=30"
REFERER = "https://buchung.hsz.rwth-aachen.de/angebote/aktueller_zeitraum/_Auslastung.html"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:125.0) Gecko/20100101 Firefox/125.0",
    "Accept": "image/avif,image/webp,*/*",
    "Accept-Language": "en-US,en;q=0.5",
    "Accept-Encoding": "gzip, deflate, br",
    "Referer": REFERER,
    "DNT": "1",
    "Connection": "keep-alive",
    "Sec-Fetch-Dest": "image",
    "Sec-Fetch-Mode": "no-cors",
    "Sec-Fetch-Site": "same-origin",
    "Sec-GPC": "1",
}

MAX_IMAGE_BYTES = 4 * 1024 * 1024
MAX_IMAGE_PIXELS = 4_000_000
IMAGE_CACHE_LIMIT = 512
OCR_TIMEOUT_SECONDS = 20
UNCHANGED_STORE_SECONDS = 5 * 60
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Pillow refuses images above twice this limit at open time and warns above it;
# the explicit dimension check in ``_load_image`` enforces the exact limit.
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


# --------------------------------------------------------------------- cache


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _normalise_cache(cache: dict[Any, Any]) -> dict[str, int]:
    normalised: dict[str, int] = {}
    for key, value in cache.items():
        if not isinstance(key, str) or not _SHA256_RE.fullmatch(key):
            continue
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if 0 <= number <= 10_000:
            normalised[key] = number
    return normalised


def load_image_cache(path: Path) -> dict[str, int]:
    """Load the image -> OCR-result cache."""
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return {}
    except Exception:
        log.warning("could not read image cache %s", path, exc_info=True)
        return {}
    if not raw.strip():
        return {}
    try:
        data = json.loads(raw)
        if isinstance(data, dict) and isinstance(data.get("entries"), dict):
            data = data["entries"]
    except Exception:
        log.warning("could not parse image cache %s", path, exc_info=True)
        return {}
    if not isinstance(data, dict):
        return {}
    return _normalise_cache(data)


def save_image_cache(path: Path, cache: dict[str, int]) -> None:
    """Atomically persist a bounded cache.

    The temporary file is flushed and fsynced before ``os.replace`` so a
    crashed OCR process can never leave a half-written cache behind.  The
    caller's dict is trimmed in place for the same reason: the scraper is a
    long-running process and must not grow its cache without bound.
    """
    entries = _normalise_cache(cache)
    if len(entries) > IMAGE_CACHE_LIMIT:
        entries = dict(list(entries.items())[-IMAGE_CACHE_LIMIT:])
    cache.clear()
    cache.update(entries)
    payload = {"entries": entries}
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with open(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, separators=(",", ":"), sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(temp_name)
        raise


# ----------------------------------------------------------------------- OCR


def parse_ocr(text: str, *, capacity: int) -> int:
    """Turn OCR output into a validated occupancy value.

    A single number is accepted.  Digit-by-digit OCR such as ``"8 7"`` is
    joined, but multiple multi-digit numbers are rejected as ambiguous rather
    than silently concatenating them into a wrong reading.
    """
    if capacity < 0:
        raise ValueError("capacity must be non-negative")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("OCR returned no text")
    if re.search(r"[-−]", text):
        raise ValueError(f"OCR returned a negative value: {text!r}")
    tokens = re.findall(r"\d+", text)
    if not tokens:
        raise ValueError(f"OCR returned no digits: {text!r}")
    if len(tokens) == 1:
        digits = tokens[0]
    elif len(tokens) <= 3 and all(len(token) == 1 for token in tokens):
        digits = "".join(tokens)
    else:
        raise ValueError(f"ambiguous OCR output: {text!r}")
    if len(digits) > 3:
        raise ValueError(f"OCR value has too many digits: {text!r}")
    value = int(digits)
    if not 0 <= value <= capacity:
        raise ValueError(f"OCR value outside 0..{capacity}: {value}")
    return value


def _load_image(content: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(content))
        # Check the header dimensions before decoding pixels; ``load`` would
        # allocate width * height * channels bytes and could exhaust memory.
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise ValueError("image is too large")
        image.load()
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("response is not a valid image") from exc
    if image.width < 5 or image.height < 5:
        raise ValueError("image is too small")
    return ImageOps.exif_transpose(image).convert("RGB")


def _ocr_image(image: Image.Image) -> str:
    try:
        import pytesseract
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise RuntimeError("pytesseract is required for scraping") from exc
    padded = Image.new("RGB", (image.width + 20, image.height + 20), "white")
    padded.paste(image, (10, 10))
    return pytesseract.image_to_string(
        padded,
        config="--oem 3 --psm 6 outputbase digits",
        timeout=OCR_TIMEOUT_SECONDS,
    )


# --------------------------------------------------------------------- fetch


def fetch_image(*, session: Any | None = None, timeout: float = 20.0) -> bytes:
    client = session or requests
    response = client.get(
        SOURCE_URL,
        headers=HEADERS,
        timeout=timeout,
        stream=True,
        allow_redirects=False,
    )
    try:
        if 300 <= response.status_code < 400:
            raise ValueError("image response redirected")
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "")
        if content_type and not content_type.lower().startswith("image/"):
            raise ValueError(f"unexpected content type: {content_type}")
        declared = response.headers.get("Content-Length")
        if declared:
            try:
                declared_size = int(declared)
            except ValueError:
                declared_size = None
            if declared_size is not None and declared_size > MAX_IMAGE_BYTES:
                raise ValueError("image response is too large")
        chunks: list[bytes] = []
        total = 0
        for chunk in response.iter_content(chunk_size=64 * 1024):
            if not chunk:
                continue
            total += len(chunk)
            if total > MAX_IMAGE_BYTES:
                raise ValueError("image response is too large")
            chunks.append(chunk)
        content = b"".join(chunks)
        if not content:
            raise ValueError("empty image response")
        return content
    finally:
        response.close()


def fetch_count(
    settings: Settings,
    cache: dict[str, int],
    *,
    fetcher: Callable[[], bytes] | None = None,
    ocr: Callable[[Image.Image], str] | None = None,
    session: Any | None = None,
) -> tuple[int, bytes]:
    """Fetch and validate one reading, using the SHA-256 image cache."""
    content = fetcher() if fetcher is not None else fetch_image(session=session)
    content = bytes(content)
    if not content:
        raise ValueError("empty image response")
    if len(content) > MAX_IMAGE_BYTES:
        raise ValueError("image response is too large")
    digest = _sha256(content)
    cached = cache.get(digest)
    if isinstance(cached, int) and 0 <= cached <= settings.max_capacity:
        return cached, content
    if digest in cache:
        cache.pop(digest, None)
    image = _load_image(content)
    text = (ocr or _ocr_image)(image)
    value = parse_ocr(text, capacity=settings.max_capacity)
    cache.pop(digest, None)
    cache[digest] = value
    return value, content


# ------------------------------------------------------------------- scraping


def _local_naive(settings: Settings, now: datetime | None) -> datetime:
    value = now or datetime.now(settings.tz)
    if value.tzinfo is not None:
        value = value.astimezone(settings.tz).replace(tzinfo=None)
    return value.replace(microsecond=0)


def scrape_once(
    settings: Settings,
    *,
    cache: dict[str, int] | None = None,
    now: datetime | None = None,
    fetcher: Callable[[], bytes] | None = None,
    ocr: Callable[[Image.Image], str] | None = None,
) -> int | None:
    db.init_db(settings.db_path)
    cache = cache if cache is not None else load_image_cache(settings.images_cache_path)
    moment = _local_naive(settings, now)
    try:
        value, content = fetch_count(settings, cache, fetcher=fetcher, ocr=ocr)
    except Exception as exc:
        log.exception("scrape failed")
        try:
            # Only the class name is persisted: exception text can contain OCR
            # output, response headers or URLs and the database is readable by
            # the web app.  Full details stay in the log above.
            db.set_meta(settings.db_path, "last_scrape_error", type(exc).__name__)
            db.set_meta(
                settings.db_path,
                "last_scrape_attempted",
                moment.isoformat(timespec="seconds"),
            )
        except Exception:
            log.exception("could not record scrape failure")
        return None

    try:
        save_image_cache(settings.images_cache_path, cache)
    except Exception:
        log.exception("could not persist image cache")

    latest_time, latest_value = db.latest_observation(settings.db_path)
    observed_at = moment
    if latest_time is not None and moment < latest_time:
        log.warning("clock moved backwards relative to latest observation %s", latest_time)
        observed_at = latest_time

    changed = latest_value is None or latest_value != value
    # Constant occupancy still needs a point every few minutes, otherwise the
    # chart has a gap even though the scraper is healthy.
    unchanged_due = (
        not changed
        and latest_time is not None
        and (observed_at - latest_time).total_seconds() >= UNCHANGED_STORE_SECONDS
    )
    should_store = changed or unchanged_due
    insert_at = observed_at
    if should_store and latest_time is not None and insert_at <= latest_time:
        insert_at = latest_time + timedelta(seconds=1)
    adjusted = insert_at != moment

    inserted = False
    if should_store:
        inserted = db.insert_observation(settings.db_path, insert_at, value)
        if inserted:
            log.info("%s people=%d", insert_at.strftime("%Y-%m-%d %H:%M:%S"), value)
        else:
            log.warning("duplicate timestamp %s, reading was not stored", insert_at)
    else:
        log.debug("%s people=%d (unchanged)", observed_at.strftime("%Y-%m-%d %H:%M:%S"), value)

    db.set_meta(settings.db_path, "last_scraped", moment.isoformat(timespec="seconds"))
    db.set_meta(settings.db_path, "last_value", str(value))
    db.set_meta(settings.db_path, "last_image_sha256", _sha256(content))
    db.set_meta(settings.db_path, "last_scrape_error", "")
    if adjusted:
        db.set_meta(
            settings.db_path,
            "last_scrape_clock_adjustment",
            insert_at.isoformat(timespec="seconds"),
        )
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RWTH GYM occupancy scraper")
    parser.add_argument("--once", action="store_true", help="fetch one reading and exit")
    parser.add_argument("--interval", type=int, default=60, help="seconds between readings (default 60)")
    parser.add_argument("--db", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()
    if args.db:
        settings = dataclasses.replace(settings, db_path=args.db)
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if args.once:
        try:
            return 0 if scrape_once(settings) is not None else 1
        except Exception:
            log.exception("scrape failed")
            return 1

    interval = max(1.0, float(args.interval))
    stopped = threading.Event()

    def stop(signum, frame):  # noqa: ANN001
        stopped.set()
        log.info("stopping scraper (signal %s)", signum)

    try:
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
    except ValueError:  # pragma: no cover - e.g. called from a worker thread
        pass
    cache = load_image_cache(settings.images_cache_path)
    while not stopped.is_set():
        started = time.monotonic()
        try:
            scrape_once(settings, cache=cache)
        except Exception:
            # A locked database or a tesseract crash must not take the whole
            # daemon down; retry on the next aligned minute.
            log.exception("scrape iteration failed")
        elapsed = time.monotonic() - started
        if interval == 60.0:
            # Align to the wall-clock minute.  The event wait makes SIGTERM
            # effective immediately instead of after a sleeping 60 seconds.
            sleep_for = max(1.0, 60.0 - (time.time() % 60.0))
        else:
            sleep_for = max(1.0, interval - elapsed)
        stopped.wait(sleep_for)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
