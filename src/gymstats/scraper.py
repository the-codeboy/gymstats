"""Fetch the current occupancy image, OCR it, and store changes."""

from __future__ import annotations

import argparse
import io
import logging
import pickle
import re
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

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


def load_image_cache(path: Path) -> dict[bytes, int]:
    try:
        with path.open("rb") as handle:
            data = pickle.load(handle)
        if isinstance(data, dict):
            return {k: int(v) for k, v in data.items() if isinstance(k, bytes) and str(v).isdigit()}
    except FileNotFoundError:
        pass
    except Exception:
        log.warning("could not read image cache %s", path, exc_info=True)
    return {}


def save_image_cache(path: Path, cache: dict[bytes, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        pickle.dump(cache, handle)
    tmp.replace(path)


def parse_ocr(text: str, *, capacity: int) -> int:
    digits = re.sub(r"\D", "", text)
    if not digits:
        raise ValueError(f"OCR returned no digits: {text!r}")
    value = int(digits[:3])
    if not 0 <= value <= capacity:
        raise ValueError(f"OCR value outside 0..{capacity}: {value}")
    return value


def fetch_count(settings: Settings, cache: dict[bytes, int]) -> tuple[int, bytes]:
    response = requests.get(SOURCE_URL, headers=HEADERS, timeout=20)
    response.raise_for_status()
    content = response.content
    if content in cache:
        return cache[content], content
    try:
        import pytesseract
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("pytesseract is required for scraping") from exc
    try:
        image = Image.open(io.BytesIO(content))
    except Exception as exc:
        raise ValueError("response is not an image") from exc
    image = ImageOps.exif_transpose(image).convert("RGB")
    padded = Image.new("RGB", (image.width + 20, image.height + 20), "white")
    padded.paste(image, (10, 10))
    text = pytesseract.image_to_string(padded, config="--oem 3 --psm 6 outputbase digits")
    value = parse_ocr(text, capacity=settings.max_capacity)
    cache[content] = value
    return value, content


def scrape_once(settings: Settings, *, cache: dict[bytes, int] | None = None) -> int | None:
    db.init_db(settings.db_path)
    cache = cache if cache is not None else load_image_cache(settings.images_cache_path)
    try:
        value, content = fetch_count(settings, cache)
    except Exception:
        log.exception("scrape failed")
        return None
    save_image_cache(settings.images_cache_path, cache)
    now = datetime.now(settings.tz).replace(tzinfo=None)
    latest_time, latest_value = db.latest_observation(settings.db_path)
    changed = latest_value is None or latest_value != value
    if changed:
        db.insert_observation(settings.db_path, now, value)
        log.info("%s people=%d", now.strftime("%Y-%m-%d %H:%M:%S"), value)
    else:
        log.debug("%s people=%d (unchanged)", now.strftime("%Y-%m-%d %H:%M:%S"), value)
    db.set_meta(settings.db_path, "last_scraped", now.isoformat(timespec="seconds"))
    db.set_meta(settings.db_path, "last_value", str(value))
    import hashlib

    db.set_meta(settings.db_path, "last_image_sha256", hashlib.sha256(content).hexdigest())
    if latest_time is not None and now < latest_time:
        log.warning("clock moved backwards relative to latest observation %s", latest_time)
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
        settings = Settings(**{**settings.__dict__, "db_path": args.db})
    logging.basicConfig(level=getattr(logging, settings.log_level, logging.INFO), format="%(asctime)s %(levelname)s %(message)s")
    if args.once:
        return 0 if scrape_once(settings) is not None else 1

    stopped = False

    def stop(signum, frame):  # noqa: ANN001
        nonlocal stopped
        stopped = True
        log.info("stopping scraper")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    cache = load_image_cache(settings.images_cache_path)
    while not stopped:
        started = time.monotonic()
        scrape_once(settings, cache=cache)
        elapsed = time.monotonic() - started
        if stopped:
            break
        # Align the loop to the wall clock minute when the interval is a minute.
        sleep_for = max(1.0, args.interval - elapsed)
        if args.interval == 60:
            sleep_for = min(60.0, max(1.0, 60.0 - (time.time() % 60)))
        time.sleep(sleep_for)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
