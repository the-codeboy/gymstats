#!/usr/bin/env python3
"""Benchmark the Gymstats HTTP surface.

Examples::

    uv run python scripts/benchmark.py                 # in-process, full DB
    uv run python scripts/benchmark.py --json
    uv run python scripts/benchmark.py --url http://127.0.0.1:8094

The in-process mode uses Flask's test client, so it measures the application
(cache lookup, SQLite, rendering, compression) without a network hop.  A
temporary var directory with a symlink to the real model artifact is used, so
the benchmark never overwrites the production forecast cache.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import requests

from gymstats.config import Settings
from gymstats.web.app import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]


def _settings(db: Path, var: Path) -> Settings:
    return Settings(
        home=REPO_ROOT,
        db_path=db,
        var_dir=var,
        scheduler_enabled=False,
        weather_enabled=True,
    )


def _temp_var(source: Path) -> Path:
    target = Path(tempfile.mkdtemp(prefix="gymstats-bench-", dir="/tmp/opencode"))
    models = source / "models"
    if models.exists():
        os.symlink(models, target / "models", target_is_directory=True)
    return target


def _stats(samples: list[float], sizes: list[int] | None = None) -> dict[str, Any]:
    ordered = sorted(samples)
    def percentile(percent: float) -> float:
        if not ordered:
            return 0.0
        index = min(len(ordered) - 1, max(0, round((percent / 100.0) * (len(ordered) - 1))))
        return ordered[index]
    result = {
        "n": len(ordered),
        "mean_ms": round(statistics.mean(ordered) * 1000, 2) if ordered else 0.0,
        "p50_ms": round(percentile(50) * 1000, 2),
        "p95_ms": round(percentile(95) * 1000, 2),
        "min_ms": round(ordered[0] * 1000, 2) if ordered else 0.0,
        "max_ms": round(ordered[-1] * 1000, 2) if ordered else 0.0,
    }
    if sizes:
        result["mean_bytes"] = int(statistics.mean(sizes))
    return result


def _inprocess(db: Path, var: Path, requests_count: int, warmup: int, past: str) -> dict[str, Any]:
    temp_var = _temp_var(var)
    settings = _settings(db, temp_var)
    app = create_app(settings, start_scheduler=False)
    client = app.test_client()
    endpoints = {
        "home": "/",
        "api_today": "/api/day",
        "api_past": f"/api/day?date={past}",
    }
    results: dict[str, Any] = {}
    cache = app.extensions["gymstats"]["cache"]
    for name, endpoint in endpoints.items():
        for _ in range(max(0, warmup)):
            client.get(endpoint, headers={"Accept-Encoding": "gzip, br"})
        # A cold prediction may take longer than the bounded request wait.
        # Let the background revalidation finish before calling this warm.
        cache.wait_idle(30.0)
        samples: list[float] = []
        sizes: list[int] = []
        statuses: set[int] = set()
        for _ in range(requests_count):
            started = time.perf_counter()
            response = client.get(endpoint, headers={"Accept-Encoding": "gzip, br"})
            samples.append(time.perf_counter() - started)
            sizes.append(len(response.data))
            statuses.add(response.status_code)
        results[name] = _stats(samples, sizes)
        results[name]["endpoint"] = endpoint
        results[name]["status"] = sorted(statuses)

    cold: dict[str, Any] = {}
    for name, endpoint in endpoints.items():
        cold_var = _temp_var(var)
        cold_settings = _settings(db, cold_var)
        cold_app = create_app(cold_settings, start_scheduler=False)
        cold_client = cold_app.test_client()
        started = time.perf_counter()
        response = cold_client.get(endpoint, headers={"Accept-Encoding": "gzip, br"})
        cold[name] = {
            "ms": round((time.perf_counter() - started) * 1000, 2),
            "status": response.status_code,
            "bytes": len(response.data),
        }
        shutil.rmtree(cold_var, ignore_errors=True)
    results["cold"] = cold
    service = app.extensions["gymstats"]["service"]
    results["meta"] = {
        "mode": "inprocess",
        "db": str(db),
        "model_version": service.model_version,
        "requests": requests_count,
        "warmup": warmup,
        "past_date": past,
    }
    shutil.rmtree(temp_var, ignore_errors=True)
    return results


def _http(url: str, requests_count: int, warmup: int, past: str) -> dict[str, Any]:
    base = url.rstrip("/")
    session = requests.Session()
    endpoints = {
        "home": f"{base}/",
        "api_today": f"{base}/api/day",
        "api_past": f"{base}/api/day?date={past}",
    }
    results: dict[str, Any] = {}
    for name, endpoint in endpoints.items():
        for _ in range(max(0, warmup)):
            session.get(endpoint, timeout=30)
        samples: list[float] = []
        sizes: list[int] = []
        statuses: set[int] = set()
        for _ in range(requests_count):
            started = time.perf_counter()
            response = session.get(endpoint, timeout=30)
            samples.append(time.perf_counter() - started)
            sizes.append(len(response.content))
            statuses.add(response.status_code)
        results[name] = _stats(samples, sizes)
        results[name]["endpoint"] = endpoint
        results[name]["status"] = sorted(statuses)
    results["meta"] = {
        "mode": "http",
        "url": base,
        "requests": requests_count,
        "warmup": warmup,
        "past_date": past,
    }
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Gymstats warm and cold paths")
    parser.add_argument("--db", type=Path, default=REPO_ROOT / "people_at_the_gym.db")
    parser.add_argument("--var", type=Path, default=REPO_ROOT / "var")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--past-days", type=int, default=30)
    parser.add_argument("--url", default=None, help="benchmark a running server instead")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON only")
    args = parser.parse_args(argv)

    past = (date.today() - timedelta(days=args.past_days)).isoformat()
    if not args.db.exists():
        parser.error(f"database not found: {args.db}")
    if args.url:
        result = _http(args.url, args.requests, args.warmup, past)
    else:
        result = _inprocess(args.db, args.var, args.requests, args.warmup, past)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
