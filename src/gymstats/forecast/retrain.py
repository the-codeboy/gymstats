"""Retrain loop with deliberately modest resource use.

Training runs in a forked worker so the parent can enforce a wall-clock timeout
and the worker can set ``RLIMIT_CPU`` and ``nice`` without penalising the web
process.  Threads default to two, artifacts are written atomically and every
run appends a versioned artifact plus ``var/models/metrics.json``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import multiprocessing as mp
import os
import queue
import random
import signal
import time
import traceback
from typing import Any

log = logging.getLogger("gymstats.retrain")


def _limit_threads(threads: int) -> None:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(threads)


def _device_hint(requested: str) -> str:
    try:
        from .torch_model import detect_device

        return detect_device(requested)
    except Exception:
        return "cpu"


def _worker(payload: dict[str, Any], result_queue: Any) -> None:  # pragma: no cover - process
    if payload.get("nice"):
        with contextlib.suppress(Exception):
            os.nice(int(payload["nice"]))
    cap = int(payload.get("cpu_seconds") or 0)
    if cap:
        try:
            import resource

            resource.setrlimit(resource.RLIMIT_CPU, (cap, cap + 30))
        except Exception:
            pass
    _limit_threads(int(payload.get("threads") or 2))
    try:
        from .train import train_model

        bundle, metrics = train_model(
            days=int(payload["days"]),
            quick=bool(payload.get("quick")),
            seed=int(payload.get("seed") or 0),
            threads=int(payload.get("threads") or 2),
            use_torch=payload.get("use_torch"),
            torch_device=str(payload.get("device") or "auto"),
            max_seconds=payload.get("max_seconds"),
        )
        result_queue.put(
            {
                "ok": True,
                "version": bundle.version,
                "holdout": metrics.get("holdout"),
                "baseline": metrics.get("baseline"),
                "timing": metrics.get("timing"),
            }
        )
    except BaseException as exc:
        result_queue.put({"ok": False, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()})


def _run_once(payload: dict[str, Any], timeout: float, stopped: Any = None) -> bool:
    context = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
    result_queue = context.Queue()
    process = context.Process(target=_worker, args=(payload, result_queue), daemon=True)
    started = time.monotonic()
    process.start()
    while process.is_alive():
        if stopped is not None and stopped():
            process.terminate()
            process.join(timeout=10)
            log.info("retrain cancelled")
            return False
        if time.monotonic() - started > timeout:
            process.terminate()
            process.join(timeout=10)
            log.error("retrain exceeded %.0fs; terminated", timeout)
            return False
        process.join(timeout=1)
    try:
        result = result_queue.get_nowait()
    except queue.Empty:
        log.error("retrain worker exited without a result (exit code %s)", process.exitcode)
        return False
    if not result.get("ok"):
        log.error("retrain failed: %s\n%s", result.get("error"), result.get("trace", ""))
        return False
    elapsed = time.monotonic() - started
    log.info(
        "trained %s in %.1fs: %s",
        result.get("version"),
        elapsed,
        json.dumps({"holdout": result.get("holdout"), "baseline": result.get("baseline")}, default=str),
    )
    return True


def main(argv: list[str] | None = None) -> int:
    from ..config import get_settings

    parser = argparse.ArgumentParser(description="Continuously retrain the gym model")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="train once and exit")
    mode.add_argument("--daemon", action="store_true", help="keep retraining on an interval (default)")
    parser.add_argument("--days", type=int, default=None)
    parser.add_argument("--interval-hours", type=float, default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--nice", type=int, default=10)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--cpu-seconds", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-torch", dest="use_torch", action="store_false", default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    _limit_threads(args.threads)
    device = _device_hint(args.device or settings.torch_device)
    log.info("retrain device preference: %s", device)
    interval = args.interval_hours or settings.retrain_interval_hours
    cpu_seconds = args.cpu_seconds or settings.retrain_cpu_seconds
    payload = {
        "days": args.days or settings.train_days,
        "quick": args.quick,
        "nice": args.nice,
        "threads": args.threads,
        "cpu_seconds": cpu_seconds,
        "device": device,
        "use_torch": args.use_torch,
        "seed": args.seed,
        "max_seconds": min(600, max(60, cpu_seconds // 2)),
    }
    timeout = float(cpu_seconds + 120)
    if args.once:
        return 0 if _run_once(payload, timeout) else 1

    stopped = {"value": False}

    def stop(signum, frame):  # noqa: ANN001
        stopped["value"] = True
        log.info("stopping retrainer")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    while not stopped["value"]:
        _run_once(payload, timeout, stopped=lambda: stopped["value"])
        if stopped["value"]:
            break
        # Jitter avoids every deployment retraining at exactly the same minute.
        wait = max(60.0, interval * 3600 + random.uniform(-300, 300))
        log.info("next retrain in %.0f minutes", wait / 60)
        end = time.monotonic() + wait
        while not stopped["value"] and time.monotonic() < end:
            time.sleep(min(30, max(0, end - time.monotonic())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
