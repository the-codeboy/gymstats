"""Retrain loop with deliberately modest resource use."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import signal
import sys
import time
from datetime import datetime

from ..config import get_settings
from .train import train_model

log = logging.getLogger("gymstats.retrain")


def _limit_threads(threads: int) -> None:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(threads)
    try:
        import torch

        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def _device_hint(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return "xpu"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Continuously retrain the gym model")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--days", type=int, default=None)
    parser.add_argument("--interval-hours", type=float, default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--nice", type=int, default=10)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    settings = get_settings()
    logging.basicConfig(level=getattr(logging, settings.log_level, logging.INFO), format="%(asctime)s %(levelname)s %(message)s")
    if args.nice:
        try:
            os.nice(args.nice)
        except Exception:
            pass
    _limit_threads(args.threads)
    log.info("retrain device preference: %s", _device_hint(args.device or settings.torch_device))
    interval = args.interval_hours or settings.retrain_interval_hours
    days = args.days or settings.train_days

    def run_once() -> bool:
        started = time.monotonic()
        try:
            bundle, metrics = train_model(days=days, quick=args.quick)
            elapsed = time.monotonic() - started
            log.info(
                "trained %s in %.1fs: %s",
                bundle.version,
                elapsed,
                json.dumps({k: v for k, v in metrics.items() if k in {"holdout", "baseline"}}, default=str),
            )
            return True
        except Exception:
            log.exception("retrain failed")
            return False

    if args.once:
        return 0 if run_once() else 1

    stopped = False

    def stop(signum, frame):  # noqa: ANN001
        nonlocal stopped
        stopped = True
        log.info("stopping retrainer")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    while not stopped:
        run_once()
        # Jitter avoids every deployment retraining at exactly the same minute.
        wait = max(60.0, interval * 3600 + random.uniform(-300, 300))
        log.info("next retrain in %.0f minutes", wait / 60)
        end = time.monotonic() + wait
        while not stopped and time.monotonic() < end:
            time.sleep(min(30, max(0, end - time.monotonic())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
