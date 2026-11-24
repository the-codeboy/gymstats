"""Command line entry point: ``uv run gymstats ...``."""

from __future__ import annotations

import argparse
import json
import sys

from . import db
from .config import get_settings


def _scrape(argv: list[str]) -> int:
    from .scraper import main as scrape_main

    return scrape_main(argv)


def _weather(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="gymstats weather")
    parser.add_argument("--backfill", action="store_true", help="download the full archive")
    parser.add_argument("--forecast-only", action="store_true")
    args = parser.parse_args(argv)
    from . import weather

    settings = get_settings()
    db.init_db(settings.db_path)
    if args.forecast_only:
        result = weather.sync_forecast(settings)
    else:
        result = weather.sync(settings, backfill=args.backfill)
    print(json.dumps(result, indent=2))
    return 0


def _train(argv: list[str]) -> int:
    from .forecast.train import main as train_main

    return train_main(argv)


def _retrain(argv: list[str]) -> int:
    from .forecast.retrain import main as retrain_main

    return retrain_main(argv)


def _db(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="gymstats db")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init")
    sub.add_parser("stats")
    sub.add_parser("compact", help="remove duplicate timestamps and vacuum (stop the scraper first)")
    args = parser.parse_args(argv)
    settings = get_settings()
    if args.command == "init":
        db.init_db(settings.db_path)
        print("database ready")
    elif args.command == "stats":
        db.init_db(settings.db_path)
        print(json.dumps(db.watermark(settings.db_path, include_count=True), indent=2, default=str))
    elif args.command == "compact":
        print(json.dumps(db.compact(settings.db_path), indent=2))
    return 0


def _serve(argv: list[str]) -> int:
    from .web.app import main as web_main

    return web_main(argv)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gymstats", description="RWTH GYM live occupancy and forecasts")
    sub = parser.add_subparsers(dest="command", required=True)
    scrape = sub.add_parser("scrape", help="fetch and store one or more readings")
    scrape.set_defaults(func=_scrape)
    weather = sub.add_parser("weather", help="sync Open-Meteo archive/forecast")
    weather.set_defaults(func=_weather)
    train = sub.add_parser("train", help="train a forecast artifact")
    train.set_defaults(func=_train)
    retrain = sub.add_parser("retrain", help="run the low-priority retrain loop")
    retrain.set_defaults(func=_retrain)
    database = sub.add_parser("db", help="database utilities")
    database.set_defaults(func=_db)
    serve = sub.add_parser("serve", help="run the web app")
    serve.set_defaults(func=_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    args, rest = build_parser().parse_known_args(argv)
    return args.func(rest)


if __name__ == "__main__":
    raise SystemExit(main())
