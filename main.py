"""Compatibility wrapper for the legacy scraper entry point."""

from gymstats.scraper import main

if __name__ == "__main__":
    raise SystemExit(main())
