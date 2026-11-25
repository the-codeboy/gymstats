"""Compatibility wrapper for the legacy web entry point."""

from gymstats.web.app import main

if __name__ == "__main__":
    raise SystemExit(main())
