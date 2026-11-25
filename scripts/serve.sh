#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

# Keep the server environment outside the repository: a host-side .venv and
# the sandbox's uv-managed interpreter can otherwise point at different homes.
# Only sync when the environment is missing or broken.
VENV="${GYMSTATS_VENV:-$HOME/.venvs/gymstats}"
if ! "$VENV/bin/python" -c "import gymstats" >/dev/null 2>&1; then
  UV_BIN="$(command -v uv || echo "$HOME/.local/bin/uv")"
  UV_PROJECT_ENVIRONMENT="$VENV" "$UV_BIN" sync
fi

export GYMSTATS_HOST="${GYMSTATS_HOST:-0.0.0.0}"
export GYMSTATS_PORT="${GYMSTATS_PORT:-8081}"
export GYMSTATS_SCHEDULER="${GYMSTATS_SCHEDULER:-1}"
export GYMSTATS_LOG_LEVEL="${GYMSTATS_LOG_LEVEL:-INFO}"

exec "$VENV/bin/gymstats-web"
