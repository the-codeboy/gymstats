# syntax=docker/dockerfile:1
# CPU image by default. Build with --build-arg INSTALL_GPU=1 to add the
# optional PyTorch extra for CUDA/XPU training.
ARG PYTHON_IMAGE=python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

FROM ${PYTHON_IMAGE} AS builder
ARG INSTALL_GPU=0
COPY --from=ghcr.io/astral-sh/uv:0.9.5@sha256:f459f6f73a8c4ef5d69f4e6fbbdb8af751d6fa40ec34b39a1ab469acd6e289b7 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# Resolve from the committed lock only; never pick up newer packages at build time.
COPY pyproject.toml uv.lock ./
RUN if [ "$INSTALL_GPU" = "1" ]; then \
        uv sync --frozen --no-dev --no-install-project --extra gpu; \
    else \
        uv sync --frozen --no-dev --no-install-project; \
    fi

COPY README.md LICENSE ./
COPY src ./src
RUN if [ "$INSTALL_GPU" = "1" ]; then \
        uv sync --frozen --no-dev --no-editable --extra gpu; \
    else \
        uv sync --frozen --no-dev --no-editable; \
    fi

FROM ${PYTHON_IMAGE} AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tini \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/app/.venv \
    PATH="/app/.venv/bin:$PATH" \
    GYMSTATS_HOME=/data \
    GYMSTATS_DB=/data/people_at_the_gym.db \
    GYMSTATS_VAR=/data \
    GYMSTATS_HOST=0.0.0.0 \
    GYMSTATS_PORT=8081 \
    GYMSTATS_SCHEDULER=1

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY LICENSE ./
COPY docker/entrypoint.sh /usr/local/bin/gymstats-entrypoint
RUN chmod +x /usr/local/bin/gymstats-entrypoint \
    && groupadd --gid 1000 gymstats \
    && useradd --uid 1000 --gid 1000 --home-dir /data --create-home --shell /usr/sbin/nologin gymstats \
    && mkdir -p /data \
    && chown -R 1000:1000 /data

USER 1000:1000
VOLUME ["/data"]
EXPOSE 8081

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/gymstats-entrypoint"]
CMD ["gymstats-web"]
