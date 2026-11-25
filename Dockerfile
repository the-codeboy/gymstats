# syntax=docker/dockerfile:1
FROM python:3.12-slim

# CPU image by default. Build with --build-arg INSTALL_GPU=1 to add the
# optional PyTorch extra for CUDA/XPU training.
ARG INSTALL_GPU=0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GYMSTATS_HOME=/data \
    GYMSTATS_DB=/data/people_at_the_gym.db \
    GYMSTATS_VAR=/data \
    GYMSTATS_HOST=0.0.0.0 \
    GYMSTATS_PORT=8081 \
    GYMSTATS_SCHEDULER=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tini \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN if [ "$INSTALL_GPU" = "1" ]; then \
        pip install --no-cache-dir ".[gpu]"; \
    else \
        pip install --no-cache-dir .; \
    fi

COPY docker/entrypoint.sh /usr/local/bin/gymstats-entrypoint
RUN chmod +x /usr/local/bin/gymstats-entrypoint \
    && useradd --system --uid 10001 --home-dir /data --create-home gymstats \
    && mkdir -p /data \
    && chown -R gymstats:gymstats /data

USER gymstats
VOLUME ["/data"]
EXPOSE 8081

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/gymstats-entrypoint"]
CMD ["gymstats-web"]
