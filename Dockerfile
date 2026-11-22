# Prediction API image, in two stages:
#   app      dependencies and code, no model: built by CI on every push
#   serving  app + one exported model version: built locally (make docker-build)
FROM python:3.11-slim AS app

# uv from its official image, pinned to the version used locally.
COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_TELEMETRY=true \
    DO_NOT_TRACK=true \
    LOG_JSON=true

# Dependencies first, from the lock file and without dev tools: this layer is
# rebuilt only when pyproject.toml or uv.lock change, not on every code edit.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY regression_passenger ./regression_passenger
COPY data/external/aircraft_capacity.csv ./data/external/aircraft_capacity.csv

# Never run a service as root.
RUN useradd --create-home api
USER api

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "regression_passenger.api:app", "--host", "0.0.0.0", "--port", "8000"]


FROM app AS serving
COPY --chown=api build/serving ./serving
ENV MODEL_URI=/app/serving/model