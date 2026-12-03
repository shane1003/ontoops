FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.14 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/srv/cq-generation/.venv/bin:$PATH"

WORKDIR /srv/cq-generation

# Dependencies install before the source is copied so source edits reuse this layer.
COPY pyproject.toml uv.lock ./
# Bytecode compilation opens one file per module per worker; the docker default soft limit (1024) is too low.
RUN ulimit -n 65536 && uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY scripts ./scripts
RUN ulimit -n 65536 && uv sync --frozen --no-dev

USER nobody
EXPOSE 48674
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "48674"]
