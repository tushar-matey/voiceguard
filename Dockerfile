FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    VOICEGUARD_DATA_DIR=/data \
    VOICEGUARD_DB_PATH=/data/voiceguard.db \
    VOICEGUARD_HOST=127.0.0.1 \
    VOICEGUARD_PORT=8000 \
    VOICEGUARD_LOG_LEVEL=INFO \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

RUN pip install --no-cache-dir uv==0.13.10 && \
    groupadd --system voiceguard && \
    useradd --system --gid voiceguard --create-home voiceguard && \
    mkdir -p /data/reports && \
    chown -R voiceguard:voiceguard /data /app

COPY --chown=voiceguard:voiceguard pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project --python 3.10

COPY --chown=voiceguard:voiceguard src ./src
COPY --chown=voiceguard:voiceguard tests ./tests
RUN uv sync --frozen --no-editable --python 3.10 && \
    chown -R voiceguard:voiceguard /app

USER voiceguard
VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; host = os.getenv('VOICEGUARD_HOST', '127.0.0.1'); probe_host = '127.0.0.1' if host == '0.0.0.0' else host; port = os.getenv('VOICEGUARD_PORT', '8000'); urllib.request.urlopen(f'http://{probe_host}:{port}/health', timeout=2)"]

CMD ["voiceguard", "demo"]
