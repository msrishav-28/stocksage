FROM node:26-bookworm-slim AS frontend
WORKDIR /build
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM python:3.12-slim-bookworm AS dependencies
COPY requirements.txt /tmp/requirements.txt
RUN python -m venv /opt/venv && /opt/venv/bin/python -m pip install --no-cache-dir -r /tmp/requirements.txt

FROM python:3.12-slim-bookworm
ENV PATH="/opt/venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    STOCKSAGE_HOME=/var/lib/stocksage HOME=/tmp LOKY_MAX_CPU_COUNT=1
RUN groupadd --gid 10001 stocksage && useradd --no-create-home --uid 10001 --gid 10001 stocksage \
    && install -d -o stocksage -g stocksage -m 0700 /var/lib/stocksage
WORKDIR /app
COPY --from=dependencies /opt/venv /opt/venv
COPY --from=frontend /build/dist web/dist/
COPY pyproject.toml requirements.txt ./
COPY evidence/v5/synthetic/ evidence/v5/synthetic/
COPY stocksage/ stocksage/
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=3 \
  CMD ["python","-c","from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health/ready', timeout=3).close()"]
CMD ["python","-m","uvicorn","stocksage.api.app:app","--host","0.0.0.0","--port","8000","--no-proxy-headers","--no-access-log"]
