"""Same-origin web UI and authenticated JSON service."""

import csv
import json
import logging
import os
import re
import secrets
import sqlite3
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from functools import lru_cache
from hashlib import sha256
from io import BytesIO, TextIOWrapper
from pathlib import Path
from uuid import uuid4

from argon2.exceptions import VerifyMismatchError
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .schemas import Analysis, Login, capabilities
from .store import HASHER, SESSION_SECONDS, allowed, db, digest, home, init, ready

log = logging.getLogger("stocksage.api")


@asynccontextmanager
async def lifespan(app):
    init()
    app.state.dummy = HASHER.hash(secrets.token_hex())
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["localhost", "127.0.0.1", os.getenv("STOCKSAGE_HOST", "localhost")],
)


def failure(status, detail):
    return JSONResponse({"detail": detail}, status_code=status)


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    return failure(422, "Check the input format, provider, ticker and date range.")


@app.middleware("http")
async def guard(request: Request, call_next):
    trace = uuid4().hex
    started = time.monotonic()
    response = await guarded(request, call_next, trace)
    response.headers["X-Request-ID"] = trace
    log.info(
        "request=%s status=%s duration_ms=%.1f",
        trace,
        response.status_code,
        1000 * (time.monotonic() - started),
    )
    return response


async def guarded(request, call_next, trace):
    h = request.headers
    if request.method == "POST":
        size = h.get("content-length", "")
        if not size.isdecimal() or len(size) > 6 or int(size) > 8192 or "transfer-encoding" in h:
            return failure(413, "Request exceeds the size limit.")
        if h.get("content-type", "").split(";")[0] != "application/json":
            return failure(415, "JSON required.")
        if (
            h.get("origin") not in (None, str(request.base_url).rstrip("/"))
            or h.get("sec-fetch-site") == "cross-site"
        ):
            return failure(403, "Cross-site request denied.")
        if "x-api-key" not in h and h.get("x-stocksage") != "1":
            return failure(401, "Authentication required.")
    try:
        response = await call_next(request)
    except Exception as exc:  # noqa: BLE001 - redact exception details at HTTP boundary
        log.error("Request %s failed: %s", trace, type(exc).__name__)
        response = failure(503, "Service unavailable.")
    response.headers.update(
        {
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; object-src 'none'; form-action 'self'",
        }
    )
    return response


def identity(request: Request) -> str:
    key = request.headers.get("x-api-key")
    if key is not None:
        expected = os.environ.get("STOCKSAGE_API_KEY", "")
        if len(expected) >= 32 and secrets.compare_digest(digest(key), digest(expected)):
            return "@api"
    elif token := request.cookies.get("session"):
        with db() as c:
            row = c.execute(
                "SELECT owner FROM sessions WHERE id=? AND expires>?", (digest(token), time.time())
            ).fetchone()
            if row:
                return row[0]
    raise HTTPException(401, "Sign in required.")


@app.get("/health/live")
def live():
    return {"status": "live"}


@app.get("/health/ready")
def readiness():
    try:
        with db() as c:
            if ready(c):
                return {"status": "ready"}
    except sqlite3.Error:
        log.error("Storage unavailable")
    raise HTTPException(503, "Worker or storage unavailable.")


@app.get("/v1/me")
def me(owner: str = Depends(identity)):
    return {"username": owner, **capabilities()}


@app.post("/v1/login")
def login(payload: Login, request: Request, response: Response):
    if not allowed("login:" + (request.client.host if request.client else "local"), 15, 60):
        raise HTTPException(429, "Too many attempts. Wait a minute.")
    with db() as c:
        user = c.execute(
            "SELECT password FROM users WHERE username=?", (payload.username,)
        ).fetchone()
        try:
            HASHER.verify(user[0] if user else app.state.dummy, payload.password)
        except VerifyMismatchError:
            raise HTTPException(401, "Incorrect username or password.") from None
        if not user:
            raise HTTPException(401, "Incorrect username or password.")
        token = secrets.token_urlsafe(32)
        c.execute(
            "DELETE FROM sessions WHERE expires<=? OR id=?",
            (time.time(), digest(request.cookies.get("session", ""))),
        )
        c.execute(
            "INSERT INTO sessions VALUES(?,?,?)",
            (digest(token), payload.username, time.time() + SESSION_SECONDS),
        )
    response.set_cookie(
        "session",
        token,
        max_age=SESSION_SECONDS,
        httponly=True,
        samesite="strict",
        secure=request.url.scheme == "https"
        or request.url.hostname not in {"localhost", "127.0.0.1"},
    )
    return me(payload.username)


@app.post("/v1/logout")
def logout(request: Request, response: Response, owner: str = Depends(identity)):
    with db() as c:
        c.execute(
            "DELETE FROM sessions WHERE owner=? AND id=?",
            (owner, digest(request.cookies.get("session", ""))),
        )
    response.delete_cookie("session")
    return {"ok": True}


@app.post("/v1/analyze", status_code=202)
def analyze(
    payload: Analysis, request: Request, response: Response, owner: str = Depends(identity)
):
    if not allowed("submit:" + owner, 10, 60):
        raise HTTPException(429, "Too many requests. Wait a minute.")
    key = request.headers.get("idempotency-key")
    if key is not None and not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", key):
        raise HTTPException(422, "Invalid idempotency key.")
    fingerprint = digest(payload.model_dump_json())
    run_id = uuid4().hex
    response.headers["Location"] = f"/v1/runs/{run_id}"
    with db() as c:
        c.execute("BEGIN IMMEDIATE")
        if key:
            previous = c.execute(
                "SELECT * FROM submissions WHERE owner=? AND token=?", (owner, digest(key))
            ).fetchone()
            if previous:
                if previous["payload"] != fingerprint:
                    raise HTTPException(409, "This key was used for a different analysis.")
                response.headers["Location"] = f"/v1/runs/{previous['run_id']}"
                return {"run_id": previous["run_id"]}
            c.execute(
                "INSERT INTO submissions VALUES(?,?,?,?)", (owner, digest(key), fingerprint, run_id)
            )
        if not ready(c):
            raise HTTPException(503, "Worker unavailable.")
        if (
            c.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('QUEUED','RUNNING')").fetchone()[
                0
            ]
            >= 20
        ):
            raise HTTPException(429, "Research queue full.")
        c.execute(
            "INSERT INTO jobs VALUES(?,?,?,?,'QUEUED',NULL,NULL)",
            (run_id, owner, datetime.now(UTC).isoformat(), payload.model_dump_json()),
        )
    return {"run_id": run_id}


def public(row):
    return {
        **{k: row[k] for k in ("run_id", "status", "created_at", "error")},
        "request": json.loads(row["request"]),
    }


@app.get("/v1/runs")
def history(owner: str = Depends(identity)):
    with db() as c:
        rows = c.execute(
            "SELECT * FROM jobs WHERE owner=? ORDER BY created_at DESC LIMIT 50", (owner,)
        )
        return {"runs": [public(row) for row in rows]}


def lookup(run_id, owner):
    with db() as c:
        row = c.execute("SELECT * FROM jobs WHERE run_id=? AND owner=?", (run_id, owner)).fetchone()
    if not row:
        raise HTTPException(404, "Run unavailable.")
    return row


def artifact(run_id, name, hashes):
    if name not in hashes:
        raise HTTPException(404, "File unavailable.")
    path = home() / run_id / name
    if path.is_file() and not path.is_symlink() and path.stat().st_size <= 128 * 1024 * 1024:
        raw = path.read_bytes()
        if sha256(raw).hexdigest() == hashes[name]:
            return raw
    log.error("Artifact integrity failure run=%s", run_id)
    raise HTTPException(503, "Evidence integrity check failed.")


@app.get("/v1/runs/{run_id}")
def detail(run_id: str, owner: str = Depends(identity)):
    row = lookup(run_id, owner)
    result = public(row)
    if row["status"] == "COMPLETED":
        hashes = json.loads(row["hashes"])
        result["artifacts"] = list(hashes)
        for key in ("metrics", "forecast", "diagnostics", "structured_report"):
            result[key] = json.loads(artifact(run_id, key + ".json", hashes))
        result["provenance"] = json.loads(artifact(run_id, "run.json", hashes))
        if "context.json" in hashes:
            result["context"] = json.loads(artifact(run_id, "context.json", hashes))
        name = "edgar_snapshot.json"
        result["edgar_snapshots"] = (
            [json.loads(artifact(run_id, name, hashes))] if name in hashes else []
        )
    return result


@app.get("/v1/runs/{run_id}/series")
def series(run_id: str, symbol: str, model: str, owner: str = Depends(identity)):
    row = lookup(run_id, owner)
    if row["status"] != "COMPLETED":
        raise HTTPException(404, "No verified series.")
    if not allowed("series:" + owner, 60, 60):
        raise HTTPException(429, "Wait before requesting another series.")
    raw = artifact(run_id, "predictions.csv", json.loads(row["hashes"]))
    return chart(raw, symbol, model)


@lru_cache(maxsize=1)
def demo():
    from stocksage.agent.verifier import evidence, read

    root = Path(__file__).resolve().parents[2] / "evidence/v5/synthetic"
    meta = read(root, "run.json")
    if meta["data"]["kind"] != "synthetic":
        raise ValueError("Invalid demo")
    query = "Which model has the lowest average error?"
    report = evidence(root, query, 10.0)
    result = dict(
        run_id="benchmark",
        created_at=meta["created_at"],
        status="COMPLETED",
        error=None,
        request=Analysis(query=query).model_dump(),
        provenance=meta,
        structured_report=report.model_dump(),
        artifacts=[],
        edgar_snapshots=[],
        **{name: read(root, name + ".json") for name in ("metrics", "forecast", "diagnostics")},
    )
    return result, (root / "predictions.csv").read_bytes()


@app.get("/v1/benchmark")
def benchmark():
    return demo()[0]


@app.get("/v1/benchmark/series")
def benchmark_series(symbol: str, model: str):
    return chart(demo()[1], symbol, model)


def chart(raw, symbol, model):
    points: deque[dict] = deque(maxlen=500)
    count = 0
    with TextIOWrapper(BytesIO(raw), encoding="utf8") as stream:
        for item in csv.DictReader(stream):
            if item["symbol"] == symbol and item["model"] == model:
                count += 1
                points.append(
                    {
                        "date": item["label_end"],
                        "actual": float(item["target"]),
                        "prediction": float(item["prediction"]),
                    }
                )
    if not count:
        raise HTTPException(404, "Series unavailable.")
    return {"points": list(points), "truncated": count > 500}


@app.get("/v1/runs/{run_id}/files/{name}")
def download(run_id: str, name: str, owner: str = Depends(identity)):
    row = lookup(run_id, owner)
    if row["status"] != "COMPLETED":
        raise HTTPException(404, "No verified report.")
    return Response(
        artifact(run_id, name, json.loads(row["hashes"])),
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


dist = Path(__file__).resolve().parents[2] / "web/dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="web")
