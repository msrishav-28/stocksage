"""Single-worker lease, bounded subprocesses and fail-closed publication."""

import json
import logging
import re
import subprocess
import sys
import time
from hashlib import sha256
from uuid import uuid4

from .schemas import Analysis
from .store import db, home, init, ready

log = logging.getLogger("stocksage.worker")
FILES = (
    "metrics.json",
    "diagnostics.json",
    "forecast.json",
    "structured_report.json",
    "audit_report.md",
    "agent_trace.json",
    "predictions.csv",
    "folds.json",
    "run.json",
)


def acquire(worker):
    with db() as c:
        c.execute("BEGIN IMMEDIATE")
        if ready(c):
            raise RuntimeError("Worker already running")
        count = c.execute(
            "UPDATE jobs SET status='FAILED',error='WORKER_INTERRUPTED' WHERE status='RUNNING'"
        ).rowcount
        if count:
            log.error("Interrupted jobs: %d", count)
        c.execute("INSERT OR REPLACE INTO heartbeat VALUES(1,?,?)", (worker, time.time()))


def pulse(c, worker):
    if not c.execute(
        "UPDATE heartbeat SET seen=? WHERE id=1 AND worker=?", (time.time(), worker)
    ).rowcount:
        raise RuntimeError("Worker lease lost")


def claim(worker):
    with db() as c:
        pulse(c, worker)
        return c.execute("""UPDATE jobs SET status='RUNNING' WHERE run_id=(
        SELECT run_id FROM jobs WHERE status='QUEUED' ORDER BY created_at LIMIT 1)
        RETURNING run_id""").fetchone()


def finish(run_id, error=None, hashes=None):
    with db() as c:
        c.execute(
            """UPDATE jobs SET status=?,error=?,hashes=? WHERE run_id=? AND status='RUNNING'""",
            ("FAILED" if error else "COMPLETED", error, json.dumps(hashes), run_id),
        )
    if error:
        log.error("run=%s failure=%s", run_id, error)


def execute(run_id: str):
    from stocksage.agent import ask

    with db() as c:
        row = c.execute(
            "SELECT request FROM jobs WHERE run_id=? AND status='RUNNING'", (run_id,)
        ).fetchone()
    if not row:
        return
    try:
        request = Analysis.model_validate_json(row[0])
        folder = home() / run_id
        ask(out=folder, **request.model_dump())
        names = FILES + (("edgar_snapshot.json",) if request.filings else ())
        if request.context:
            names += ("context.json",)
        hashes = {name: sha256((folder / name).read_bytes()).hexdigest() for name in names}
        if (
            json.loads((folder / "agent_trace.json").read_bytes())["verification_result"]["passed"]
            is not True
        ):
            raise ValueError("VERIFICATION_FAILED")
        finish(run_id, hashes=hashes)
    except Exception as exc:  # noqa: BLE001 - record a redacted failure for every failed job
        code = (
            str(exc)
            if type(exc) is ValueError and re.fullmatch("[A-Z_]{3,64}", str(exc))
            else "RESEARCH_FAILED"
        )
        finish(run_id, error=code)


def supervise(worker, run_id, timeout=600):
    with subprocess.Popen([sys.executable, "-m", "stocksage.api.jobs", run_id]) as child:
        deadline = time.monotonic() + timeout
        try:
            while child.poll() is None:
                with db() as c:
                    pulse(c, worker)
                if time.monotonic() >= deadline:
                    child.kill()
                    child.wait()
                    finish(run_id, "TIMEOUT")
                    return
                time.sleep(0.5)
        finally:
            if child.poll() is None:
                child.kill()
        if child.returncode:
            finish(run_id, "WORKER_ERROR")


def serve():
    init()
    worker = uuid4().hex
    acquire(worker)
    try:
        while True:
            job = claim(worker)
            if job:
                supervise(worker, job[0])
            else:
                time.sleep(0.75)
    finally:
        with db() as c:
            c.execute("DELETE FROM heartbeat WHERE worker=?", (worker,))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        serve()
    elif re.fullmatch("[0-9a-f]{32}", sys.argv[1]):
        execute(sys.argv[1])
