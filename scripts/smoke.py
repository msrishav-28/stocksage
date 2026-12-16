"""Launch the built application on loopback with an isolated temporary account."""

import os
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from stocksage.api.admin import check, create

    with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, STOCKSAGE_HOME=temp):
        password = secrets.token_urlsafe()
        create("test", password)
        children = []
        try:
            with httpx.Client(
                base_url="http://127.0.0.1:8000", headers={"X-StockSage": "1"}, trust_env=False
            ) as client:
                for args in (
                    ["stocksage.api.jobs"],
                    ["uvicorn", "stocksage.api.app:app", "--no-access-log", "--no-proxy-headers"],
                ):
                    children.append(subprocess.Popen([sys.executable, "-m", *args], cwd=ROOT))
                for _ in range(90):
                    if any(p.poll() is not None for p in children):
                        raise RuntimeError("Startup failed")
                    if check() == "ready":
                        break
                    time.sleep(0.5)
                else:
                    raise RuntimeError("Service never became ready")
                if 'id="root"' not in client.get("/").raise_for_status().text:
                    raise RuntimeError("Missing web build")
                client.post(
                    "/v1/login", json={"username": "test", "password": password}
                ).raise_for_status()
                rid = (
                    client.post("/v1/analyze", json={"query": "Compare forecast errors"})
                    .raise_for_status()
                    .json()["run_id"]
                )
                for _ in range(120):
                    job = client.get("/v1/runs/" + rid).raise_for_status().json()
                    if job["status"] == "COMPLETED":
                        break
                    if job["status"] == "FAILED":
                        raise RuntimeError(job["error"])
                    time.sleep(1)
                else:
                    raise RuntimeError("Run timed out")
                client.get(f"/v1/runs/{rid}/files/audit_report.md").raise_for_status()
                client.post("/v1/logout", json={}).raise_for_status()
                if client.get("/v1/me").status_code != 401:
                    raise RuntimeError("Session not revoked")
                print(
                    "Verified web build, readiness, sign-in, queued evaluation, report download and sign-out."
                )
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
                child.wait(timeout=15)


if __name__ == "__main__":
    main()
