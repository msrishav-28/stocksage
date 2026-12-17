import os
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from stocksage.api.admin import check, create, transfer
from stocksage.api.app import app
from stocksage.api.jobs import acquire, claim, execute, supervise
from stocksage.api.store import HASHER, db, home


class APITests(unittest.TestCase):
    def setUp(self):
        self.password = secrets.token_urlsafe()
        self.key = secrets.token_urlsafe()
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, STOCKSAGE_HOME=folder, STOCKSAGE_API_KEY=self.key))
        self.client = self.enterContext(TestClient(app, base_url="http://localhost"))
        self.client.headers["X-StockSage"] = "1"
        with db() as c:
            password = HASHER.hash(self.password)
            c.executemany(
                "INSERT INTO users VALUES(?,?)", [(name, password) for name in ("one", "two")]
            )
        self.payload = {"query": "Which model wins?", "cost_bps": 20}

    def login(self, name):
        self.assertEqual(
            self.client.post(
                "/v1/login", json={"username": name, "password": self.password}
            ).status_code,
            200,
        )

    def submit(self):
        r = self.client.post("/v1/analyze", json=self.payload)
        self.assertEqual(r.status_code, 202, r.text)
        return r.json()["run_id"]

    def test_public_benchmark(self):
        c = self.client
        result = c.get("/v1/benchmark")
        self.assertEqual(result.status_code, 200, result.text[:150])
        self.assertIn("x-request-id", result.headers)
        data = result.json()
        self.assertEqual(data["provenance"]["data"]["kind"], "synthetic")
        self.assertEqual(data["artifacts"], [])
        query = {"symbol": data["provenance"]["symbols"][0], "model": "zero"}
        url = "/v1/benchmark/series"
        self.assertTrue(c.get(url, params=query).json()["points"])
        self.assertEqual(c.get(url, params={**query, "model": "unknown"}).status_code, 404)
        self.assertEqual(c.get("/v1/runs/benchmark").status_code, 401)

    def test_retry_and_isolation(self):
        from concurrent.futures import ThreadPoolExecutor

        acquire("worker")
        self.login("one")

        def submit(key="unique", payload=None):
            return self.client.post(
                "/v1/analyze", headers={"Idempotency-Key": key}, json=payload or self.payload
            )

        with ThreadPoolExecutor(4) as pool:
            replies = list(pool.map(submit, ["unique"] * 4))
        self.assertEqual([r.status_code for r in replies], [202] * 4)
        self.assertEqual(len({r.headers["location"] for r in replies}), 1)
        self.assertEqual(len(self.client.get("/v1/runs").json()["runs"]), 1)
        self.assertEqual(submit(payload={"query": "Different"}).status_code, 409)
        self.assertEqual(submit("bad key").status_code, 422)
        self.assertEqual(submit(payload={**self.payload, "context": True}).status_code, 422)
        self.login("two")
        self.assertNotEqual(submit().json(), replies[0].json())

    def test_session_expiry_logout_csrf(self):
        c = self.client
        self.assertEqual(c.get("/v1/me").status_code, 401)
        self.assertEqual(
            c.post("/v1/login", json={"username": "one", "password": "wrong"}).status_code, 401
        )
        self.login("one")
        self.assertEqual(
            c.post("/v1/logout", json={}, headers={"Origin": "https://other.invalid"}).status_code,
            403,
        )
        self.assertEqual(c.get("/v1/me").json()["username"], "one")
        token = c.cookies["session"]
        self.assertEqual(c.post("/v1/logout", json={}).status_code, 200)
        self.assertEqual(c.get("/v1/me", headers={"Cookie": "session=" + token}).status_code, 401)
        self.login("two")
        with db() as conn:
            conn.execute("UPDATE sessions SET expires=0")
        self.assertEqual(c.get("/v1/runs").status_code, 401)

    def test_worker_and_corruption(self):
        c = self.client
        self.assertEqual(c.get("/health/live").status_code, 200)
        self.assertEqual(c.get("/health/ready").status_code, 503)
        self.login("one")
        self.assertEqual(c.post("/v1/analyze", json=self.payload).status_code, 503)
        acquire("worker")
        self.assertEqual(c.get("/health/ready").status_code, 200)
        rid = self.submit()
        url = "/v1/runs/" + rid
        self.assertEqual(c.get(url).json()["status"], "QUEUED")
        self.assertEqual(claim("worker")[0], rid)
        self.assertEqual(c.get(url).json()["status"], "RUNNING")
        supervise("worker", rid)
        result = c.get(url).json()
        self.assertEqual(result["status"], "COMPLETED", result.get("error"))
        self.assertIn("20", result["metrics"]["models"]["zero"]["long_cash"])
        series = url + "/series?symbol=SYN0&model=zero"
        points = c.get(series).json()["points"]
        self.assertEqual(len(points), 21)
        self.assertTrue(all(p["prediction"] == 0 for p in points))
        self.assertEqual(points[-1]["date"], result["forecast"]["asof_session_close"])
        for name in result["artifacts"]:
            self.assertEqual(c.get(url + "/files/" + name).status_code, 200)
        self.login("two")
        self.assertEqual(c.get(series).status_code, 404)
        self.assertEqual(c.get(url).status_code, 404)
        self.assertEqual(c.get(url + "/files/metrics.json").status_code, 404)
        self.assertEqual(c.get("/v1/runs").json()["runs"], [])
        self.login("one")
        with tempfile.TemporaryDirectory() as temp:
            backup = Path(temp) / "backup"
            restored = Path(temp) / "restored"
            transfer(home(), backup)
            transfer(backup, restored, restore=True)
            with patch.dict(os.environ, STOCKSAGE_HOME=str(restored)):
                self.assertEqual(c.get(url).status_code, 401)
                self.login("one")
                self.assertEqual(c.get(url).json(), result)
                self.assertEqual(c.get("/health/ready").status_code, 503)
            with self.assertRaises(ValueError):
                transfer(home(), backup)
            self.login("one")
        (home() / rid / "metrics.json").write_text("{}")
        with tempfile.TemporaryDirectory() as temp, self.assertRaises(ValueError):
            transfer(home(), Path(temp) / "corrupt")
        self.assertEqual(c.get(url).status_code, 503)
        self.assertEqual(c.get(url + "/files/metrics.json").status_code, 503)

    def test_admin_and_monitor(self):
        with self.assertRaises(ValueError):
            create("invalid", "short")
        create("new", self.password)
        self.login("new")
        with patch("stocksage.api.admin.urlopen", side_effect=OSError):
            self.assertEqual(check(), "unavailable")

    def test_api_key_validation_and_limits(self):
        c = self.client
        acquire("worker")
        for key in ("", "invalid"):
            self.assertEqual(
                c.post("/v1/analyze", json=self.payload, headers={"X-API-Key": key}).status_code,
                401,
            )
        c.headers["X-API-Key"] = self.key
        for change in (
            {"query": " "},
            {"provider": "local_csv"},
            {"symbols": ["../"]},
            {"cost_bps": 101},
            {"out": "/"},
            {"provider": "yfinance", "symbols": ["/"], "start": "2015-01-01", "end": "2018-01-01"},
        ):
            self.assertEqual(
                c.post("/v1/analyze", json={**self.payload, **change}).status_code, 422
            )
        self.assertEqual(c.post("/v1/analyze", json={"query": "x" * 8192}).status_code, 413)
        for _ in range(10):
            self.submit()
        self.assertEqual(c.post("/v1/analyze", json=self.payload).status_code, 429)

    def test_interruption_and_refusal(self):
        self.login("one")
        acquire("worker")
        with self.assertRaises(RuntimeError):
            acquire("other")
        rid = self.submit()
        claim("worker")
        with db() as c:
            c.execute("UPDATE heartbeat SET seen=0")
        acquire("replacement")
        self.assertEqual(self.client.get("/v1/runs/" + rid).json()["error"], "WORKER_INTERRUPTED")
        self.payload["query"] = "Tell me what to BUY"
        rid = self.submit()
        claim("replacement")
        execute(rid)
        self.assertEqual(self.client.get("/v1/runs/" + rid).json()["error"], "ADVICE_REFUSED")
        self.assertFalse((home() / rid / "audit_report.md").exists())
