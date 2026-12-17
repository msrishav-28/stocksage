"""CI-only black-box test against an isolated Compose project."""

import json
import os
import time
from urllib.request import ProxyHandler, Request, build_opener

opener = build_opener(ProxyHandler({}))


def fetch(path: str, body: bytes | None = None) -> bytes:
    request = Request(
        "http://127.0.0.1:8000/v1/" + path,
        data=body,
        headers={"X-API-Key": os.environ["STOCKSAGE_API_KEY"], "Content-Type": "application/json"},
    )
    with opener.open(request, timeout=10) as response:
        return response.read()


def main():
    assert json.loads(fetch("benchmark"))["status"] == "COMPLETED"
    job = json.loads(fetch("analyze", b'{"query":"Compare forecast errors"}'))
    path = "runs/" + job["run_id"]
    for _ in range(180):
        status = json.loads(fetch(path))["status"]
        if status == "FAILED":
            raise RuntimeError("Container job failed")
        if status == "COMPLETED":
            assert json.loads(fetch(path + "/files/metrics.json"))["models"]["zero"]
            return
        time.sleep(2)
    raise TimeoutError("Container job timed out")


if __name__ == "__main__":
    main()
