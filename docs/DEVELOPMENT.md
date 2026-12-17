# StockSage developer guide

[User guide](USER_GUIDE.md) · [Operations](OPERATIONS.md) · [Release checks](RELEASE.md)

## Start a clean checkout

See the [V5 changes](V5.md) for public routes, retry behavior and calibration methods.

Use Python 3.12, Node 26 and npm from the repository root. The web app and Python service share one origin in the built configuration. The default example runs locally without API keys or Docker.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements-dev.txt -e .
npm.cmd ci --prefix web
npm.cmd --prefix web run build
.venv/Scripts/python -m stocksage.api.admin local
```

### Linux or macOS shell

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.txt -e .
npm ci --prefix web
npm --prefix web run build
python -m stocksage.api.admin local
```

Create the first local account at the terminal prompt. Open [the workspace](http://127.0.0.1:8000) and [check readiness](http://127.0.0.1:8000/health/ready). The expected response is `{"status":"ready"}`. For the remaining Python commands, activate the environment or use its Python executable directly.

## Architecture

```mermaid
flowchart LR
    UI[React and TypeScript] --> API[FastAPI]
    Client[Service client] --> API
    API --> DB[(SQLite)]
    Worker[Worker] -->|Claim queued job| DB
    Worker --> Child[Isolated Python process]
    CLI[Command line] --> Agent[Research workflow]
    Child --> Agent
    Agent --> Prices[Market snapshot]
    Prices --> Models[Walk-forward evaluation]
    Models --> Checks[Report verifier]
    Agent -->|Optional| SEC[SEC filing snapshot]
    SEC --> Checks
    Checks --> Files[(Run files)]
    Child -->|Status and hashes| DB
    API -->|Check ownership and file hash| Files
    Monitor[Local monitor] --> API
```

| Change | Entry points | Regression checks |
|---|---|---|
| Form, history, charts and downloads | [App](../web/App.tsx), [NewRun](../web/NewRun.tsx), [Report](../web/Report.tsx), [Series](../web/Series.tsx) | [Browser component tests](../web/App.test.tsx) |
| Session, ownership or job state | [Routes](../stocksage/api/app.py), [store](../stocksage/api/store.py), [worker](../stocksage/api/jobs.py) | [API tests](../tests/test_api.py) |
| Provider or input format | [Adapters](../stocksage/ingest.py), [validation](../stocksage/data.py) | [Ingestion tests](../tests/test_ingest_diagnostics.py) |
| Forecasts and scoring | [Features](../stocksage/features.py), [models](../stocksage/models.py), [evaluation](../stocksage/evaluation.py), [diagnostics](../stocksage/diagnostics.py) | [Feature tests](../tests/test_data_features.py), [evaluation tests](../tests/test_evaluation.py) |
| Report grounding | [Workflow](../stocksage/agent/loop.py), [verifier](../stocksage/agent/verifier.py), [filings](../stocksage/edgar.py) | [Agent tests](../tests/test_agent_verifier.py), [SEC tests](../tests/test_edgar.py) |

## Submit an API request

The browser uses an HTTP-only session cookie. For a separate service client, configure the optional service key as described in [Operations](OPERATIONS.md). The example reads the key from the environment without printing it. Use an isolated local service for testing.

```python
import os
import time

import httpx

with httpx.Client(
    base_url="http://127.0.0.1:8000",
    headers={"X-API-Key": os.environ["STOCKSAGE_API_KEY"]},
    timeout=15,
) as client:
    request = {"provider": "synthetic", "query": "Compare forecast errors", "cost_bps": 10}
    created = client.post("/v1/analyze", json=request).raise_for_status().json()
    path = f"/v1/runs/{created['run_id']}"
    for _ in range(60):
        run = client.get(path).raise_for_status().json()
        if run["status"] == "FAILED":
            raise RuntimeError(run["error"])
        if run["status"] == "COMPLETED":
            print(run["structured_report"]["executive_finding"])
            break
        time.sleep(3)
    else:
        raise TimeoutError(f"Check the existing job at {path} before retrying")
```

```mermaid
stateDiagram-v2
    [*] --> QUEUED : HTTP 202
    QUEUED --> RUNNING : Worker claims job
    QUEUED --> FAILED : Pending job restored
    RUNNING --> COMPLETED : Verification passes
    RUNNING --> FAILED : Error or interrupted worker
    COMPLETED --> [*]
    FAILED --> [*]
```

| Endpoint | Behavior |
|---|---|
| POST `/v1/login`, GET `/v1/me`, POST `/v1/logout` | Create a browser session, inspect enabled capabilities or revoke the session. |
| POST `/v1/analyze` | Accept an [analysis request](../stocksage/api/schemas.py) and return a run ID. |
| GET `/v1/runs`, GET `/v1/runs/{id}` | List recent runs or read the current state and verified results. |
| GET `/v1/runs/{id}/series?symbol=SYN0&model=ridge` | Read up to 500 observations ordered by predicted session. Check the truncated flag. |
| GET `/v1/runs/{id}/files/{name}` | Download a file listed in the completed run’s artifacts array. |

Handle 401 by authenticating again. A missing or inaccessible run returns 404. Correct invalid input on 422. Back off on 429. On 503 inspect worker health or the reported integrity failure. Never retry a submission blindly after a client timeout.

## Numerical invariants

1. Validate source metadata and the CSV hash before feature generation. The CSV header is `date,symbol,open,high,low,close,volume`. Use ISO session dates, positive prices and nonnegative volume. A panel has at most 20 symbols and 100,000 rows. The web service caps requests at five symbols.
2. Form features from each ticker’s history. The label is the next session’s close divided by its open, minus one. The last feature row has no mature target.
3. Split by date. The default minimum of 280 sessions covers 20 warm-up sessions, 252 training sessions, one purged boundary, five embargo sessions, one test observation and its following session. Each full test block covers 63 sessions.
4. Keep the four predeclared models and the same holdout. Compare paired absolute errors against zero by resampling blocks of session averages. Split volatility only after prediction. Observations at the median belong to the lower group.
5. Verify the structured report against stored evidence. A failed repair leaves the run unpublished. Keep raw filing text out of model instructions.

## CLI

Use fresh output directories for every run. No provider fallback occurs.

```sh
python -m stocksage ask "Compare models after 20 bps" --offline --out runs/demo
python -m stocksage ingest --symbol AAPL --start 2022-01-01 --end 2024-12-31 --out runs/prices
python -m stocksage validate --csv runs/prices/prices.csv --manifest runs/prices/manifest.json
python -m stocksage evaluate --csv runs/prices/prices.csv --manifest runs/prices/manifest.json --cost-bps 20 --out runs/experiment
python -m stocksage ask "Compare historical error at 20 bps" --offline --provider local_csv --csv runs/prices/prices.csv --manifest runs/prices/manifest.json --symbol AAPL --start 2022-01-01 --end 2024-12-31 --out runs/report
```

Repeat --symbol to request a panel. An explicit --align-calendar permits intersection and records the dropped date count. Local imports require a matching manifest and CSV. Evaluation writes diagnostics automatically. Without --offline the ask command uses the configured AI service. Use --filings only for a single stock. Standalone retrieval uses `python -m stocksage filings --symbol AAPL --asof 2024-12-31 --out runs/filings` after approval.

## Validate a change

Run the [release checks](RELEASE.md). After editing React components, rebuild the web assets before running the service smoke test. The smoke test launches its own processes on port 8000, so stop the local launcher first.

Source changes intentionally change the fingerprint checked by [the replay script](../scripts/reproduce.py). Investigate numerical differences before creating a new baseline. Keep prior evidence available, generate into a fresh directory, and verify a second run against the proposed baseline. Never commit provider credentials, private state or downloaded market CSVs.
