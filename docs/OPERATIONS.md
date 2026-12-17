# StockSage V4 operations

[Developer setup and CLI](DEVELOPMENT.md) · [User guide](USER_GUIDE.md) · [Release checks](RELEASE.md)

## Run the private service

Follow the [checkout instructions](DEVELOPMENT.md) for installation. Run admin commands from the project root with the Python environment active.

The launcher starts the API, one worker, and a local monitor. The API serves the built browser files on loopback port 8000. Run additional commands with the virtual environment active. Create another account with `python -m stocksage.api.admin create-user`. There is no public registration or recovery email. No default account ships with the app.

## Access and storage

- The private storage root defaults to `state/`. Set STOCKSAGE_HOME to a dedicated absolute path outside the checkout for a service installation. Restrict the directory to the service account, use encrypted storage and exclude it from source control and public shares.
- SQLite stores usernames, Argon2 password hashes, hashed session identifiers, user requests, job status, integrity hashes and short-lived rate counters. The browser session lasts eight hours. Sign-out revokes it. State also contains source snapshots, filing texts, model results, reports and traces. History displays the latest 50 runs. Retention is indefinite until the owner approves an archival policy.
- Use the browser for individual accounts. An optional STOCKSAGE_API_KEY of at least 32 random characters authenticates a single separate service identity through the X-API-Key header. All clients using that key share its history. Never distribute it to browser users. Rotate only with approval. An API key change does not create a new service identity.
- Only liveness, readiness and static application resources are public. Browser writes require same-origin JSON and the X-StockSage header with value 1. POST /v1/analyze returns 202 and a run_id. Poll GET /v1/runs/{run_id} at three-second intervals. QUEUED and RUNNING are pending. COMPLETED releases verified files. FAILED returns an error code. Use GET /v1/runs for history and GET /v1/runs/{run_id}/files/{name} for a listed file.
- A minimal offline JSON request is `{"query":"Compare forecast errors","provider":"synthetic","cost_bps":10}`. Market requests include symbols, start and end. Optional flags are align_calendar, filings, context and use_llm. Use 1–5 distinct symbols, inclusive session dates up to 20 years apart, one symbol for filings, and 0–100 basis points per side. Submission is limited to 10 requests per minute per owner and 20 outstanding jobs across the host.
- Keep names, private portfolios, secrets and personal identifiers out of queries. The query is retained in the research record. Provider requests send symbols and dates. Enabling AI sends research inputs, derived results and citation metadata to OpenAI. The server does not forward raw SEC text to the model.

## External configuration

The application reads the process environment. The .env.example file is a reference only. Never commit filled values. Use the same approved configuration for API and worker processes.

| Variable | Purpose |
|---|---|
| MARKET_DATA_PROVIDER | CLI default yfinance. Other choices are tiingo, polygon, alpaca and local_csv. The browser defaults to simulated data. |
| APCA_API_KEY_ID, APCA_API_SECRET_KEY | Enable Alpaca IEX daily bars. Supply both variables to API and worker. |
| TIINGO_API_KEY, POLYGON_API_KEY | Enable the respective keyed provider. The Polygon adapter uses the Massive endpoint. |
| SEC_EDGAR_USER_AGENT | Approved contact in the format AppName/Version (contact address in parentheses). Check current SEC policy before live use. |
| LLM_PROVIDER, LLM_MODEL, LLM_API_KEY | Optional OpenAI integration. Specify openai and an approved, dated model ID supporting Responses function calls and input token counting. |
| STOCKSAGE_MAX_STEPS, STOCKSAGE_MAX_TOKENS | Positive integer limits. The ceilings are 8 research steps and 16,000 total model tokens per run. One report repair is allowed. These limits do not cap monthly spending. |
| STOCKSAGE_HOST | One exact allowed public host when approved. Do not use a wildcard. |

Live providers require separate approval for credentials, cost and data rights. Confirm provider-level billing limits before enabling a metered service. Never paste keys into chat or command history.

## Health and recovery

GET /health/live checks the HTTP process. GET /health/ready returns 503 when the database or worker heartbeat is unavailable. A 30-second lease prevents two active workers. A job has 600 seconds. On restart, interrupted jobs fail explicitly to avoid repeating paid work. Review failed jobs before resubmitting.

Run `python -m stocksage.api.admin check` to check readiness, recent failed jobs and disk space. The local monitor checks every minute after startup and records state changes in alerts.jsonl under the private storage root. Errors also go to the console. The low-space threshold is 1 GiB. The monitor cannot report a complete host outage. Before public use, connect an independent availability check and an approved on-call destination. Test a stopped worker, a failed job and recovery.

```mermaid
flowchart TD
    A[Pause submissions and drain jobs] --> B[Stop services]
    B --> C[Back up to a fresh directory]
    C --> D[Restore to separate storage]
    D --> E{Integrity checks pass?}
    E -->|No| F[Preserve original storage and investigate]
    E -->|Yes| G[Sign in and check a previous download]
    G --> H[Run an offline study before switching over]
```

For a backup, pause submissions, wait for pending work to finish and stop the services. Use a fresh destination on protected storage. On Windows the following PowerShell example restores into a separate location without touching the original.

```powershell
python -m stocksage.api.admin backup ../stocksage-backup-01
$env:STOCKSAGE_HOME = (Join-Path (Get-Location) "../stocksage-restore-01")
python -m stocksage.api.admin restore ../stocksage-backup-01
python -m stocksage.api.admin local
```

Prefer a recovery path outside the original state directory for operational use. Restore only trusted backups. The copy checks SQLite integrity and published artifact hashes. It drops active sessions and worker leases. Pending jobs in a restored copy are marked failed. Sign in again, open an old run, download a report and run a fresh simulation. Keep the previous storage root until verification succeeds. Backups contain sensitive data. Before hosting, schedule encrypted off-host backups, agree retention and practice a restore.

## Release and rollback

Run the [local checks](RELEASE.md). Use an immutable checkout per release and a separate storage directory. Deployment, DNS, credentials, shared services and spending each require explicit approval. The example service unit is preparation only.

For a future approved Linux installation, build the frontend and Python environment in /opt/stocksage/current, use a dedicated unprivileged stocksage account, and put the approved runtime environment in a restricted file outside the checkout. Configure the three instances in deploy/. Bind the server to loopback behind a TLS proxy. Preserve the original Host, replace incoming forwarded headers at the proxy and trust only that proxy. Restrict request size and concurrency at the edge, disable sensitive request logging and verify secure cookies. Check readiness and exercise one disposable account before opening traffic.

The proposed service layout places `deploy/stocksage@.service` in `/etc/systemd/system/` and the three files `api`, `worker` and `monitor` in `/etc/stocksage/`. The shared service configuration belongs in `/etc/stocksage/runtime`. The instances are `stocksage@worker`, `stocksage@api` and `stocksage@monitor`. Validate the unit and proxy in staging before opening traffic. See the [systemd command syntax](https://man7.org/linux/man-pages/man5/systemd.service.5.html) and [Uvicorn server settings](https://www.uvicorn.org/settings/).

On trouble, close ingress, drain jobs and preserve a backup. Point the service to the previous release and its compatible storage copy. Restart the three services and check readiness, ownership boundaries, historical downloads and an offline run before reopening traffic. Restoring an old database loses access to later records unless reconciled separately. Restoring source from Git does not recover account or run data.
