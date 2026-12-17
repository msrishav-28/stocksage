# StockSage release verification

See [V5 scope and verification](V5.md) for current behavior. Use the commands below on main.

## Archived V4 checks

The [V4 evidence](../evidence/v4/) preserves the earlier release. Earlier reports outside that folder describe V3. The recorded Git IDs refer to the original local history, which predates publication. Use the source fingerprint in each run manifest and the replay commands below to verify the published code.

```mermaid
flowchart LR
    A[Install pinned Python packages and locked web packages] --> B[Lint and type checks]
    B --> C[Web tests and build]
    C --> D[Python tests and offline agent cases]
    D --> E[Compare synthetic replay with saved evidence]
    E --> F[Start server and worker for smoke test]
```

The [CI workflow](../.github/workflows/ci.yml) stops on a failed check. The public sample replay and interactive browser checks run separately.

## Checked on Windows with Python 3.12.11 and Node 26.15

| Check | Outcome |
|---|---|
| Original source | 33 tests passed. Numerical replays matched at the original comparison tolerances. The original Linux and Windows input and source hashes differed. Normalizing line endings and path separators explained the source difference and the Apple input difference. The original synthetic input still differed. |
| Python release | 71 tests passed. Ruff lint and formatting passed. mypy checked 24 application, evaluation and script files. |
| Research scenarios | All 18 offline cases passed. These reuse named research tests from the Python suite. The grounding score covers five selected test cases. No paid calls were used. |
| Browser build | TypeScript, Vite production build, ESLint and five Vitest tests passed. |
| Real browser | Headless Chrome signed into an isolated account, submitted a synthetic run, changed settings, inspected chart values with arrow keys, downloaded a report and signed out. Checked horizontal fit at 320, 375, 768, 980 and 1440 pixels. A second analysis used public AAPL data from the 375-pixel layout. |
| Public data | AAPL, 2022 through 2024, returned 753 sessions. Local CSV import and a 20-basis-point cost scenario produced an audit report. This period favored training mean on average absolute error. Market prices were kept out of Git. |
| Reference evidence | Two complete V4 executions matched source and input hashes, configuration, versions, model settings, predictions, metrics, folds, volatility groups, cost diagnostics and forecasts for synthetic and pinned historical Apple samples. The synthetic replay passed again from a clean Git export. Run times and generation dates are expected to differ. |
| Access and failure checks | Invalid login, expired session, logout, request origin, service key, queue availability, ownership, rate limit, invalid input, advice refusal, interrupted worker and modified artifact checks passed. |
| Recovery | The backup test restored a completed run to a new directory, required a new sign-in, invalidated readiness until a new worker and rejected damaged evidence. The standalone smoke script started a real API and worker with disposable state and downloaded a completed report. |
| Filings and AI | Offline tests checked exact acceptance cutoffs, altered source text, malicious excerpt text, unsupported claims, malformed responses, tool and token budgets, advice and report repair. A non-US filing request abstained without a network call. |

## Repeat the checks

Activate the virtual environment in the project root. Build web assets before the smoke test and keep port 8000 free. Use an unused output path each time.

```sh
ruff check stocksage scripts tests evals
ruff format --check stocksage scripts tests evals
mypy stocksage scripts evals
npm --prefix web run lint
npm --prefix web test
npm --prefix web run build
python -m unittest discover -s tests -v
python evals/run_evals.py --offline --out runs/check-evals.json
python scripts/reproduce.py --out runs/check-offline --offline --verify evidence/v5
python scripts/smoke.py
```

For a fresh study including the public pinned sample, run `python scripts/reproduce.py --out runs/check-all`. Replay V4 only from the archived source revision f239aa5. The network is required. The original tests, historical results and synthetic checks cannot establish future market performance.

## Open release conditions

- No real SEC contact, keyed market provider or AI credentials were used. Validate them only after authorization, with provider permission and a spending ceiling. The optional live evaluation runner adds three paid probes to the offline cases.
- The verified reporting agent uses a fixed tool sequence and a constrained selection of supported findings. It does not provide free-form investment analysis. SEC excerpts use heading searches that may find an index or opening section. Date cutoffs use UTC. The current ticker map may miss historical changes.
- The server is designed for one private host and one worker. The local operator manages accounts. Production capacity, failure under sustained load, external alert delivery, scheduled off-host backups and production recovery time remain unverified.
- Check the [current CI runs](https://github.com/msrishav-28/stocksage/actions) for Linux and container status. The Linux service template and cloud deployment remain unverified.
- Local verification used a disposable account. The owner creates the first permanent account during [initial setup](USER_GUIDE.md).
