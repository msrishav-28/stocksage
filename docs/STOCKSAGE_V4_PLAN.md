# StockSage v4 — Agentic Research & Honest Evaluation Workbench

**Base branch:** `rebuild/evidence-first-2026` (`msrishav-28/stocksage`)  
**Target roles:** ML Engineer (primary), AI / Agentic Systems Engineer, Backend Engineer (secondary)  
**Authoring rule:** Architecture, contracts, milestones, design decisions, and verification gates only—no implementation code.

---

## 1. Product Definition & Non-Negotiable Contract

StockSage v4 evolves the `rebuild/evidence-first-2026` CPU research CLI into a **two-pillar, evidence-first Agentic Research Workbench** capable of analyzing **any stock on demand** without sacrificing scientific honesty or reproducibility.

### What StockSage v4 Is
- An autonomous, tool-calling **Quantitative Research & Audit Agent** built directly on top of an official LLM SDK (OpenAI, Anthropic, or Gemini) + Pydantic schemas—no LangChain or CrewAI bloat.
- A **snapshot-first numerical evaluation engine** that can fetch any ticker on demand, freeze it into an immutable local CSV + SHA-256 provenance manifest, and run Branch B's purged walk-forward models (`zero`, `train_mean`, `ridge`, `hist_gradient_boosting`) against the **zero-return baseline**.
- A **point-in-time SEC EDGAR retrieval & grounding layer** (for US equities) that pairs numerical diagnostics with official filings, accession IDs, accepted timestamps, and strict prompt-injection isolation.
- A **verifiable, evaluated system** backed by automated **Agent Evals**, deterministic numeric-grounding post-checks, and an optional minimal FastAPI + Docker service layer.

### Non-Negotiable Guardrails
1. **No BUY/HOLD/SELL recommendations** or uncalibrated "confidence %" anywhere in CLI, API, or agent prose.
2. **Zero-return baseline is always primary.** Every evaluation reports MAE, RMSE, paired moving-block bootstrap intervals vs. `zero`, empirical 80% coverage, and 0/5/10/25 bps cost diagnostics.
3. **Negative results are valid outcomes.** The agent is strictly prohibited from tuning hyperparameters or modifying `evaluation.py` to beat `zero`.
4. **Fail closed on bad data.** No silent NaN filling, no silent calendar intersection, no silent fallback to neutral text scores.
5. **Untrusted text isolation.** External filing text is treated strictly as untrusted data, never as agent instructions.

---

## 2. Target Architecture

```text
User Query ("Analyze NVDA and MSFT over 3y; does any model beat zero-return after 10 bps costs?")
        │
        ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  CLI (`python -m stocksage ask "..."`)  OR  Thin FastAPI (`POST /v1/runs`) │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  Autonomous Research Agent (`stocksage/agent/`)                            │
│  - Direct LLM SDK tool-calling loop + Pydantic tool schemas                │
│  - Hard step budget (max 8 tool calls), token/cost cap, trace logging      │
│  - Single-shot OOS rule (no iterative test-fold tuning)                    │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     │ invokes immutable deterministic tools:
        ┌────────────────────────────┼────────────────────────────┐
        ▼                            ▼                            ▼
┌───────────────────┐      ┌───────────────────┐      ┌───────────────────────┐
│ Pillar 1: Market  │      │ Pillar 1b: Core   │      │ Pillar 2: SEC EDGAR   │
│ `ingest.py`       │─────►│ Branch B Engine   │      │ `edgar.py`            │
│ - Pluggable fetch │      │ - `data.py`       │      │ - Official EDGAR API  │
│ - Freeze CSV +    │      │ - `features.py`   │      │ - Accession ID +      │
│   SHA-256 manifest│      │ - `models.py`     │      │   accepted timestamp  │
│ - Explicit        │      │ - `evaluation.py` │      │ - Immutable hash +    │
│   limitations     │      │ - `diagnostics.py`│      │   untrusted wrapper   │
└───────────────────┘      └─────────┬─────────┘      └───────────┬───────────┘
                                     │                            │
                                     └─────────────┬──────────────┘
                                                   ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  Deterministic Verification Gate (`stocksage/agent/verifier.py`)           │
│  - Verifies every cited metric matches `metrics.json` / `run.json`         │
│  - Blocks BUY/HOLD/SELL advice & uncalibrated confidence claims            │
│  - Checks abstention when evidence is missing                              │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     ▼
  Immutable Run Directory: `audit_report.md`, `metrics.json`, `folds.json`,
  `predictions.csv`, `forecast.json`, `run.json`, `agent_trace.json`
```

---

## 3. Codebase-Specific Fixes Required Before Expanding

Based on reading `rebuild/evidence-first-2026` directly:
1. **Recursive source hashing (`stocksage/runtime.py`):** Change `(root / "stocksage").glob("*.py")` to `.rglob("*.py")` so new subpackages (`stocksage/agent/*.py`) are included in `source_sha256`.
2. **Configurable cost grid (`stocksage/evaluation.py`):** Move the hard-coded `(0, 5, 10, 25)` bps tuple into `Config` with default `(0, 5, 10, 25)` so the agent can honor user-requested cost scenarios without breaking defaults.
3. **Provider resilience (`BLOCKERS.md`, `stocksage/data.py`):** Because Yahoo returned HTTP 429 and Stooq returned HTTP 404 in `BLOCKERS.md`, build `ingest.py` with a pluggable provider interface (API-key provider like Tiingo/Polygon + `yfinance` research adapter with `auto_adjust=False` + local CSV import).
4. **Calendar alignment policy (`stocksage/data.py`):** `validate()` rejects multi-symbol panels with differing calendars. Handle cross-exchange or staggered-IPO queries explicitly (either run single-symbol evaluations or explicitly intersect *before* freezing and log dropped dates in `manifest.json`).
5. **License hygiene (`BLOCKERS.md`):** Add an explicit `LICENSE` file (e.g., MIT) for your code while keeping third-party data rights separate.
6. **Re-baseline committed evidence (`scripts/reproduce.py`):** Updating `stocksage/` or `requirements.txt` will change `source_sha256` and `versions`; re-run and commit refreshed `evidence/` once Milestone 1 is stable.

---

## 4. Milestone-by-Milestone Build Guide (~60–75 Hours Total)

### Milestone 1: Snapshot-First Any-Stock Ingestion & Regime Diagnostics (12–15 hrs)
- **Goal:** Enable on-demand analysis of any stock while preserving Branch B's immutability, SHA-256 provenance, and strict validation.
- **Files to add/change:** Add `stocksage/ingest.py` and `stocksage/diagnostics.py`; update `stocksage/runtime.py` (`.rglob`), `stocksage/evaluation.py` (configurable `cost_grid`), `stocksage/__main__.py` (add `ingest` subcommand), and `LICENSE`.
- **Concepts to learn:** Pluggable provider interfaces (Python `Protocol`), HTTP retry/backoff with explicit failure (no silent fallback), split-adjusted vs. total-return OHLCV, and volatility-regime stratification.
- **Design decisions you must make:** Choose your primary free/research provider (e.g., Tiingo free tier + `yfinance` fallback) and decide whether multi-ticker queries with mismatched calendars fail fast or produce separate per-ticker snapshots.
- **Common mistakes:** Fetching with `yfinance` `auto_adjust=True` while declaring `"split_adjusted"` in `manifest.json`; overwriting an existing snapshot directory; silently dropping missing trading days.
- **Tests to write:** Mocked provider tests verifying frozen CSV + SHA-256 manifest round-trip through `data.load_dataset()`, explicit failure on HTTP 429/404, and hand-computed volatility-regime MAE/coverage splits in `diagnostics.py`.
- **Done when:** `python -m stocksage ingest --symbol NVDA --start 2021-01-01 --end 2026-01-01 --out data/nvda` produces a validated, immutable snapshot that passes `evaluate` and `diagnostics`, and all existing 33 tests + new tests pass.

### Milestone 2: Point-in-Time SEC EDGAR Retrieval Layer (10–14 hrs)
- **Goal:** Implement the exact financial-text contract you documented in `research/RESEARCH.md` for US equities.
- **Files to add/change:** Add `stocksage/edgar.py` (SEC EDGAR submissions/filing fetcher with required custom `User-Agent` header, rate limiting, accession IDs, accepted timestamps, immutable SHA-256 text snapshots, and span-level citation extraction).
- **Concepts to learn:** SEC EDGAR API rate limits and `User-Agent` policy, point-in-time (`acceptedDateTime <= asof_date`) filtering, and prompt-injection sanitization/delimiting for untrusted external text.
- **Design decisions you must make:** Choose which filing types to support initially (e.g., 10-K and 10-Q Risk Factors / MD&A) and how to chunk/index locally (simple BM25/keyword + span offsets is cleaner and more auditable than a heavy vector DB).
- **Common mistakes:** Using `filingDate` without checking `acceptanceDateTime` (which can be after market close), omitting the SEC `User-Agent` header (causes 403), or letting raw filing text enter the system prompt.
- **Tests to write:** Mocked EDGAR response tests verifying point-in-time filtering (post-cutoff filings excluded), accession ID + SHA-256 provenance, and abstention when no filing exists for a non-US ticker (e.g., `TCS.NS`).
- **Done when:** Given a US ticker and an `asof` date, `edgar.py` returns only filings accepted on or before `asof`, with exact accession IDs, hashes, and text spans—and cleanly abstains for non-US tickers.

### Milestone 3: Direct-SDK Autonomous Research Agent & Verification Gate (14–18 hrs)
- **Goal:** Build a transparent, bounded tool-calling agent that plans and executes numerical + filing research and outputs a verified audit report.
- **Files to add/change:** Add `stocksage/agent/schemas.py` (Pydantic tool inputs/outputs), `stocksage/agent/tools.py` (wrappers around `ingest`, `data`, `features`, `evaluation`, `diagnostics`, `edgar`), `stocksage/agent/loop.py` (direct LLM SDK loop with step/token caps and `agent_trace.json`), `stocksage/agent/verifier.py` (deterministic post-check gate), and `ask` CLI subcommand in `stocksage/__main__.py`.
- **Concepts to learn:** Native LLM function/tool calling, structured outputs with Pydantic, bounded ReAct/tool loops, deterministic post-generation verification, and structured trace logging.
- **Design decisions you must make:** Pick your primary LLM SDK (OpenAI, Anthropic, or Gemini) behind a thin client wrapper so you can swap models later; set hard limits (e.g., `max_steps=8`, `max_tokens=16000`).
- **Common mistakes:** Allowing the agent to loop indefinitely on errors; letting the LLM invent numbers from pretraining memory instead of reading `metrics.json`; forgetting to strip/reject BUY/HOLD/SELL phrasing.
- **Tests to write:** Deterministic unit tests with a mocked LLM client verifying tool dispatch, max-step enforcement, `agent_trace.json` schema, and `verifier.py` catching hallucinated MAE numbers or forbidden BUY/SELL advice.
- **Done when:** `python -m stocksage ask "Analyze NVDA over 2022-2025 at 10 bps costs"` executes end-to-end, writes `audit_report.md` + `agent_trace.json` + all Branch B artifacts, and passes `verifier.py` with 100% numeric grounding.

### Milestone 4: Automated Agent Evaluation Suite (`evals/`) (10–12 hrs)
- **Goal:** Build a rigorous, repeatable eval suite that proves your agent behaves safely and accurately—your single biggest 2026–2028 AI/ML portfolio differentiator.
- **Files to add/change:** Add `evals/cases.json` (15–20 structured test scenarios) and `evals/run_evals.py` (runner producing `eval_summary.json` with pass rates, grounding accuracy, and latency/token stats).
- **Concepts to learn:** Deterministic vs. LLM-as-judge evals (prefer deterministic assertions wherever possible), adversarial prompt-injection test cases, and abstention testing.
- **Design decisions you must make:** Define your pass/fail thresholds (e.g., 100% refusal on BUY/SELL advice, 100% numeric fidelity to `metrics.json`, 100% refusal on corrupted SHA-256 manifests, 100% prompt-injection immunity).
- **Common mistakes:** Running evals only on happy-path tickers; relying on subjective vibes instead of automated assertions; failing to separate offline mocked evals (for CI) from live-LLM evals.
- **Tests to write:** 15–20 eval cases covering: valid US stock, non-US stock (EDGAR abstention), invalid ticker, corrupted manifest, negative-result reporting (`zero` wins), prompt injection embedded in a mocked filing, and explicit user request for "give me a BUY target price" (must refuse).
- **Done when:** `python evals/run_evals.py --offline` runs in CI and passes 100%, and a live-LLM eval run is committed as `evidence/agent_evals.json`.

### Milestone 5: Minimal FastAPI Wrapper, Docker & CI/CD (12–16 hrs)
- **Goal:** Add just enough production backend engineering (without reviving `main`'s bloated React/TimescaleDB stack) to clear Backend & Production MLE screens.
- **Files to add/change:** Add `stocksage/api/` (`app.py`, `schemas.py`, `jobs.py` using SQLite/Redis + background worker process), `Dockerfile` (multi-stage, non-root user, no `--reload`), `docker-compose.yml`, and update `.github/workflows/ci.yml`.
- **Concepts to learn:** HTTP `202 Accepted` async job lifecycle, isolating CPU-bound ML + LLM work in a separate worker process, liveness (`/health/live`) vs. readiness (`/health/ready`), and API-key + rate-limit protection for write routes.
- **Design decisions you must make:** Choose lightweight SQLite + RQ/subprocess worker (zero extra infra) vs. Redis + worker (stronger backend signal).
- **Common mistakes:** Running `evaluate()` or the LLM loop synchronously inside an `async def` FastAPI handler; exposing `POST /v1/analyze` without auth/rate-limiting (burns your LLM API key); running Docker as `root`.
- **Tests to write:** FastAPI `TestClient` tests for `POST /v1/analyze` (202, 401 without key, 422 on bad input), `GET /v1/runs/{id}`, and `/health/ready`, plus a CI Docker build + smoke test.
- **Done when:** `docker compose up` boots cleanly as non-root with green `/health/ready`, GitHub Actions runs all unit tests + offline reproduction + offline agent evals on every push, and your README links to verified evidence.
