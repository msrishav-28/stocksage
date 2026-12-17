# Using StockSage

[Project overview](../README.md) · [Account and service help](OPERATIONS.md)

## Explore without an account

On the sign-in screen select **Explore synthetic benchmark**. Choose a model and symbol, inspect a time window and compare the error with zero. These simulated results are fixed. Sign in to create a private report or download files.

For recent daily data, choose **Compare SPY, QQQ and IWM** in a new analysis. Check the dates and cost before submitting. For news, enter a single market ticker and enable **Include news, headline sentiment, fundamentals and macro data**. This contacts external sources. A missing section indicates unavailable or ineligible data. A neutral headline can reflect uncertain wording. See [V5](V5.md) for limits.

## Sign in and run the offline example

1. On an installed Windows computer, double-click **Start StockSage.cmd**. If the launcher reports missing files, use the [installation guide](DEVELOPMENT.md).
2. The first time the app runs, enter a username and a passphrase of at least 15 characters in the terminal. Use letters, digits, dots, underscores or hyphens in the username. The terminal hides the passphrase as you type. Enter it twice.
3. Keep that window open. Visit [StockSage](http://127.0.0.1:8000) and sign in. If someone else runs the service, ask that person for an account.
4. Leave **Data source** set to **Synthetic sample**. Click **Run analysis**. This example uses 300 simulated sessions for SYN0. The results illustrate how to use the app.
5. When the report opens, read the finding. Open **Daily returns**, choose **Zero return** under **Forecast model**, and move the session slider with the arrow keys. The forecast stays at zero while the actual return changes.

## Try a company

Click **New analysis**. Select **yfinance**, enter **AAPL**, choose 1 January 2022 through 31 December 2024 and set **Cost per side** to **20**. Leave optional services off and click **Run analysis**. This request sends the ticker and dates to an external provider. A later download can differ if the provider revises its data.

For several stocks, enter up to five distinct tickers separated by commas. Each needs enough overlapping trading history. The default evaluation requires at least 280 common sessions. A wider range gives you more days to assess performance.

```mermaid
flowchart TD
    A[Compare several tickers] --> B{Same trading dates?}
    B -->|Yes| C[Evaluate the full panel]
    B -->|No| D{Need every available date?}
    D -->|Yes| E[Run each ticker separately]
    D -->|No| F[Select shared trading dates]
    F --> G{At least 280 common sessions?}
    G -->|Yes| H[Evaluate shared dates only]
    G -->|No| I[Extend the date range]
```

Shared dates can exclude observations. The run metadata records the number of dates dropped. Markets in different time zones can close at different times on the same date.

## Read a report

| Question | Where to look | How to interpret it |
|---|---|---|
| Which forecast was closest? | **Historical forecast quality** | Select mean absolute error. Smaller is better. Root mean squared error gives larger misses more weight. |
| Did the result change on turbulent days? | **Volatility** | Compare lower and higher volatility. These groups describe the test observations after evaluation. An empty group has no score. |
| How often did the predicted range include the result? | **Measure** | An 80% interval aims to contain the observed return on about eight days out of ten. Observed coverage can differ. |
| How clear is the difference? | **Uncertainty in the overall comparison** | A negative error difference favors the model. If the interval spans zero, the comparison is compatible with either side winning. |
| Where did a forecast miss? | **Daily returns** | Pick the ticker and model. The slider shows actual and predicted returns for up to 500 recent test sessions. Each date is the day being predicted. |
| What did trading costs change? | **Simulated returns after costs** | Change the cost selector. This changes the simulated trading result while keeping the original forecasts fixed. |

One basis point is 0.01%. At 20 basis points per side, the simulation charges 0.20% on entry and 0.20% on exit. It takes a position only when the forecast exceeds the combined cost. Cash stays idle otherwise. The simulation omits actual execution, liquidity constraints, dividends and taxes.

## Check the evidence

Open **Evidence & limitations** to inspect sources and missing evidence. Under **Downloads**, start with **audit_report.md** for a readable summary. Use **metrics.json** for scores, **predictions.csv** for individual observations, and **run.json** for source and configuration details.

Optional SEC retrieval covers one company per request. A date cutoff includes the entire UTC day, potentially including filings after the market closed. Historical prices can include later corrections. A filing citation identifies an excerpt and does not establish a cause for a price movement.

If enabled, AI research sends your question and research context to the AI provider and may incur charges. Keep private account details and personal information out of questions. The app stores the question with the run. It does not need brokerage credentials.

## Find a run or resolve a problem

The history list shows your 50 most recent runs. On a small screen, open **History**. Select a run to reopen it. Signing out leaves the saved results on the host.

| Symptom | What to do |
|---|---|
| The local page will not open | Check that the launcher is still running. After an abrupt stop, wait 30 seconds before restarting. |
| A provider returned no data | Verify the ticker and dates. For a rate limit, wait before retrying. |
| The worker is unavailable | Ask the operator to check [service health](OPERATIONS.md). Look in history before submitting again. |
| Verification failed | No verified report is available. Record the run ID if available and ask the operator to inspect the failure. |
| The session expired | Sign in again and check history. |

Wait for running work to finish, sign out, then press Ctrl+C in the launcher window if you started the service yourself.
