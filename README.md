# StockSage

[Explore V5](docs/V5.md) | [Contribute](CONTRIBUTING.md) | [Optional Docker setup](docs/DOCKER.md) | [MIT license](LICENSE)

The MIT license covers StockSage code. Market prices, articles, filings and third-party services remain subject to their respective terms.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=black)
![React](https://img.shields.io/badge/React-19-20232A?logo=react)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white)
![Vite](https://img.shields.io/badge/Vite-646CFF?logo=vite&logoColor=white)

StockSage asks a simple question. Can a model predict a stock’s next open-to-close return more accurately than a forecast of zero?

Run a historical comparison, inspect the days a model missed, and see how trading costs change simulated returns. Each completed run includes a downloadable report and the measurements behind it. StockSage provides research only and does not place trades.

## What did the models find?

Across [ten US funds over ten years](docs/BENCHMARK_REPORT.md), the training average edged out zero by about 0.09 basis points in average error. The uncertainty interval included zero. Explore the synthetic benchmark from the sign-in screen to see how to read these comparisons.

## Run your first analysis

**Already installed on Windows?** Double-click **Start StockSage.cmd**, leave the terminal open and visit [the local workspace](http://127.0.0.1:8000). On first launch, create your account in the terminal. Sign in, keep **Synthetic sample** selected and click **Run analysis**. This example needs no market account or AI key.

**Fresh checkout?** Follow the [developer setup](docs/DEVELOPMENT.md) to install Python dependencies and build the web app first.

```mermaid
flowchart LR
    A[New analysis] --> B{Data source}
    B -->|Offline| C[Simulated sessions]
    B -->|Market| D[Tickers and dates]
    C --> E[Freeze and validate data]
    D --> E
    E --> F[Compare four forecasts]
    F --> G[Check evidence]
    G -->|Verified| H[Explore charts and download report]
    G -->|Failed| I[Show failure and withhold report]
```

## What a result looks like

In the [archived Apple experiment](evidence/v4/aapl/metrics.json), the zero forecast had the smallest average absolute error across 227 held-out sessions. The gap to the training mean was small. These observations apply to this historical sample.

| Forecast | Mean absolute error |
|---|---:|
| Zero return | 0.679% |
| Training mean | 0.683% |
| Ridge regression | 0.723% |
| Gradient boosting | 0.749% |

Lower error means a closer prediction. Profitability is a separate calculation. The [user guide](docs/USER_GUIDE.md) explains how to compare both.

## Documentation

| I want to… | Start here |
|---|---|
| Run a study, read charts or troubleshoot a failure | [User guide](docs/USER_GUIDE.md) |
| Set up a checkout, trace a request or use the API | [Developer guide](docs/DEVELOPMENT.md) |
| Manage accounts, providers, monitoring and backups | [Operations](docs/OPERATIONS.md) |
| Reproduce the reference runs or check release limitations | [Verification and release notes](docs/RELEASE.md) |

The current setup runs on a single private host. Live AI, SEC access, keyed data providers and hosted deployment still need validation. Keep stored research private and check provider terms before sharing market data.
