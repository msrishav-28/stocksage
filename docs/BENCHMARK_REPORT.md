# Ten US funds over ten years

The training average had the lowest mean absolute error. Its lead over zero was about 0.09 basis points, and the paired interval included zero. This study gives little reason to prefer the more complex models for average error on this panel.

## Study design

The fixed panel includes SPY and nine long-running US sector funds selected before downloading this study. It covers 1 January 2016 through 31 December 2025. There were 25,140 daily records, 2,514 common dates and no dates discarded for calendar alignment. Each model produced 22,350 held-out next-session open-to-close predictions. Adaptive coverage uses 22,050 observations after per-symbol warmup.

| Model | Mean absolute error | 95% interval for error difference vs zero in basis points | Adaptive coverage | Adaptive interval score |
|---|---:|---:|---:|---:|
| cross_sectional_ridge | 0.72855% | -0.113 to 0.090 | 80.06% | 0.036477 |
| hist_gradient_boosting | 0.73634% | 0.266 to 1.311 | 80.06% | 0.036904 |
| ridge | 0.73038% | -0.091 to 0.415 | 80.07% | 0.036451 |
| train_mean | 0.72782% | -0.172 to 0.017 | 80.07% | 0.036429 |
| zero | 0.72872% | 0.000 to 0.000 | 80.06% | 0.036381 |

One basis point is 0.01 percentage points. Negative error differences favor the candidate. The interval score uses fractional returns and rewards tighter ranges that still contain outcomes. The model selection diagnostic returned zero below-median outcomes in 70 overlapping splits. That result does not establish zero overfitting risk.

## Reproduction

```sh
python -m stocksage ingest --provider yfinance --symbol SPY --symbol XLB --symbol XLE --symbol XLF --symbol XLI --symbol XLK --symbol XLP --symbol XLU --symbol XLV --symbol XLY --start 2016-01-01 --end 2025-12-31 --out runs/us-panel
python -m stocksage evaluate --cross-sectional --csv runs/us-panel/prices.csv --manifest runs/us-panel/manifest.json --out runs/us-panel-results
```

- Input SHA-256 `6a488f6786ea2ffcec4b5360590733ffca8fe295f602f05db05397ac473d283c`
- Source SHA-256 `0af9e9956519c1728af893297b6f5b57b2f6e6baf22a2b71e0ad5cdc3f178c2a`
- Retrieved at `2026-12-17T05:14:31.366466+00:00`

Only aggregates are published. The provider may revise split-adjusted history. The panel favors funds that survived the entire period, contains overlapping exposures and omits newer sectors. The same-day inputs assume synchronized closes. Forecast error alone says nothing about executable profits. No historical news or revised fundamentals were used for training.

A separate international check used RELIANCE.NS over 751 sessions ending 16 December 2026. Four eligible headlines and one US rate observation were available. SEC fundamentals were marked unsupported. This checks source handling only. The ticker does not form part of the US comparison.
