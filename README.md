# Stockr

A walk-forward machine-learning research pipeline for the S&P 500. It asks two questions and
answers them out of sample, with statistical tests instead of a single lucky split:

1. **Can ML predict the *direction* of the next 5 trading days?**
2. **Can ML forecast *volatility* over the next 21 days, and does that make a better portfolio?**

![equity curves](results-live/figures/equity_curves.png)

## Headline results (live data, out of sample, Jan 2005 to Nov 2026, after 5 bps costs)

58 features from Yahoo Finance (S&P 500, VIX, VIX3M, Treasury yields) and FRED (credit spreads,
yield curve), 44 walk-forward refits.

| | Result |
|---|---|
| Direction, 4 models | AUC 0.494 to 0.513. **No model beats a coin flip** at 95% confidence (block-bootstrap CIs all include 0.5). |
| Volatility, best ML model (ridge) | **R² = 21% vs. the RiskMetrics EWMA benchmark**, Diebold-Mariano p < 0.001. HAR-RV: 10%, p = 0.007 |
| Volatility targeting (HAR forecast, pre-registered) | **Sharpe 0.61 vs. 0.53** buy-and-hold, **max drawdown −42% vs. −57%**, slightly higher return (8.8% vs. 8.5% CAGR) |
| Direction timing (long/cash) | Sharpe 0.32, below buy-and-hold |

The takeaway is the textbook one, reproduced honestly: short-horizon direction is close to
unpredictable, but volatility clusters, so forecasting it and sizing positions to it cuts tail
risk without giving up return. The Sharpe improvement from volatility targeting is positive but
not statistically significant over 22 years (ΔSharpe +0.08, 95% CI [−0.07, +0.24]); the drawdown
reduction is the robust part. In the volatility model, VIX is now the most important feature.

Full tables: [`results-live/REPORT.md`](results-live/REPORT.md) (live data) and [`results/REPORT.md`](results/REPORT.md) (offline, reproducible from the bundled CSV)

## What makes this more than a notebook

**Data engineering** (`stockr/data/`)
- Pluggable sources: Yahoo Finance (S&P 500, VIX, VIX3M, 10y and 3m Treasury yields) and FRED
  (Baa credit spread, high-yield OAS, 10y-3m curve), with a local cache and incremental refresh.
- **Point-in-time alignment**: each macro value is shifted to its publication date before an
  as-of join, so the model never sees data before it was released.
- **Data-quality layer** that repairs zero/negative prices, OHLC inconsistencies, bad volume
  prints and duplicate dates, flags flat bars (pre-1983 data has no intraday range), and
  *keeps but logs* extreme moves like Oct 1987 and Mar 2020. Every run emits a quality report.

**Features** (`stockr/features/`): 41 price features (58 with macro sources), all scale-free:
multi-horizon and 12-1 momentum, moving-average gaps, drawdown, four volatility estimators
(close-to-close, EWMA, Parkinson, Garman-Klass with automatic fallback where no range exists),
volatility-of-volatility, downside semivolatility, skew/kurtosis, RSI/MACD/ATR, volume z-scores,
and macro: VIX z-score, variance risk premium, VIX term structure, yield curve, credit spreads.

**Leakage control**, the main reason most stock-prediction projects look better than they are:
- Labels are `NaN` (not 0) where the future is unknown.
- **Walk-forward**: refit every 6 months on an expanding window, training only on rows whose
  forward labels were fully realized before the first test day.
- **Purged K-fold CV with embargo** (López de Prado) for hyperparameter tuning *inside* each window.
- Feature set chosen per training window from training rows only (late-starting series like VIX3M
  join automatically once they have a year of history).
- Unit tests that *prove* no look-ahead: scramble all future prices and assert no past feature changes.

**Models** (`stockr/models/`): logistic regression, random forest, histogram gradient boosting
and XGBoost for direction; EWMA (RiskMetrics), HAR-RV (Corsi 2009), ridge, gradient boosting and
XGBoost for volatility. The volatility model used for trading (HAR) was fixed *before* looking at
results to avoid selection bias.

**Evaluation** (`stockr/evaluation/`)
- AUC, Brier vs. climatology, log loss; QLIKE and out-of-sample R² for volatility.
- **Stationary block bootstrap** (Politis & Romano) confidence intervals for AUC and Sharpe
  differences, since daily returns are autocorrelated and i.i.d. bootstraps understate uncertainty.
- **Diebold-Mariano tests** with Newey-West errors for forecast comparison.
- **SHAP** attributions for the final tree models.

**Portfolio simulation** (`stockr/backtest/portfolio.py`): weights set at the close of day *t*
earn day *t+1*'s return; costs charged on every change in weight; volatility targeting to 15%
annualized, capped at 1.5x leverage.

**Operations**: typed TOML config, CLI, 16 tests in CI on Python 3.11/3.12, and a scheduled
GitHub Action that retrains after every US close and appends the live signal to
`signals/log.csv`, a timestamped record of real (not backtested) predictions.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q

stockr quality                       # fetch + clean data, print the quality report
stockr run-all                       # full research run -> results/ (about 4 minutes)
stockr predict --log                 # today's signal, appended to signals/log.csv
stockr run-all --source csv          # offline, reproducible run on the bundled sp500.csv
stockr run-all --config my.toml      # override anything in config/default.toml
```

No local setup needed for a live-data run: **Actions > research > Run workflow** runs the full
pipeline on GitHub with Yahoo + FRED data and commits the output to `results-live/`.

## Power BI

`results/predictions.csv` is one flat, typed table: date, close, realized outcomes, every model's
daily forecast, every strategy's weight, return and equity. In Power BI use *Get Data > Text/CSV*,
set `date` as a Date column, and chart the `equity_*`, `vol_fcst_*` and `p_up_*` columns.

## Project layout

```
stockr/
  data/          sources.py · store.py (cache) · quality.py · align.py (point-in-time)
  features/      price.py · macro.py (cross-asset + calendar)
  labels.py      direction · forward realized vol · triple-barrier
  models/        registry.py · cv.py (purged k-fold) · tuning.py
  backtest/      walkforward.py · portfolio.py
  evaluation/    metrics.py · stats.py (bootstrap, Diebold-Mariano) · explain.py (SHAP)
  reporting/     report.py (CSV, JSON, charts, Markdown)
  pipeline.py    end-to-end research run
  cli.py
config/default.toml
tests/
.github/workflows/  ci.yml · daily-signal.yml
```

## Caveats

- Returns are on the price index (**dividends excluded**) for both buy-and-hold and the strategies.
  `results/` is the offline run on the bundled `sp500.csv` (to Sep 2022, price features only);
  `results-live/` is the live-data run.
- Leverage above 1x is assumed financed at zero; real borrowing costs would trim the
  volatility-targeting returns in the ~24% of days it sits at the 1.5x cap.
- 5 bps per unit of turnover is reasonable for futures or a liquid ETF, not for retail options.
- This is a research project, not investment advice.
