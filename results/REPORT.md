# Stockr research report

Out-of-sample period **2005-01-03 to 2022-09-09** · 7,986 trading days of
history · 41 features · data: prices=csv:sp500.csv

## 1. Can we predict the direction of the next 5 days?

| model | AUC | 95% CI (block bootstrap) | p (AUC ≤ 0.5) | Brier | Brier, base rate |
|---|---|---|---|---|---|
| logit | 0.4956 | [0.4683, 0.5242] | 0.646 | 0.2489 | 0.2423 |
| rf | 0.5145 | [0.4886, 0.542] | 0.152 | 0.2436 | 0.2423 |
| hgb | 0.5027 | [0.4797, 0.527] | 0.412 | 0.2516 | 0.2423 |
| xgb | 0.5076 | [0.4833, 0.5332] | 0.287 | 0.2497 | 0.2423 |

## 2. Can we forecast volatility over the next 21 days?

R² is out-of-sample relative to the EWMA (RiskMetrics) baseline. Diebold-Mariano < 0 means lower
error than EWMA.

| model | R² vs EWMA | QLIKE | corr | DM stat | p-value |
|---|---|---|---|---|---|
| ewma | 0.0 | 0.49981 | 0.6912 | — | — |
| har | 0.074 | 0.47808 | 0.6772 | -1.949 | 0.0513 |
| ridge | 0.1881 | 0.48431 | 0.7281 | -3.925 | 9e-05 |
| hgb_reg | 0.1228 | 0.52881 | 0.6958 | -2.112 | 0.03472 |
| xgb_reg | 0.1255 | 0.52908 | 0.6972 | -2.188 | 0.0287 |

## 3. Does it make money after 5 bps costs?

| strategy | CAGR | vol | Sharpe | max DD | Calmar | ΔSharpe vs B&H [95% CI] |
|---|---|---|---|---|---|---|
| Buy & hold | 7.2% | 19.6% | 0.453 | -56.8% | 0.127 | — |
| Direction signal (long/cash) | 2.7% | 16.5% | 0.243 | -41.1% | 0.065 | -0.21 [-0.427, -0.003] |
| Volatility targeting | 7.8% | 15.9% | 0.552 | -42.0% | 0.186 | +0.1 [-0.09, 0.274] |
| Vol targeting + direction tilt | 5.9% | 13.5% | 0.49 | -33.3% | 0.176 | +0.037 [-0.177, 0.217] |

![equity](figures/equity_curves.png)
![vol](figures/vol_forecast.png)
![auc](figures/rolling_auc.png)
![importance](figures/feature_importance.png)
