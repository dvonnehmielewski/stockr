# Stockr research report

Out-of-sample period **2005-01-03 to 2026-11-24** · 9,042 trading days of
history · 58 features · data: prices=yahoo:^GSPC, vix=yahoo:^VIX, vix3m=yahoo:^VIX3M, tnx=yahoo:^TNX, irx=yahoo:^IRX, baa10y=fred:BAA10Y, hy_oas=fred:BAMLH0A0HYM2, t10y3m=fred:T10Y3M

## 1. Can we predict the direction of the next 5 days?

| model | AUC | 95% CI (block bootstrap) | p (AUC ≤ 0.5) | Brier | Brier, base rate |
|---|---|---|---|---|---|
| logit | 0.4944 | [0.4658, 0.5213] | 0.642 | 0.2528 | 0.2423 |
| rf | 0.5129 | [0.4891, 0.5378] | 0.157 | 0.2439 | 0.2423 |
| hgb | 0.4957 | [0.471, 0.5195] | 0.643 | 0.2557 | 0.2423 |
| xgb | 0.5027 | [0.4784, 0.5277] | 0.434 | 0.2523 | 0.2423 |

## 2. Can we forecast volatility over the next 21 days?

R² is out-of-sample relative to the EWMA (RiskMetrics) baseline. Diebold-Mariano < 0 means lower
error than EWMA.

| model | R² vs EWMA | QLIKE | corr | DM stat | p-value |
|---|---|---|---|---|---|
| ewma | 0.0 | 0.46531 | 0.6671 | — | — |
| har | 0.0967 | 0.43916 | 0.659 | -2.679 | 0.00738 |
| ridge | 0.2084 | 0.42577 | 0.715 | -4.201 | 3e-05 |
| hgb_reg | 0.1893 | 0.45041 | 0.6985 | -3.229 | 0.00124 |
| xgb_reg | 0.1744 | 0.46583 | 0.6921 | -2.921 | 0.00349 |

## 3. Does it make money after 5 bps costs?

| strategy | CAGR | vol | Sharpe | max DD | Calmar | ΔSharpe vs B&H [95% CI] |
|---|---|---|---|---|---|---|
| Buy & hold | 8.5% | 19.0% | 0.525 | -56.8% | 0.15 | — |
| Direction signal (long/cash) | 3.9% | 16.4% | 0.318 | -52.5% | 0.075 | -0.207 [-0.4, 0.013] |
| Volatility targeting | 8.8% | 15.9% | 0.606 | -42.0% | 0.209 | +0.081 [-0.074, 0.241] |
| Vol targeting + direction tilt | 6.6% | 13.8% | 0.533 | -38.6% | 0.171 | +0.007 [-0.177, 0.179] |

![equity](figures/equity_curves.png)
![vol](figures/vol_forecast.png)
![auc](figures/rolling_auc.png)
![importance](figures/feature_importance.png)
