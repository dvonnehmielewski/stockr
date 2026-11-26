"""Forecast and portfolio metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             log_loss, roc_auc_score)

TD = 252


def direction_metrics(y: pd.Series, p: pd.Series) -> dict:
    d = pd.concat([y, p], axis=1, keys=["y", "p"]).dropna()
    yy, pp = d["y"].astype(int), d["p"]
    base = yy.mean()
    return {
        "n": int(len(d)),
        "base_rate_up": round(float(base), 4),
        "always_up_accuracy": round(float(base), 4),
        "accuracy_at_0.5": round(accuracy_score(yy, pp > 0.5), 4),
        "balanced_accuracy": round(balanced_accuracy_score(yy, pp > 0.5), 4),
        "roc_auc": round(roc_auc_score(yy, pp), 4),
        "brier": round(brier_score_loss(yy, pp), 4),
        "brier_climatology": round(float(base * (1 - base)), 4),
        "log_loss": round(log_loss(yy, pp.clip(1e-6, 1 - 1e-6)), 4),
    }


def qlike(realized_var: np.ndarray, forecast_var: np.ndarray) -> float:
    """Patton (2011) QLIKE loss, robust to noise in the realized-variance proxy."""
    ratio = realized_var / forecast_var
    return float(np.mean(ratio - np.log(ratio) - 1))


def vol_metrics(y_log: pd.Series, f_log: pd.Series, baseline_log: pd.Series) -> dict:
    d = pd.concat([y_log, f_log, baseline_log], axis=1, keys=["y", "f", "b"]).dropna()
    mse = float(np.mean((d["y"] - d["f"]) ** 2))
    mse_b = float(np.mean((d["y"] - d["b"]) ** 2))
    rv, fv, bv = np.exp(2 * d["y"]), np.exp(2 * d["f"]), np.exp(2 * d["b"])
    return {
        "n": int(len(d)),
        "mse_log": round(mse, 5),
        "r2_oos_vs_baseline": round(1 - mse / mse_b, 4),     # Campbell-Thompson style
        "corr": round(float(np.corrcoef(d["y"], d["f"])[0, 1]), 4),
        "qlike": round(qlike(rv.values, fv.values), 5),
        "qlike_baseline": round(qlike(rv.values, bv.values), 5),
    }


def perf(sim: pd.DataFrame) -> dict:
    r = sim["ret"]
    eq = (1 + r).cumprod()
    yrs = len(r) / TD
    sd = r.std()
    down = r[r < 0].std()
    mdd = float((eq / eq.cummax() - 1).min())
    cagr = float(eq.iloc[-1] ** (1 / yrs) - 1)
    return {
        "cagr": round(cagr, 4),
        "ann_vol": round(float(sd * np.sqrt(TD)), 4),
        "sharpe": round(float(r.mean() / sd * np.sqrt(TD)), 3),
        "sortino": round(float(r.mean() / down * np.sqrt(TD)), 3),
        "max_drawdown": round(mdd, 4),
        "calmar": round(cagr / abs(mdd), 3) if mdd < 0 else None,
        "avg_weight": round(float(sim["weight"].mean()), 3),
        "annual_turnover": round(float(sim["turnover"].sum() / yrs), 2),
        "total_return": round(float(eq.iloc[-1] - 1), 3),
    }
