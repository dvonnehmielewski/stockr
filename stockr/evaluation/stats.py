"""Statistical inference for time-series forecasts.

Daily financial data is autocorrelated, so i.i.d. bootstrap understates uncertainty.
We use the stationary bootstrap (Politis & Romano 1994) and Newey-West HAC errors.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score


def stationary_bootstrap(n: int, mean_block: int, n_boot: int, rng) -> np.ndarray:
    """Return an (n_boot, n) array of resampled indices."""
    p = 1.0 / mean_block
    out = np.empty((n_boot, n), dtype=np.int64)
    for b in range(n_boot):
        idx = np.empty(n, dtype=np.int64)
        idx[0] = rng.integers(n)
        new_block = rng.random(n) < p
        starts = rng.integers(n, size=n)
        for t in range(1, n):
            idx[t] = starts[t] if new_block[t] else (idx[t - 1] + 1) % n
        out[b] = idx
    return out


def auc_ci(y, p, mean_block=21, n_boot=1000, seed=0) -> dict:
    y, p = np.asarray(y, int), np.asarray(p, float)
    rng = np.random.default_rng(seed)
    boots = []
    for idx in stationary_bootstrap(len(y), mean_block, n_boot, rng):
        if y[idx].min() != y[idx].max():
            boots.append(roc_auc_score(y[idx], p[idx]))
    boots = np.array(boots)
    auc = roc_auc_score(y, p)
    return {"auc": round(float(auc), 4),
            "ci95": [round(float(np.percentile(boots, 2.5)), 4),
                     round(float(np.percentile(boots, 97.5)), 4)],
            "p_value_auc_le_0.5": round(float(np.mean(boots - auc + 0.5 >= auc)), 4)}


def sharpe_diff_ci(r_a, r_b, mean_block=21, n_boot=1000, seed=0) -> dict:
    """Bootstrap CI for Sharpe(a) - Sharpe(b) on paired daily returns."""
    a, b = np.asarray(r_a, float), np.asarray(r_b, float)
    sr = lambda x: x.mean() / x.std() * np.sqrt(252)  # noqa: E731
    rng = np.random.default_rng(seed)
    diffs = np.array([sr(a[i]) - sr(b[i])
                      for i in stationary_bootstrap(len(a), mean_block, n_boot, rng)])
    d = sr(a) - sr(b)
    return {"sharpe_diff": round(float(d), 3),
            "ci95": [round(float(np.percentile(diffs, 2.5)), 3),
                     round(float(np.percentile(diffs, 97.5)), 3)],
            "p_value_diff_le_0": round(float(np.mean(diffs - d >= d)), 4)}


def diebold_mariano(loss_a, loss_b, horizon: int = 1) -> dict:
    """DM test of equal predictive accuracy; negative stat => model a has lower loss.
    Newey-West variance with (horizon - 1) lags handles overlapping forecast errors."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    n = len(d)
    dc = d - d.mean()
    lags = max(horizon - 1, 0)
    var = dc @ dc / n
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        var += 2 * w * (dc[k:] @ dc[:-k]) / n
    stat = d.mean() / np.sqrt(var / n)
    return {"dm_stat": round(float(stat), 3),
            "p_value_two_sided": round(float(2 * (1 - stats.norm.cdf(abs(stat)))), 5)}
