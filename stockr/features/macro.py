"""Cross-asset and macro features from point-in-time aligned auxiliary series.

Each block is built only if its inputs were loaded, so the pipeline degrades gracefully
to price-only features when a source is unavailable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _z(s: pd.Series, n: int = 252) -> pd.Series:
    return (s - s.rolling(n, min_periods=n // 2).mean()) / s.rolling(n, min_periods=n // 2).std()


def build_macro_features(aux: pd.DataFrame, price_feats: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=aux.index)
    has = lambda *cols: all(c in aux and aux[c].notna().any() for c in cols)  # noqa: E731

    if has("vix"):
        vix = aux["vix"] / 100
        f["vix"] = vix
        f["vix_z_252"] = _z(np.log(vix))
        f["vix_chg_5"] = np.log(vix / vix.shift(5))
        # variance risk premium: implied minus realized; high VRP has preceded positive returns
        f["vrp"] = vix ** 2 - price_feats["rv_21"] ** 2
        f["vix_over_rv"] = np.log(vix / price_feats["rv_21"])
    if has("vix", "vix3m"):
        f["vix_term"] = aux["vix"] / aux["vix3m"] - 1       # > 0 = backwardation (stress)
    if has("tnx"):
        y10 = aux["tnx"] / 100 if aux["tnx"].median() > 1 else aux["tnx"]
        f["y10"] = y10
        f["y10_chg_21"] = y10 - y10.shift(21)
    if has("tnx", "irx"):
        f["curve_10y_3m_yahoo"] = (aux["tnx"] - aux["irx"]) / 100
    if has("t10y3m"):
        f["curve_10y_3m"] = aux["t10y3m"] / 100
        f["curve_chg_63"] = f["curve_10y_3m"] - f["curve_10y_3m"].shift(63)
    for name in ("baa10y", "hy_oas"):
        if has(name):
            s = aux[name] / 100
            f[name] = s
            f[f"{name}_chg_21"] = s - s.shift(21)
            f[f"{name}_z_252"] = _z(s)
    return f.replace([np.inf, -np.inf], np.nan)


def build_calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    f = pd.DataFrame(index=index)
    f["dow"] = index.dayofweek
    f["month_sin"] = np.sin(2 * np.pi * index.month / 12)
    f["month_cos"] = np.cos(2 * np.pi * index.month / 12)
    month = index.to_period("M")
    pos = pd.Series(1, index=index).groupby(month).cumsum()      # uses past rows only
    # last business day from the calendar, not from later rows (which would look ahead)
    last_bday = index == (index + pd.offsets.BMonthEnd(0))
    f["turn_of_month"] = ((pos.values <= 3) | last_bday).astype(int)
    return f
