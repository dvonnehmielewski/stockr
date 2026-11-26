"""Price/volume features. Every value at row t uses data through the close of day t only.

All features are scale-free (returns, ratios, annualized vols, z-scores) so a model trained
on 1995 data can be applied in 2022 when the index is 10x higher.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ANN = np.sqrt(252)


def _zscore(s: pd.Series, window: int) -> pd.Series:
    m = s.rolling(window, min_periods=window // 2).mean()
    sd = s.rolling(window, min_periods=window // 2).std()
    return (s - m) / sd


def realized_vol(r: pd.Series, window: int) -> pd.Series:
    return np.sqrt((r ** 2).rolling(window).mean()) * ANN


def parkinson_vol(h, l, window: int) -> pd.Series:
    x = np.log(h / l) ** 2 / (4 * np.log(2))
    return np.sqrt(x.rolling(window).mean()) * ANN


def garman_klass_vol(o, h, l, c, window: int) -> pd.Series:
    x = 0.5 * np.log(h / l) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2
    return np.sqrt(x.clip(lower=0).rolling(window).mean()) * ANN


def ewma_vol(r: pd.Series, lam: float = 0.94) -> pd.Series:
    return np.sqrt((r ** 2).ewm(alpha=1 - lam, adjust=False).mean()) * ANN


def build_price_features(px: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c, v = (px[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    range_ok = px.get("range_ok", pd.Series(True, index=px.index))
    r = np.log(c).diff()
    f = pd.DataFrame(index=px.index)

    # --- momentum / trend ---
    for n in (1, 5, 21, 63, 126, 252):
        f[f"ret_{n}"] = np.log(c / c.shift(n))
    f["ret_12m_ex_1m"] = f["ret_252"] - f["ret_21"]          # classic 12-1 momentum
    for n in (10, 50, 200):
        f[f"ma{n}_gap"] = c / c.rolling(n).mean() - 1
    f["ma50_ma200"] = c.rolling(50).mean() / c.rolling(200).mean() - 1
    f["drawdown_252"] = c / c.rolling(252).max() - 1
    f["dist_low_252"] = c / c.rolling(252).min() - 1

    # --- volatility: several estimators, horizons and regimes ---
    for n in (5, 21, 63):
        f[f"rv_{n}"] = realized_vol(r, n)
    f["rv_1"] = r.abs() * ANN
    f["ewma_vol"] = ewma_vol(r)
    # range-based estimators are 5-8x more efficient, but only where a real H/L range exists
    pk = parkinson_vol(h, l, 21)
    gk = garman_klass_vol(o, h, l, c, 21)
    usable = range_ok.rolling(21).min().astype(bool)
    f["parkinson_21"] = pk.where(usable, f["rv_21"])
    f["garman_klass_21"] = gk.where(usable, f["rv_21"])
    f["semivol_down_21"] = np.sqrt((r.clip(upper=0) ** 2).rolling(21).mean()) * ANN
    f["vol_ratio_5_63"] = np.log(f["rv_5"] / f["rv_63"])
    f["vol_of_vol_63"] = np.log(f["rv_21"]).rolling(63).std()
    f["rv_21_z"] = _zscore(np.log(f["rv_21"]), 756)
    for n in (1, 5, 21, 63):
        f[f"log_rv_{n}"] = np.log(f[f"rv_{n}"] + 1e-4)       # HAR inputs
    f["risk_adj_mom_63"] = f["ret_63"] / (f["rv_63"] * np.sqrt(63 / 252))

    # --- distribution shape ---
    f["skew_63"] = r.rolling(63).skew()
    f["kurt_63"] = r.rolling(63).kurt()

    # --- oscillators (all price-normalized) ---
    d = c.diff()
    gain = d.clip(lower=0).rolling(14).mean()
    loss = (-d.clip(upper=0)).rolling(14).mean()
    f["rsi_14"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    sig = macd.ewm(span=9, adjust=False).mean()
    f["macd_rel"] = macd / c
    f["macd_hist_rel"] = (macd - sig) / c
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    f["atr_14_rel"] = tr.rolling(14).mean() / c

    # --- volume ---
    lv = np.log(v.where(v > 0))
    f["volume_z_63"] = _zscore(lv, 63)
    f["volume_trend"] = lv.rolling(5).mean() - lv.rolling(63).mean()

    return f.replace([np.inf, -np.inf], np.nan)
