"""Point-in-time alignment of auxiliary series onto the trading calendar.

A value dated d is only usable once it has been published. We shift each observation's
availability date forward by its release lag (in business days), then take the most
recent available value as of each trading day's close (as-of join, backward).
"""
from __future__ import annotations

import pandas as pd
from pandas.tseries.offsets import BDay


def align_asof(trading_index: pd.DatetimeIndex, series: pd.Series, lag_bdays: int = 0,
               max_staleness_days: int = 10) -> pd.Series:
    # Normalize datetime resolution: cached CSVs, yfinance and FRED can each come back
    # as datetime64[s], [us] or [ns], and merge_asof refuses to join mixed units.
    trading_index = pd.DatetimeIndex(trading_index).as_unit("ns")
    s = series.dropna().sort_index()
    s.index = pd.DatetimeIndex(s.index).as_unit("ns")
    if s.empty:
        return pd.Series(index=trading_index, dtype=float, name=series.name)
    avail = s.copy()
    avail.index = s.index + BDay(lag_bdays) if lag_bdays else s.index
    left = pd.DataFrame({"t": trading_index})
    right = pd.DataFrame({"t": avail.index, "v": avail.values, "obs": s.index})
    m = pd.merge_asof(left, right, on="t", direction="backward")
    stale = (m["t"] - m["obs"]).dt.days > max_staleness_days
    out = m["v"].mask(stale)
    out.index = trading_index
    out.name = series.name
    return out
