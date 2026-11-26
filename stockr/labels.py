"""Prediction targets. Row t's label depends on prices after t and is NaN where unknown."""
from __future__ import annotations

import numpy as np
import pandas as pd


def forward_return(close: pd.Series, h: int) -> pd.Series:
    return np.log(close.shift(-h) / close)


def direction(close: pd.Series, h: int) -> pd.Series:
    fr = forward_return(close, h)
    return (fr > 0).astype(float).where(fr.notna())


def forward_realized_vol(close: pd.Series, h: int) -> pd.Series:
    """Annualized realized vol of daily log returns over (t, t+h]."""
    r2 = np.log(close).diff() ** 2
    fwd = r2[::-1].rolling(h).mean()[::-1].shift(-1)   # mean of r2 at t+1..t+h
    return np.sqrt(fwd * 252)


def triple_barrier(close: pd.Series, h: int, vol: pd.Series, k: float = 1.0) -> pd.Series:
    """+1 if the upper barrier (k * vol-scaled move) is hit first within h days,
    -1 if the lower barrier is hit first, 0 if neither (vertical barrier).
    """
    c = close.values
    width = (k * vol * np.sqrt(h / 252)).values
    out = np.full(len(c), np.nan)
    for i in range(len(c) - h):
        if np.isnan(width[i]):
            continue
        path = np.log(c[i + 1:i + h + 1] / c[i])
        up = np.where(path >= width[i])[0]
        dn = np.where(path <= -width[i])[0]
        fu = up[0] if len(up) else h
        fd = dn[0] if len(dn) else h
        out[i] = 1 if fu < fd else (-1 if fd < fu else 0)
    return pd.Series(out, index=close.index)
