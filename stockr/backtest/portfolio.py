"""Turn forecasts into daily portfolio weights and simulate them with costs.

Timing: a weight decided at the close of day t earns the close-to-close return of day t+1.
Costs are charged on |w_t - w_{t-1}|. Leverage above 1 is assumed financed at zero
(conservative assumption noted in the README).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import PortfolioConfig


def next_day_returns(close: pd.Series) -> pd.Series:
    return close.pct_change().shift(-1)


def weights_buy_hold(index) -> pd.Series:
    return pd.Series(1.0, index=index, name="buy_hold")


def weights_direction(p_up: pd.Series, threshold: pd.Series | float) -> pd.Series:
    return (p_up > threshold).astype(float).rename("direction")


def weights_vol_target(vol_forecast: pd.Series, pc: PortfolioConfig) -> pd.Series:
    w = (pc.target_vol / vol_forecast).clip(0, pc.max_leverage)
    return w.rename("vol_target")


def weights_vol_target_tilt(vol_forecast, p_up, threshold, pc: PortfolioConfig) -> pd.Series:
    tilt = np.where(p_up > threshold, 1.0, pc.bearish_weight)
    return (weights_vol_target(vol_forecast, pc) * tilt).rename("vol_target_tilt")


def simulate(weights: pd.Series, close: pd.Series, cost_bps: float) -> pd.DataFrame:
    w = weights.reindex(close.index).dropna()
    r = next_day_returns(close).reindex(w.index).fillna(0.0)
    turnover = w.diff().abs().fillna(w.abs())
    net = w * r - turnover * cost_bps / 1e4
    return pd.DataFrame({"weight": w, "ret": net, "turnover": turnover,
                         "equity": (1 + net).cumprod()})
