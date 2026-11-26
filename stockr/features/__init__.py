from __future__ import annotations

import pandas as pd

from .macro import build_calendar_features, build_macro_features
from .price import build_price_features

# Columns used only as model-specific inputs (e.g. HAR, EWMA baseline), still valid features
HAR_COLS = ["log_rv_1", "log_rv_5", "log_rv_21"]


def build_features(prices: pd.DataFrame, aux: pd.DataFrame | None = None) -> pd.DataFrame:
    pf = build_price_features(prices)
    parts = [pf, build_calendar_features(prices.index)]
    if aux is not None and not aux.empty:
        parts.append(build_macro_features(aux, pf))
    # Column set depends only on which sources loaded, never on values (which could
    # include future rows). Models handle NaN natively or via imputation.
    return pd.concat(parts, axis=1)
